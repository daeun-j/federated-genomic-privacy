"""Read frozen GEFM inputs without re-tokenizing a raw count matrix.

The original export manifest path is not stored in early native summaries.
Pass raw_manifest_path (or call bind_raw_manifest) to verify its live bytes.
The constructor always checks native files, source H5ADs and native assets.
"""
from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from .donor_native_inputs import (
    digest, content_hash, load_assets, native_input_hash, cell_seed,
)


DERIVED_PROBE_FIELDS = {
    'cell_view_ids','native_input_cells_file','native_probe_content_sha256','padded_length',
    'pad_token_id','pad_value','model','frozen_native_input_required','legacy_retokenization_allowed',
}


def _jsonl(path):
    with gzip.open(path,'rt') if str(path).endswith('.gz') else Path(path).open() as stream:
        for line in stream:
            if line.strip():yield json.loads(line)


def _safe_file(root, name, record):
    path=(root/name).resolve()
    if path.parent!=root or digest(path)!=record.get('sha256'):
        raise ValueError('Frozen native file changed or escaped its directory: '+str(name))
    if 'bytes' in record and path.stat().st_size!=record['bytes']:
        raise ValueError('Frozen native file size changed: '+str(name))
    return path


def _equal(key, left, right):
    if key=='h5ad_path':return Path(str(left)).resolve()==Path(str(right)).resolve()
    return json.dumps(left,sort_keys=True,separators=(',',':'))==json.dumps(right,sort_keys=True,separators=(',',':'))


class FrozenNativeView:
    def __init__(self,summary_path,model_name,*,assets_root=None,raw_manifest_path=None,
                 expected_summary_sha256=None):
        self.summary_path=Path(summary_path).resolve();self.root=self.summary_path.parent
        self.summary_sha256=digest(self.summary_path)
        if expected_summary_sha256 and self.summary_sha256!=expected_summary_sha256:
            raise ValueError('Frozen native summary differs from its planned hash')
        summary=json.loads(self.summary_path.read_text())
        if model_name not in summary.get('models',{}):
            raise ValueError('No successfully exported native views for requested checkpoint')
        if summary.get('post_split_input_dropping') is not False or summary.get('target_labels_used_for_input_selection') is not False:
            raise ValueError('Native export does not declare label-independent fixed inputs')
        self.model_name=model_name;self.query_seed=int(summary['query_seed'])
        self.raw_manifest_sha256=summary['raw_manifest_sha256'];self.raw_manifest_verified=False
        self.raw_manifest_path=None;self.summary=summary
        entry=summary['models'][model_name];self.entry=entry;self.contract=entry['contract']
        if self.contract.get('model')!=model_name or self.contract.get('original_token_ids_preserved') is not True:
            raise ValueError('Checkpoint identity or original token-ID contract is missing')
        if self.contract.get('tokens_appended') is not False or self.contract.get('vocabulary_resized') is not False:
            raise ValueError('Frozen native contract allows token append/resize')
        self.contract_sha256=content_hash(self.contract)
        if assets_root is None:
            choices=[parent/'native_assets' for parent in (self.root,*self.root.parents)]
            assets_root=next((p for p in choices if (p/'asset_manifest.json').is_file()
                and digest(p/'asset_manifest.json')==self.contract.get('asset_manifest_sha256')),None)
        if assets_root is None:
            raise ValueError('Cannot locate matching native_assets; supply assets_root explicitly')
        self.assets_root=Path(assets_root).resolve()
        self.loaded_assets,live_contract=load_assets(self.assets_root,model_name)
        if content_hash(live_contract)!=self.contract_sha256:
            raise ValueError('Original vocabulary, settings, or pinned upstream asset binding changed')
        self.vocab={str(k):int(v) for k,v in self.loaded_assets['vocab'].items()}
        self._vocab_ids=set(self.vocab.values())
        self._special_ids={v for k,v in self.vocab.items() if k.startswith('<') and k.endswith('>')}
        self.kind=self.contract['recipe']['kind'];self.max_len=int(self.contract['recipe']['max_tokens'])
        self.pad_token_id=self.vocab['<pad>'];self.pad_value=-2 if self.kind=='scgpt' else None
        hashes=self.contract['official_asset_sha256']
        self.vocab_path=(self.assets_root/'scbert/gene_order.json' if self.kind=='scbert' else
            next(self.assets_root/k for k in hashes if k.endswith('vocab.json') or '/token_dictionary_' in k))
        self.vocab_sha256=digest(self.vocab_path)
        self.model_config_sha256=next((v for k,v in hashes.items() if k.endswith('/config.json')),None)
        self.args_sha256=next((v for k,v in hashes.items() if k.endswith('/args.json')),None)
        self.model_args=self.loaded_assets.get('args')
        self.checkpoint_config=self.loaded_assets.get('config')
        self.raw_sources=summary.get('raw_sources',{})
        if not self.raw_sources:raise ValueError('Frozen native summary lacks source raw-matrix hashes')
        for path,record in self.raw_sources.items():
            if digest(path)!=record.get('sha256'):
                raise ValueError('Raw H5AD changed after native export: '+path)
        self.cells_path=_safe_file(self.root,entry['cells_file']['path'],entry['cells_file'])
        self.probes_path=_safe_file(self.root,entry['probes_file']['path'],entry['probes_file'])
        self.cells={};native_masks={}
        for cell in _jsonl(self.cells_path):
            key=cell.get('cell_view_id')
            if not key or key in self.cells:raise ValueError('Duplicate or missing frozen cell-view ID')
            self._validate_cell(cell,native_masks)
            self.cells[key]=cell
        if len(self.cells)!=int(entry['cells']):raise ValueError('Frozen native cell count disagrees with summary')
        self.probes={};self.originals={};used=set();donor_roles={};donor_sites={};conditions=set()
        donor_probe_counts=Counter()
        for probe in _jsonl(self.probes_path):
            candidate=probe.get('candidate_id')
            if not candidate or candidate in self.probes:raise ValueError('Duplicate or missing frozen probe candidate ID')
            if (probe.get('model')!=model_name or probe.get('native_input_cells_file')!=self.cells_path.name
                    or probe.get('frozen_native_input_required') is not True
                    or probe.get('legacy_retokenization_allowed') is not False):
                raise ValueError('Probe is not bound to the requested immutable native input file')
            donor,site=str(probe['donor_id']),str(probe['site'])
            path=str(Path(probe['h5ad_path']).resolve())
            if path not in self.raw_sources:raise ValueError('Probe points to an unverified source H5AD')
            keys=probe['cell_view_ids'];indices=list(map(int,probe['cell_indices']))
            if len(keys)!=16 or len(indices)!=16 or len(set(keys))!=16:
                raise ValueError('Frozen probe does not contain exactly sixteen distinct cells')
            if any(k not in self.cells for k in keys) or used.intersection(keys):
                raise ValueError('Unknown cell view or a cell repeated across probes')
            used.update(keys)
            for key,index in zip(keys,indices):
                cell=self.cells[key]
                expected_key=content_hash([self.raw_sources[path]['sha256'],str(cell['cell_id'])])
                if (cell['donor_id']!=donor or cell['site']!=site or int(cell['raw_index'])!=index or key!=expected_key
                        or not 0<=index<int(self.raw_sources[path]['cells'])):
                    raise ValueError('Frozen cell ownership/index/source mapping differs from its probe')
            if probe.get('cell_ids') is not None:
                # The source exporter permits either H5AD observation names or
                # Census coordinates. Both were verified against raw indices;
                # bind the exact original list again when accepting caller rows.
                if len(probe['cell_ids'])!=16:raise ValueError('Probe cell-ID budget changed')
            if probe.get('native_probe_content_sha256')!=content_hash([self.cells[k]['native_input_sha256'] for k in keys]):
                raise ValueError('Native probe content hash disagrees with its cell views')
            if (int(probe['padded_length'])!=max(len(self.cells[k]['input_ids']) for k in keys)
                    or int(probe['pad_token_id'])!=self.pad_token_id or probe.get('pad_value')!=self.pad_value):
                raise ValueError('Probe padding differs from original native IDs or recipe')
            role=(probe.get('split'),probe.get('member'),probe.get('expected_member'))
            if donor in donor_roles and role!=donor_roles[donor]:raise ValueError('One donor crosses frozen roles or labels')
            if donor in donor_sites and site!=donor_sites[donor]:raise ValueError('One donor crosses primary probe sites')
            donor_roles[donor]=role;donor_sites[donor]=site;donor_probe_counts[donor]+=1
            conditions.add(str(probe.get('data_condition','')))
            self.probes[candidate]=probe
            self.originals[candidate]={k:v for k,v in probe.items() if k not in DERIVED_PROBE_FIELDS}
        if len(self.probes)!=int(entry['probes']) or set(donor_probe_counts.values())!={4}:
            raise ValueError('Frozen donor query budget is not four sixteen-cell probes')
        if used!=set(self.cells):raise ValueError('Frozen native cells contain unreferenced or omitted observations')
        if len(conditions)!=1:raise ValueError('Do not mix data conditions in one native input view')
        self.data_condition=next(iter(conditions))
        if raw_manifest_path is not None:self.bind_raw_manifest(raw_manifest_path)

    def _validate_cell(self,cell,native_masks):
        if cell.get('model')!=self.model_name or cell.get('checkpoint_contract_sha256')!=self.contract_sha256:
            raise ValueError('Cell view belongs to another checkpoint/native contract')
        ids=cell.get('input_ids');values=cell.get('values')
        if (not isinstance(ids,list) or not 1<=len(ids)<=self.max_len
                or any(type(t) is not int or t not in self._vocab_ids for t in ids)):
            raise ValueError('Frozen cell has invalid original token IDs or sequence length')
        if self.pad_token_id in ids:raise ValueError('Frozen cell should be stored before padding')
        special=self._special_ids
        if self.kind=='scgpt':
            if (ids[0]!=self.vocab['<cls>'] or not isinstance(values,list) or len(values)!=len(ids)
                    or values[0]!=0 or any(type(v) is not int or not 1<=v<=50 for v in values[1:])
                    or any(t in special for t in ids[1:])):
                raise ValueError('Frozen scGPT values/CLS differ from binned native recipe')
        elif self.kind=='scbert':
            if values is not None or len(ids)!=self.max_len or ids[-1]!=0 or any(t>5 for t in ids):
                raise ValueError('scBERT must preserve the complete original gene axis and final zero cell token')
        else:
            if values is not None:raise ValueError('Geneformer native input must not carry expression-bin values')
            if self.contract['recipe']['include_special_tokens']:
                if ids[0]!=self.vocab['<cls>'] or ids[-1]!=self.vocab['<eos>'] or any(t in special for t in ids[1:-1]):
                    raise ValueError('Geneformer V2 special-token boundaries changed')
            elif any(t in special for t in ids):raise ValueError('Geneformer V1 must not add special tokens')
        input_hash=native_input_hash(cell)
        if input_hash!=cell.get('native_input_sha256'):raise ValueError('Actual native token/value content hash changed')
        if cell.get('input_rng_seed')!=cell_seed(self.query_seed,self.model_name,cell['raw_profile_hash']):
            raise ValueError('Frozen input RNG is not bound to the label-independent raw profile')
        mask_seed=cell_seed(self.query_seed,self.model_name,input_hash,'evaluation-mask')
        masks=cell.get('evaluation_mask_positions')
        eligible=np.asarray([i for i,t in enumerate(ids) if t not in special],dtype=int)
        ratio=float(self.contract['recipe']['query_mask_ratio'])
        if not len(eligible) or not 0<ratio<=1:
            raise ValueError('Frozen cell lacks eligible genes or has an invalid query mask ratio')
        expected=sorted(map(int,np.random.RandomState(mask_seed).choice(
            eligible,max(1,int(len(eligible)*ratio)),replace=False)))
        if masks!=expected or cell.get('evaluation_mask_seed')!=mask_seed:
            raise ValueError('Frozen evaluation mask differs from its content-bound scoring policy')
        if input_hash in native_masks and masks!=native_masks[input_hash]:
            raise ValueError('Identical native inputs were given different query masks')
        native_masks[input_hash]=masks

    def bind_raw_manifest(self,path):
        path=Path(path).resolve()
        if digest(path)!=self.raw_manifest_sha256:
            raise ValueError('Original donor/cell/query manifest changed after native export')
        seen=set()
        for row in _jsonl(path):
            candidate=row.get('candidate_id')
            if candidate in seen:raise ValueError('Duplicate candidate in original raw manifest')
            seen.add(candidate)
            # Check roles, donor ownership, exact source indices and condition
            # against the original manifest as well as the native probe file.
            probe=self._bound_probe(row)
            original={k:v for k,v in row.items() if k not in DERIVED_PROBE_FIELDS}
            if set(original)!=set(self.originals[probe['candidate_id']]):
                raise ValueError('Native probe source fields differ from original raw manifest')
        if seen!=set(self.probes):
            raise ValueError('Native candidates differ from original raw manifest')
        self.raw_manifest_path=path;self.raw_manifest_verified=True
        return self

    def _bound_probe(self,row):
        candidate=row.get('candidate_id');probe=self.probes.get(candidate)
        if probe is None:raise ValueError('Candidate is absent from frozen native probe manifest')
        for key,value in self.originals[candidate].items():
            if key not in row or not _equal(key,row[key],value):
                raise ValueError('Frozen probe source/identity/role/condition changed: '+key)
        for key in DERIVED_PROBE_FIELDS.intersection(row):
            if not _equal(key,row[key],probe[key]):raise ValueError('Caller changed frozen native probe binding: '+key)
        return probe

    def tokens_for_probe(self,row):
        probe=self._bound_probe(row)
        return [(list(self.cells[k]['input_ids']),
                 None if self.cells[k]['values'] is None else list(map(float,self.cells[k]['values'])))
                for k in probe['cell_view_ids']]

    def masks_for_probe(self,row):
        probe=self._bound_probe(row)
        return [list(self.cells[k]['evaluation_mask_positions']) for k in probe['cell_view_ids']]

    def validate_configuration(self,config):
        if config.get('backbone')!=self.model_name:raise ValueError('Model configuration selects another checkpoint')
        if 'max_tokens' in config and int(config['max_tokens'])!=self.max_len:
            raise ValueError('Configured token span differs from frozen native view')
        if 'vocab_path' in config and digest(config['vocab_path'])!=self.vocab_sha256:
            raise ValueError('Configured vocabulary differs from original frozen dictionary')
        expected_gene_column='feature_name' if self.kind in {'scgpt','scbert'} else 'feature_id'
        if 'gene_column' in config and config['gene_column']!=expected_gene_column:
            raise ValueError('Configured gene identifier column differs from frozen native mapping')
        if self.kind=='scgpt':
            if 'n_bins' in config and int(config['n_bins'])!=self.contract['recipe']['n_bins']:
                raise ValueError('Configured scGPT bins differ from frozen native view')
        elif self.kind=='scbert':
            if 'model_args_path' in config and digest(config['model_args_path'])!=self.args_sha256:
                raise ValueError('Configured scBERT constructor differs from frozen original settings')
        else:
            if ('include_special_tokens' in config and bool(config['include_special_tokens'])!=self.contract['recipe']['include_special_tokens']):
                raise ValueError('Configured Geneformer version/special-token policy differs')
            checkpoint=Path(config.get('checkpoint_path',''))/'config.json'
            if checkpoint.is_file() and digest(checkpoint)!=self.model_config_sha256:
                raise ValueError('Local Geneformer checkpoint configuration differs from pinned native config')
        return self

    def metadata(self):
        return {'frozen_native_summary_sha256':self.summary_sha256,'checkpoint_contract_sha256':self.contract_sha256,
            'native_model':self.model_name,'native_kind':self.kind,'max_tokens':self.max_len,
            'vocabulary_sha256':self.vocab_sha256,'raw_manifest_sha256':self.raw_manifest_sha256,
            'live_raw_manifest_verified':self.raw_manifest_verified,'raw_h5ad_hashes_verified':True,
            'native_file_hashes_verified':True,'native_original_assets_verified':True,
            'legacy_retokenization_allowed':False,'data_condition':self.data_condition,
            'cell_views':len(self.cells),'probes':len(self.probes),
            'model_weights_loading_verified':False,'evaluation_masks_frozen':True}
