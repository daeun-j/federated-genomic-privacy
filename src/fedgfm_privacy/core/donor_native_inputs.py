"""Frozen per-cell GEFM input views, with no model or PyTorch dependency.

The exported recipe uses the official preprocessing/tokenizer kernels with a
fixed per-cell RNG. It does not assert equivalence to the unpublished original
pretraining data pipeline. Model-weight loading remains a separate preflight.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

GENEFORMER_REVISION = '1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5'
GENEFORMER_V1_12L_REVISION = '31bf641d0f173a18a5e06d9a6574bb0d3fe5edc1'
V1_MODELS = ('geneformer-v1-10m', 'geneformer-v1-12l')
PRIMARY_MODEL_NAMES = (*V1_MODELS, 'scbert')
MODEL_NAMES = ('scgpt', *V1_MODELS, 'scbert', 'geneformer-v2-104m', 'geneformer-v2-316m')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    with part.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    part.replace(path)


def load_mapping(path):
    path = Path(path)
    if path.suffix == '.json':
        value = json.loads(path.read_text())
    else:
        # Only explicitly downloaded, checksummed dictionaries are accepted by
        # load_assets; never load a pickle path supplied by a candidate record.
        with path.open('rb') as stream:
            value = pickle.load(stream)
    if not isinstance(value, dict):
        raise ValueError('Expected an original checkpoint dictionary')
    return value


def validate_vocabulary(vocab, required, vocab_size=None):
    if (not vocab or any(not isinstance(v, (int, np.integer)) or v < 0 for v in vocab.values())
            or len(set(map(int, vocab.values()))) != len(vocab)):
        raise ValueError('Original checkpoint vocabulary needs unique nonnegative token IDs')
    if any(t not in vocab for t in required):
        raise ValueError('Missing original special token; appending or resizing is forbidden')
    if vocab_size is not None and max(vocab.values()) >= int(vocab_size):
        raise ValueError('Original token dictionary exceeds checkpoint configuration vocabulary')


def checked_counts(raw):
    raw = np.asarray(raw, dtype=np.float64).reshape(-1)
    if (not np.isfinite(raw).all() or (raw < 0).any()
            or not np.equal(raw, np.floor(raw)).all() or raw.sum() <= 0):
        raise ValueError('Native inputs require finite, nonnegative, nonempty integer raw counts')
    return raw


def cell_seed(seed, model, cell_key, purpose='token-input'):
    # Both V1 depths share the same raw recipe and evaluation masks.
    if model == 'geneformer-v1-12l':
        model = 'geneformer-v1-10m'
    return int(content_hash([int(seed), str(model), str(cell_key), purpose])[:8], 16)


def scbert_axis(feature_names, gene_order):
    names = list(map(str, feature_names))
    if len(gene_order) != len(set(gene_order)) or not gene_order:
        raise ValueError('scBERT requires the original unique Panglao gene order')
    source = {name: i for i, name in enumerate(names)}
    relevant = set(gene_order)
    if any(count > 1 and gene in relevant for gene, count in Counter(names).items()):
        raise ValueError('Ambiguous scBERT symbols; provide an explicit source-only mapping, never silently sum')
    targets = [i for i, gene in enumerate(gene_order) if gene in source]
    return {'source_indices': np.asarray([source[gene_order[i]] for i in targets], dtype=int),
            'target_indices': np.asarray(targets, dtype=int), 'gene_count': len(gene_order),
            'mapped_source_features': len(targets), 'collapsed_gene_count': len(gene_order),
            'duplicate_source_features_collapsed': 0}


def scbert_cell(raw, axis, *, bin_num=5):
    """Original gene panel -> normalize_total(1e4), log2, integer clip, final0."""
    raw = checked_counts(raw)
    panel = np.zeros(axis['gene_count'], dtype=float)
    panel[axis['target_indices']] = raw[axis['source_indices']]
    if panel.sum() <= 0:
        raise ValueError('No expression maps to the original scBERT gene panel')
    tokens = np.minimum(np.log2(1 + panel / panel.sum() * 10000), bin_num).astype(int)
    if not tokens.any():
        raise ValueError('scBERT panel has no nonzero expression bins to predict')
    return {'input_ids': [*tokens.tolist(), 0], 'values': None,
            'original_mapped_nonzero_genes': int(np.count_nonzero(panel)), 'truncated_genes': 0}


def scgpt_digitize(values, bins, rng):
    """Official scGPT _digitize(side='both') behavior, including tied bins."""
    left = np.digitize(values, bins)
    right = np.digitize(values, bins, right=True)
    return np.ceil(rng.rand(len(values)) * (right - left) + left).astype(np.int64)


def scgpt_cell(raw, feature_names, vocab, *, rng, max_tokens=1200, n_bins=51, axis=None):
    """Official per-cell binning plus random truncation, no data-fitted HVG.

    Distinct Ensembl features that share a symbol retain their original order
    and token ID, as tokenize_batch does. We neither fabricate unique symbols
    nor silently sum features; duplicate-token counts are reported.
    """
    raw = checked_counts(raw)
    if len(raw) != len(feature_names) or max_tokens < 2 or n_bins < 2:
        raise ValueError('Invalid scGPT feature axis or input recipe')
    validate_vocabulary(vocab, ('<pad>', '<cls>'))
    selected = (np.asarray([i for i, gene in enumerate(feature_names) if gene in vocab], dtype=int)
                if axis is None else axis['indices'])
    if not selected.size or raw[selected].sum() <= 0:
        raise ValueError('No raw expression maps to the original scGPT vocabulary')
    # Official workflows filter the vocabulary before normalize_total.
    normalized = raw[selected] / raw[selected].sum() * 10000.0
    positive = np.flatnonzero(normalized)
    values = np.log1p(normalized[positive])
    bins = np.quantile(values, np.linspace(0, 1, n_bins - 1))
    binned = scgpt_digitize(values, bins, rng)
    ids = (np.asarray([vocab[feature_names[selected[i]]] for i in positive], dtype=np.int64)
           if axis is None else axis['tokens'][positive])
    duplicate_expressed_ids = int(len(ids) - len(set(map(int, ids))))
    ids = np.r_[int(vocab['<cls>']), ids]
    binned = np.r_[0, binned]
    if len(ids) > max_tokens:
        # Same choice/order as official pad_batch(cls_appended=True).
        keep = np.r_[0, rng.choice(len(ids) - 1, max_tokens - 1, replace=False) + 1]
        ids, binned = ids[keep], binned[keep]
    return {'input_ids': ids.tolist(), 'values': binned.astype(int).tolist(),
            'original_mapped_nonzero_genes': int(len(positive)),
            'truncated_genes': max(0, len(positive) - (max_tokens - 1)),
            'duplicate_expressed_token_ids_before_truncation': duplicate_expressed_ids}


def geneformer_axis(feature_ids, vocab, medians, mapping):
    """Map/collapse Ensembl features with the official H5AD ordering rule."""
    mapped = [mapping.get(str(g).upper()) for g in feature_ids]
    valid = [g for g in mapped if g in vocab]
    counts = Counter(valid)
    # Official H5AD sum_ensembl_ids preserves unique rows, then appends its
    # duplicated-gene chunks in Counter's first-seen order. (The loom branch
    # uses a different grouping path; this exporter explicitly uses H5AD.)
    if any(n > 1 for n in counts.values()):
        order = [g for g in mapped if g in vocab and counts[g] == 1]
        order += [g for g, n in counts.items() if n > 1]
    else:
        order = [g for g in mapped if g in vocab]
    index = {gene: i for i, gene in enumerate(order)}
    source = np.asarray([i for i, g in enumerate(mapped) if g in index], dtype=int)
    target = np.asarray([index[mapped[i]] for i in source], dtype=int)
    factors = np.asarray([float(medians.get(g, 0)) for g in order], dtype=float)
    if not len(order) or not np.isfinite(factors).all() or (factors <= 0).any():
        raise ValueError('Mapped original Geneformer genes need finite positive corpus medians')
    return {'source_indices': source, 'target_indices': target, 'genes': order,
            'tokens': np.asarray([vocab[g] for g in order], dtype=np.int64), 'medians': factors,
            'mapped_source_features': len(source), 'collapsed_gene_count': len(order),
            'duplicate_source_features_collapsed': len(source) - len(order)}


def geneformer_cell(raw, axis, vocab, *, max_tokens, special_tokens):
    raw = checked_counts(raw)
    validate_vocabulary(vocab, ('<pad>', '<mask>') + (('<cls>', '<eos>') if special_tokens else ()))
    collapsed = np.bincount(axis['target_indices'], weights=raw[axis['source_indices']],
                            minlength=len(axis['genes']))
    positive = np.flatnonzero(collapsed)
    if not len(positive):
        raise ValueError('No raw expression maps to original Geneformer gene IDs')
    values = collapsed[positive] / raw.sum() * 10000.0 / axis['medians'][positive]
    # Official rank_genes uses the default NumPy argsort (quicksort).
    ranking = np.argsort(-values)
    tokens = axis['tokens'][positive][ranking]
    room = max_tokens - (2 if special_tokens else 0)
    if room < 1:
        raise ValueError('Invalid original Geneformer input span')
    tokens = tokens[:room].tolist()
    if special_tokens:
        tokens = [int(vocab['<cls>'])] + tokens + [int(vocab['<eos>'])]
    return {'input_ids': list(map(int, tokens)), 'values': None,
            'original_mapped_nonzero_genes': len(positive), 'truncated_genes': max(0, len(positive) - room)}


def evaluation_mask(input_ids, vocab, seed, *, ratio=.15):
    """Fixed query-mask policy, separate from native preprocessing and training."""
    special = {int(value) for key, value in vocab.items() if str(key).startswith('<') and str(key).endswith('>')}
    eligible = np.asarray([i for i, token in enumerate(input_ids) if token not in special], dtype=int)
    if not len(eligible) or not 0 < ratio <= 1:
        raise ValueError('An evaluation cell needs eligible genes and a valid mask ratio')
    return sorted(map(int, np.random.RandomState(seed).choice(
        eligible, max(1, int(len(eligible) * ratio)), replace=False)))


def load_assets(root, model):
    root = Path(root).resolve()
    manifest = json.loads((root/'asset_manifest.json').read_text())
    if model not in MODEL_NAMES:
        raise ValueError('Unsupported checkpoint family: ' + model)
    if model == 'scgpt':
        required = ['scgpt/vocab.json','scgpt/args.json','source/scgpt_preprocess.py','source/scgpt_gene_tokenizer.py']
        paths = {'vocab':'scgpt/vocab.json','args':'scgpt/args.json'}
    elif model == 'scbert':
        from .scbert_assets import load_scbert_assets
        return load_scbert_assets(root, manifest)
    else:
        version, suffix = ('v1','gc30M') if model in V1_MODELS else ('v2','gc104M')
        paths = {key:f'geneformer/{version}/{stem}_{suffix}.pkl' for key,stem in
                 [('vocab','token_dictionary'),('medians','gene_median_dictionary'),('mapping','ensembl_mapping_dict')]}
        checkpoint = {'geneformer-v1-10m':'Geneformer-V1-10M','geneformer-v1-12l':'gf-12L-30M-i2048',
                      'geneformer-v2-104m':'Geneformer-V2-104M',
                      'geneformer-v2-316m':'Geneformer-V2-316M'}[model]
        paths['config'] = f'geneformer/{checkpoint}/config.json'
        required = list(paths.values()) + ['source/geneformer_tokenizer.py','source/geneformer_init.py']
    verified = {}
    for name in required:
        record = manifest.get('files',{}).get(name)
        if not record or digest(root/name) != record.get('sha256'):
            raise ValueError('Missing or changed official native asset: '+name)
        verified[name] = record['sha256']
    loaded = {key:load_mapping(root/name) for key,name in paths.items()}
    vocab = loaded['vocab']
    if model == 'scgpt':
        validate_vocabulary(vocab, ('<pad>','<cls>'))
        args = loaded['args']
        declared_bins = args.get('n_bins',args.get('n_input_bins',51))
        if (int(declared_bins) != 51 or args.get('input_style','binned') != 'binned'
                or int(args.get('max_seq_len',1200)) != 1200
                or args.get('pad_value',-2) != -2 or args.get('mask_value',-1) != -1):
            raise ValueError('Official scGPT arguments disagree with frozen 51-bin recipe')
        recipe = {'kind':'scgpt','max_tokens':1200,'n_bins':51,'normalize_total':10000,
                  'log1p':True,'hvg_selection':False,'include_zero_gene':False,
                  'duplicate_symbol_policy':'preserve_distinct_Ensembl_features_as_upstream_tokenize_batch',
                  'padding':'per_probe_maximum_length_capped_at_max_tokens','pad_value':-2,
                  'truncation':'official_random_without_replacement','bin_ties':'official_random_both_sides'}
    else:
        config = loaded['config']; version1=model in V1_MODELS
        span = 2048 if version1 else 4096
        if int(config.get('max_position_embeddings',0)) != span:
            raise ValueError('Checkpoint positional span disagrees with native version')
        validate_vocabulary(vocab, ('<pad>','<mask>') + (() if version1 else ('<cls>','<eos>')),
                            config.get('vocab_size'))
        recipe = {'kind':'geneformer','version':'V1' if version1 else 'V2','max_tokens':span,
                  'include_special_tokens':not version1,'normalize_total':10000,
                  'gene_column':'feature_id','alias_collapse':True,'duplicate_gene_policy':'sum_counts',
                  'rank_sort':'numpy_argsort_default_quicksort','padding':'per_probe_maximum_length'}
    recipe.update(gene_axis='feature_id_lexicographic_before_checkpoint_mapping',query_mask_ratio=.15,
                  query_mask_policy='gene_tokens_only_floor_ratio_minimum_one; separate_from_native_preprocessing',
                  input_rng='RandomState derived from query_seed/checkpoint/raw_profile_hash; no donor ID/role/label',
                  query_mask_rng='derived from checkpoint/unpadded_native_input_hash; equal native inputs share masks')
    return loaded, {'model':model,'recipe':recipe,'official_asset_sha256':verified,
                    'asset_manifest_sha256':digest(root/'asset_manifest.json'),
                    'original_token_ids_preserved':True,'tokens_appended':False,'vocabulary_resized':False,
                    'model_weights_loading_verified':False,'pretraining_pipeline_equivalence_claimed':False}


def native_input_hash(view):
    """Information actually presented before masking/padding, without cell/role IDs."""
    return content_hash({'input_ids':list(map(int,view['input_ids'])),
                         'values':None if view['values'] is None else list(map(int,view['values']))})


def read_manifest(path):
    path=Path(path)
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def export_views(manifest_path, assets_root, output, *, models=MODEL_NAMES, query_seed=1729):
    """Export immutable checkpoint input views from donor probe records.

    A record needs candidate_id/donor_id/site/h5ad_path/cell_indices and either
    canonical_subject_code or donor_id in the source obs. Exactly four disjoint
    16-cell probes per donor are required. Membership fields are copied only as
    provenance and are never arguments of feature selection or RNG derivation.
    """
    import anndata
    from scipy import sparse
    output=Path(output).resolve();manifest_path=Path(manifest_path).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Native input output exists; preserve it and choose a new directory')
    output.mkdir(parents=True,exist_ok=True)
    rows=read_manifest(manifest_path)
    if not rows or len({r['candidate_id'] for r in rows})!=len(rows):
        raise ValueError('Need nonempty probe manifest with unique candidate IDs')
    counts=Counter(r['donor_id'] for r in rows)
    if set(counts.values())!={4} or any(len(r['cell_indices'])!=16 for r in rows):
        raise ValueError('Frozen native export requires exactly four 16-cell probes per donor')
    handles={};source_info={};cache={};probe_cells={};seen=set();donor_sites={}
    try:
        for path in sorted({str(Path(r['h5ad_path']).resolve()) for r in rows}):
            a=anndata.read_h5ad(path,backed='r');handles[path]=a
            if not {'feature_id','feature_name'}<=set(a.var):
                raise ValueError('Raw matrix must retain feature_id and feature_name columns')
            ids=np.asarray(a.var['feature_id'].astype(str))
            if len(ids)!=len(set(ids)):
                raise ValueError('Raw feature_id axis repeats before checkpoint mapping')
            order=np.argsort(ids);features=ids[order]
            source_info[path]={'sha256':digest(path),'cells':a.n_obs,'genes':a.n_vars,
                'gene_axis_sha256':content_hash(features.tolist()),'order':order,
                'feature_ids':features,'feature_names':np.asarray(a.var['feature_name'].astype(str))[order]}
        for row in rows:
            path=str(Path(row['h5ad_path']).resolve());a=handles[path];info=source_info[path]
            donor=str(row['donor_id']);site=str(row['site'])
            if donor in donor_sites and donor_sites[donor]!=site:
                raise ValueError('A canonical donor occurs in multiple probe sites')
            donor_sites[donor]=site
            default_donor_column=next((c for c in ('canonical_subject_code','canonical_donor_id','donor_id') if c in a.obs),None)
            donor_column=row.get('donor_column',default_donor_column)
            if donor_column not in a.obs:
                raise ValueError('Raw cells lack the declared donor identity column')
            actual_indices=list(map(int,row['cell_indices']))
            if row.get('cell_ids') is not None:
                declared=list(map(str,row['cell_ids']))
                observation_names=[str(a.obs_names[i]) for i in actual_indices]
                coordinate_ids=([str(a.obs.iloc[i]['soma_joinid']) for i in actual_indices]
                                if 'soma_joinid' in a.obs else observation_names)
                if declared!=observation_names and declared!=coordinate_ids:
                    raise ValueError('Probe cell IDs differ from the frozen raw cell indices')
            cell_keys=[]
            for index in row['cell_indices']:
                index=int(index)
                if not 0<=index<a.n_obs or str(a.obs.iloc[index][donor_column])!=donor:
                    raise ValueError('Probe cell index does not belong to its canonical donor')
                key=(path,index)
                if key in seen: raise ValueError('A raw cell appears in more than one frozen probe')
                seen.add(key)
                vector=a.X[index]
                vector=vector.toarray().reshape(-1) if sparse.issparse(vector) else np.asarray(vector).reshape(-1)
                raw=checked_counts(vector[info['order']])
                h=hashlib.sha256(info['gene_axis_sha256'].encode());h.update(np.asarray(raw,dtype='<f8').tobytes())
                raw_hash=h.hexdigest()
                stable_id=str(a.obs.iloc[index]['soma_joinid']) if 'soma_joinid' in a.obs else str(a.obs_names[index])
                cell_key=content_hash([info['sha256'],stable_id])
                cache[cell_key]={'path':path,'raw_index':index,'cell_id':stable_id,'donor_id':donor,
                    'site':site,'raw_profile_hash':raw_hash}
                cell_keys.append(cell_key)
            probe_cells[row['candidate_id']]=cell_keys
        results={};failures={}
        for model in models:
            try: loaded,contract=load_assets(assets_root,model)
            except (ValueError,FileNotFoundError) as error:
                failures[model]=str(error);continue
            recipe=contract['recipe'];vocab=loaded['vocab'];axes={}
            if recipe['kind']=='geneformer':
                axes={path:geneformer_axis(info['feature_ids'],vocab,loaded['medians'],loaded['mapping'])
                      for path,info in source_info.items()}
            elif recipe['kind']=='scbert':
                axes={path:scbert_axis(info['feature_names'],loaded['gene_order'])
                      for path,info in source_info.items()}
            else:
                for path,info in source_info.items():
                    indices=np.asarray([i for i,g in enumerate(info['feature_names']) if g in vocab],dtype=int)
                    axes[path]={'indices':indices,'tokens':np.asarray([vocab[info['feature_names'][i]] for i in indices],dtype=np.int64)}
            mapping_report={}
            for source,axis in axes.items():
                if recipe['kind']=='scgpt':
                    mapping_report[source]={'raw_feature_count':source_info[source]['genes'],
                        'mapped_feature_count':len(axis['indices']),
                        'distinct_original_token_ids':len(set(map(int,axis['tokens']))),
                        'duplicate_mapped_features':len(axis['tokens'])-len(set(map(int,axis['tokens'])))}
                else:
                    mapping_report[source]={'raw_feature_count':source_info[source]['genes'],
                        'mapped_feature_count':axis['mapped_source_features'],
                        'collapsed_gene_count':axis['collapsed_gene_count'],
                        'duplicate_source_features_collapsed':axis['duplicate_source_features_collapsed']}
            encoded={};native_owners={};native_counts=Counter();raw_owners={};duplicate_token_cells=0
            path=output/(model+'.cells.jsonl.gz');part=path.with_name(path.name+'.part')
            with gzip.open(part,'xt',compresslevel=1) as stream:
                for key,cell in sorted(cache.items(),key=lambda item:(item[1]['path'],item[1]['raw_index'])):
                    seed=cell_seed(query_seed,model,cell['raw_profile_hash'])
                    vector=handles[cell['path']].X[cell['raw_index']]
                    vector=vector.toarray().reshape(-1) if sparse.issparse(vector) else np.asarray(vector).reshape(-1)
                    raw=checked_counts(vector[source_info[cell['path']]['order']])
                    if recipe['kind']=='scgpt':
                        view=scgpt_cell(raw,source_info[cell['path']]['feature_names'],vocab,
                            rng=np.random.RandomState(seed),max_tokens=recipe['max_tokens'],n_bins=recipe['n_bins'],axis=axes[cell['path']])
                    elif recipe['kind']=='scbert':
                        view=scbert_cell(raw,axes[cell['path']],bin_num=recipe['n_bins'])
                    else:
                        view=geneformer_cell(raw,axes[cell['path']],vocab,
                            max_tokens=recipe['max_tokens'],special_tokens=recipe['include_special_tokens'])
                    input_hash=native_input_hash(view)
                    duplicate_token_cells+=int(view.get('duplicate_expressed_token_ids_before_truncation',0)>0)
                    mask_seed=cell_seed(query_seed,model,input_hash,'evaluation-mask')
                    item={**{k:cell[k] for k in ('cell_id','donor_id','site','raw_index','raw_profile_hash')},
                          'cell_view_id':key,'model':model,**view,'native_input_sha256':input_hash,
                          'input_rng_seed':seed,'evaluation_mask_seed':mask_seed,
                          'evaluation_mask_positions':evaluation_mask(view['input_ids'],vocab,mask_seed),
                          'checkpoint_contract_sha256':content_hash(contract)}
                    stream.write(json.dumps(item,separators=(',',':'))+'\n')
                    encoded[key]={'length':len(view['input_ids']),'native_input_sha256':input_hash}
                    native_counts[input_hash]+=1
                    native_owners.setdefault(input_hash,set()).add(cell['donor_id'])
                    raw_owners.setdefault(cell['raw_profile_hash'],set()).add(cell['donor_id'])
            part.replace(path)
            probe_path=output/(model+'.probes.jsonl.gz');part=probe_path.with_name(probe_path.name+'.part')
            with gzip.open(part,'xt',compresslevel=1) as stream:
                for row in rows:
                    keys=probe_cells[row['candidate_id']]
                    probe={**row,'cell_view_ids':keys,'native_input_cells_file':path.name,
                        'native_probe_content_sha256':content_hash([encoded[k]['native_input_sha256'] for k in keys]),
                        'padded_length':max(encoded[k]['length'] for k in keys),'pad_token_id':int(vocab['<pad>']),
                        'pad_value':-2 if recipe['kind']=='scgpt' else None,'model':model,
                        'frozen_native_input_required':True,'legacy_retokenization_allowed':False}
                    stream.write(json.dumps(probe,separators=(',',':'))+'\n')
            part.replace(probe_path)
            results[model]={'contract':contract,'cells':len(encoded),'probes':len(rows),
                'checkpoint_gene_mapping':mapping_report,
                'cells_with_duplicate_expressed_token_ids_before_truncation':duplicate_token_cells,
                'unique_unpadded_native_inputs':len(native_counts),
                'native_input_groups_shared_across_donors':sum(len(v)>1 for v in native_owners.values()),
                'native_input_duplicate_rows_beyond_one':sum(n-1 for n in native_counts.values()),
                'raw_profile_groups_shared_across_donors':sum(len(v)>1 for v in raw_owners.values()),
                'native_hash_definition':'unpadded unmasked original token IDs and discrete values only; no donor/cell/role/seed fields',
                'post_split_native_duplicates_dropped':False,'query_masks_equal_for_identical_native_inputs':True,
                'cells_file':{'path':path.name,'sha256':digest(path),'bytes':path.stat().st_size},
                'probes_file':{'path':probe_path.name,'sha256':digest(probe_path),'bytes':probe_path.stat().st_size}}
        if any(digest(path)!=info['sha256'] for path,info in source_info.items()):
            raise ValueError('A raw H5AD changed while frozen views were being exported')
        summary={'status':'native_input_views_exported' if not failures else 'native_input_views_partial_assets_missing',
                 'raw_manifest_sha256':digest(manifest_path),'query_seed':query_seed,
                 'raw_sources':{p:{k:v for k,v in info.items() if k in ('sha256','cells','genes','gene_axis_sha256')}
                                for p,info in source_info.items()},'models':results,'failures':failures,
                 'target_labels_used_for_input_selection':False,'post_split_input_dropping':False,
                 'model_weights_downloaded':False,'model_weights_loading_verified':False,
                 'implementation_sha256':digest(__file__),
                 'software_versions':{'python':sys.version.split()[0],'numpy':np.__version__,
                                      'anndata':anndata.__version__},
                 'full_upstream_pipeline_equivalence_claimed':False,
                 'limitations':['Per-cell fixed-vocabulary recipe, no HVG or feature filter fit on holdout.',
                     'Ports the pinned upstream kernels with explicitly frozen per-profile RNG; this is not a claim to reproduce original pretraining data selection.',
                     'Evaluation mask definition is a separate, prespecified gene-only scoring policy.',
                     'Native token collisions can arise through ranking/binning/truncation and are reported without post-label filtering.',
                     'Strict original-weight/vocabulary/model-head preflight remains necessary before checkpoint control or training.']}
        atomic_json(output/'native_input_summary.json',summary)
        print(json.dumps({'status':summary['status'],'models':{m:{k:v[k] for k in ('cells','probes','unique_unpadded_native_inputs','native_input_groups_shared_across_donors')} for m,v in results.items()},'failures':failures},indent=2),flush=True)
        return summary
    finally:
        for handle in handles.values():handle.file.close()
