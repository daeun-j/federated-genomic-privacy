"""Frozen views bind native content, source ownership and planned role metadata.

These are data-only tests. They do not load or execute a model/checkpoint.
"""
from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from fedgfm_privacy.core.donor_native_inputs import digest, export_views
from fedgfm_privacy.core.frozen_native_view import FrozenNativeView


def read_rows(path):
    with gzip.open(path,'rt') as stream:return [json.loads(line) for line in stream]


@pytest.fixture
def frozen(tmp_path):
    import anndata as ad
    import pandas as pd
    from scipy import sparse
    assets=tmp_path/'assets';assets.mkdir();files={}
    for name,value in {
        'scgpt/vocab.json':{'<pad>':0,'<cls>':1,'A':7,'B':11,'C':13},
        'scgpt/args.json':{'n_bins':51},
        'source/scgpt_preprocess.py':'# Explicit synthetic source binding for data tests',
        'source/scgpt_gene_tokenizer.py':'# Explicit synthetic source binding for data tests',
    }.items():
        path=assets/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value) if isinstance(value,dict) else value)
        files[name]={'sha256':digest(path),'url':'fixture://'+name}
    (assets/'asset_manifest.json').write_text(json.dumps({'files':files,'model_weights_downloaded':False}))
    obs=pd.DataFrame({'canonical_subject_code':['d0']*64+['d1']*64,'soma_joinid':range(128)},
                     index=[str(i) for i in range(128)])
    var=pd.DataFrame({'feature_id':['ENSGA','ENSGB','ENSGC'],'feature_name':['A','B','C']},index=['0','1','2'])
    source=tmp_path/'raw.h5ad'
    ad.AnnData(sparse.csr_matrix(np.tile([4,2,1],(128,1))),obs=obs,var=var).write_h5ad(source)
    rows=[{'candidate_id':f'd{d}:p{p}','donor_id':f'd{d}','site':'site','h5ad_path':str(source),
           'cell_indices':list(range(d*64+p*16,d*64+(p+1)*16)),
           'cell_ids':[str(i) for i in range(d*64+p*16,d*64+(p+1)*16)],
           'split':'train' if d==0 else 'holdout','member':1-d,
           'data_condition':'primary_same_cell_type'} for d in range(2) for p in range(4)]
    manifest=tmp_path/'queries.jsonl';manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    views=tmp_path/'views';export_views(manifest,assets,views,models=['scgpt'])
    return {'assets':assets,'summary':views/'native_input_summary.json','manifest':manifest,'rows':rows,
            'cells':views/'scgpt.cells.jsonl.gz','probes':views/'scgpt.probes.jsonl.gz','source':source}


def load(frozen,**kwargs):
    return FrozenNativeView(frozen['summary'],'scgpt',assets_root=frozen['assets'],
                            raw_manifest_path=frozen['manifest'],**kwargs)


def rewrite_native(frozen,which,mutate):
    path=frozen[which];rows=read_rows(path);mutate(rows)
    with gzip.open(path,'wt') as stream:
        for row in rows:stream.write(json.dumps(row)+'\n')
    summary=json.loads(frozen['summary'].read_text())
    entry=summary['models']['scgpt'][which+'_file'];entry['sha256']=digest(path);entry['bytes']=path.stat().st_size
    frozen['summary'].write_text(json.dumps(summary))


def test_load_preserves_original_ids_and_returns_mutable_copies(frozen):
    view=load(frozen);row=frozen['rows'][0]
    assert view.raw_manifest_verified and view.max_len==1200 and view.pad_token_id==0
    assert view.vocab=={'<pad>':0,'<cls>':1,'A':7,'B':11,'C':13}
    tokens=view.tokens_for_probe(row);masks=view.masks_for_probe(row)
    assert len(tokens)==16 and len(masks)==16
    assert tokens[0][0]==[1,7,11,13] and masks[0]==masks[1]
    tokens[0][0][0]=999;masks[0].append(999)
    assert view.tokens_for_probe(row)[0][0][0]==1
    assert 999 not in view.masks_for_probe(row)[0]
    assert not view.metadata()['model_weights_loading_verified']


@pytest.mark.parametrize('key,value',[
    ('candidate_id','unknown'),('donor_id','d1'),('site','different'),('split','holdout'),
    ('member',0),('data_condition','mixed'),('cell_indices',list(range(16,32))),
    ('cell_ids',[str(i) for i in range(16,32)]),('h5ad_path','/different/source.h5ad'),
])
def test_callers_cannot_reassign_cached_cells_or_labels(frozen,key,value):
    view=load(frozen);row=deepcopy(frozen['rows'][0]);row[key]=value
    with pytest.raises(ValueError):view.tokens_for_probe(row)
    with pytest.raises(ValueError):view.masks_for_probe(row)


def test_frozen_file_hashes_are_checked_before_read(frozen):
    with frozen['cells'].open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='file changed'):load(frozen)


def test_original_raw_file_and_manifest_hashes_are_checked(frozen):
    frozen['manifest'].write_text(frozen['manifest'].read_text()+'\n')
    with pytest.raises(ValueError,match='manifest changed'):load(frozen)


def test_planned_summary_hash_is_checked(frozen):
    with pytest.raises(ValueError,match='planned hash'):load(frozen,expected_summary_sha256='0'*64)


def test_native_role_tamper_is_detected_even_with_reset_file_checksums(frozen):
    def change(rows):
        for r in rows:
            if r['donor_id']=='d0':r['split']='holdout';r['member']=0
    rewrite_native(frozen,'probes',change)
    with pytest.raises(ValueError,match='source/identity/role/condition'):load(frozen)


def test_original_token_id_tamper_is_detected_after_reset_file_checksums(frozen):
    rewrite_native(frozen,'cells',lambda rows:rows[0]['input_ids'].__setitem__(1,2))
    with pytest.raises(ValueError,match='original token IDs'):load(frozen)


def test_eval_mask_semantics_are_checked_after_reset_file_checksums(frozen):
    rewrite_native(frozen,'cells',lambda rows:rows[0].__setitem__('evaluation_mask_positions',[0]))
    with pytest.raises(ValueError,match='evaluation mask'):load(frozen)


def test_live_assets_cannot_change_under_a_frozen_contract(frozen):
    (frozen['assets']/'scgpt/vocab.json').write_text('{}')
    with pytest.raises(ValueError,match='native asset'):load(frozen)


def test_configuration_does_not_reselect_token_span_or_gene_axis(frozen):
    view=load(frozen)
    view.validate_configuration({'backbone':'scgpt','max_tokens':1200,'gene_column':'feature_name',
                                 'n_bins':51,'vocab_path':str(frozen['assets']/'scgpt/vocab.json')})
    for config in ({'backbone':'scgpt','max_tokens':100},{'backbone':'scgpt','gene_column':'feature_id'},
                   {'backbone':'geneformer-v1-10m'},{'backbone':'scgpt','n_bins':50}):
        with pytest.raises(ValueError):view.validate_configuration(config)


def test_missing_live_manifest_does_not_claim_its_verification(frozen):
    view=FrozenNativeView(frozen['summary'],'scgpt',assets_root=frozen['assets'])
    assert not view.raw_manifest_verified and not view.metadata()['live_raw_manifest_verified']
    view.bind_raw_manifest(frozen['manifest'])
    assert view.raw_manifest_verified


def test_v4_canonical_donor_id_is_used_without_relabeling_source_donor_ids(frozen,tmp_path):
    import anndata
    source=anndata.read_h5ad(frozen['source'])
    source.obs=source.obs.rename(columns={'canonical_subject_code':'canonical_donor_id'})
    source.obs['donor_id']=['source_0']*64+['source_1']*64
    source.write_h5ad(frozen['source'])
    destination=tmp_path/'v4_native'
    export_views(frozen['manifest'],frozen['assets'],destination,models=['scgpt'])
    view=FrozenNativeView(destination/'native_input_summary.json','scgpt',
        assets_root=frozen['assets'],raw_manifest_path=frozen['manifest'])
    assert len(view.tokens_for_probe(frozen['rows'][0]))==16
