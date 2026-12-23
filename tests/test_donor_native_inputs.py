"""Native-input invariants and parity against downloaded official kernels."""
import ast
from collections import Counter
import gzip
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import typing

import numpy as np
import pytest

from fedgfm_privacy.core.donor_native_inputs import (
    scgpt_digitize, scgpt_cell, geneformer_axis, geneformer_cell, evaluation_mask,
    validate_vocabulary, checked_counts, native_input_hash, cell_seed, export_views, digest,
)


def test_scgpt_ties_use_both_sides_and_are_reproducible():
    x=np.array([1.,1.,1.,2.,3.]);bins=np.array([1.,1.,1.,2.,3.])
    rng=np.random.RandomState(7)
    expected=np.ceil(rng.rand(len(x))*(np.digitize(x,bins,right=True)-np.digitize(x,bins))+
                     np.digitize(x,bins)).astype(int)
    assert np.array_equal(scgpt_digitize(x,bins,np.random.RandomState(7)),expected)
    assert len(set(expected[:3]))>1


def test_scgpt_random_selection_is_not_top_expression_selection():
    names=np.array(['g'+str(i) for i in range(10)])
    vocab={'<pad>':0,'<cls>':1,**{g:i+2 for i,g in enumerate(names)}}
    view=scgpt_cell(np.arange(1,11),names,vocab,rng=np.random.RandomState(5),max_tokens=4)
    assert view['input_ids'][0]==1
    assert len(view['input_ids'])==4
    assert set(view['input_ids'][1:])!={9,10,11}
    assert view['truncated_genes']==7


def test_scgpt_preserves_original_ids_and_declares_repeated_symbol_tokens():
    vocab={'<pad>':0,'<cls>':1,'A':7,'B':11}
    names=np.array(['A','A','B','not_in_vocab'])
    view=scgpt_cell([4,5,6,10],names,vocab,rng=np.random.RandomState(1),max_tokens=10)
    assert view['input_ids']==[1,7,7,11]
    assert view['duplicate_expressed_token_ids_before_truncation']==1
    assert all(1<=v<=50 for v in view['values'][1:])


def test_geneformer_maps_aliases_and_sums_before_ranking():
    vocab={'<pad>':0,'<mask>':1,'A':10,'B':20}
    axis=geneformer_axis(['A','old_A','B','unknown'],vocab,{'A':1,'B':2},{'A':'A','OLD_A':'A','B':'B'})
    assert axis['genes']==['B','A']
    assert axis['duplicate_source_features_collapsed']==1
    view=geneformer_cell([2,3,4,9],axis,vocab,max_tokens=2048,special_tokens=False)
    assert view['input_ids']==[10,20]


def test_h5ad_duplicate_groups_keep_first_seen_mapped_order_not_lexicographic():
    vocab={'<pad>':0,'<mask>':1,'A':2,'Z':3,'C':4}
    axis=geneformer_axis(['A1','A2','B1','B2','C1'],vocab,{'A':1,'Z':1,'C':1},
                        {'A1':'Z','A2':'A','B1':'Z','B2':'A','C1':'C'})
    assert axis['genes']==['C','Z','A']


def test_geneformer_versions_special_tokens_and_span_are_separate():
    vocab={'<pad>':0,'<mask>':1,'<cls>':2,'<eos>':3,'A':4,'B':5,'C':6}
    axis=geneformer_axis(['A','B','C'],vocab,{'A':1,'B':1,'C':1},{'A':'A','B':'B','C':'C'})
    assert geneformer_cell([1,3,2],axis,vocab,max_tokens=4,special_tokens=True)['input_ids']==[2,5,6,3]
    assert geneformer_cell([1,3,2],axis,vocab,max_tokens=2,special_tokens=False)['input_ids']==[5,6]


@pytest.mark.parametrize('raw',[[0,0],[-1,4],[np.nan,2],[1.25,2],[np.inf,2]])
def test_invalid_raw_counts_cannot_be_silently_normalized(raw):
    with pytest.raises(ValueError):checked_counts(raw)


def test_vocabulary_cannot_append_or_alias_token_ids():
    with pytest.raises(ValueError):validate_vocabulary({'gene':2},('<pad>',))
    with pytest.raises(ValueError):validate_vocabulary({'<pad>':0,'a':1,'b':1},('<pad>',))
    with pytest.raises(ValueError):validate_vocabulary({'<pad>':0,'a':8},('<pad>',),8)


def test_same_native_input_hash_does_not_include_labels_or_cell_identity():
    a={'input_ids':[3,4],'values':[1,5],'donor_id':'x','member':1}
    b={'input_ids':[3,4],'values':[1,5],'donor_id':'y','member':0}
    assert native_input_hash(a)==native_input_hash(b)
    assert cell_seed(1729,'model',native_input_hash(a),'evaluation-mask')==cell_seed(1729,'model',native_input_hash(b),'evaluation-mask')


def test_fixed_mask_excludes_original_special_ids():
    vocab={'<pad>':0,'<mask>':1,'<cls>':2,'<eos>':3,'A':9,'B':17}
    result=evaluation_mask([2,9,17,3,0],vocab,23,ratio=1)
    assert result==[1,2]


ASSETS=Path(__file__).resolve().parents[2]/'local_public_data_2026-10-26/donor_redesign/native_assets'


def official_functions(path,names,environment):
    if not path.exists():pytest.skip('Official small source asset has not been downloaded')
    tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    code=compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec')
    exec(code,environment)
    return environment


def test_scgpt_digitizer_matches_downloaded_official_function():
    env=official_functions(ASSETS/'source/scgpt_preprocess.py',{'_digitize'},{'np':np})
    values=np.array([1.,1.,1.,2.,2.,4.,9.]);bins=np.quantile(values,np.linspace(0,1,50))
    saved=np.random.get_state()
    try:
        np.random.seed(17);expected=env['_digitize'](values,bins)
    finally:np.random.set_state(saved)
    assert np.array_equal(expected,scgpt_digitize(values,bins,np.random.RandomState(17)))


def test_scgpt_truncation_matches_official_tokenize_and_pad_kernels():
    environment={**vars(typing),'np':np,'torch':SimpleNamespace(Tensor=np.ndarray,stack=lambda xs,dim=0:np.stack(xs,axis=dim)),
                 'Vocab':dict}
    env=official_functions(ASSETS/'source/scgpt_gene_tokenizer.py',{'tokenize_batch','pad_batch'},environment)
    digit=official_functions(ASSETS/'source/scgpt_preprocess.py',{'_digitize'},{'np':np})
    raw=np.array([1,1,1,2,2,3,5,8,13,21],dtype=float)
    names=np.array(['g'+str(i) for i in range(len(raw))]);vocab={'<pad>':0,'<cls>':1,**{g:i+2 for i,g in enumerate(names)}}
    values=np.log1p(raw/raw.sum()*10000);bins=np.quantile(values,np.linspace(0,1,50))
    state=np.random.get_state()
    try:
        np.random.seed(31);binned=digit['_digitize'](values,bins)
        batch=env['tokenize_batch'](binned[None,:],np.array([vocab[g] for g in names]),
            return_pt=False,append_cls=True,include_zero_gene=False,cls_id=vocab['<cls>'])
        oracle=env['pad_batch'](batch,4,vocab,pad_token='<pad>',pad_value=-2,cls_appended=True)
    finally:np.random.set_state(state)
    actual=scgpt_cell(raw,names,vocab,rng=np.random.RandomState(31),max_tokens=4)
    assert actual['input_ids']==oracle['genes'][0].tolist()
    assert actual['values']==oracle['values'][0].astype(int).tolist()


@pytest.mark.parametrize('special,max_tokens',[(False,2048),(True,4096)])
def test_geneformer_crop_and_specials_match_official_format_function(special,max_tokens):
    path=ASSETS/'source/geneformer_tokenizer.py'
    if not path.exists():pytest.skip('Official small source asset has not been downloaded')
    tree=ast.parse(path.read_text());nodes=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='format_cell_features']
    assert len(nodes)==1
    vocab={'<pad>':0,'<mask>':1,'<cls>':2,'<eos>':3,**{'g'+str(i):i+4 for i in range(5000)}}
    mock=SimpleNamespace(special_token=special,model_input_size=max_tokens,gene_token_dict=vocab,keep_counts=False)
    env={'np':np,'keep_uncropped_input_ids':False,'self':mock}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
    genes=['g'+str(i) for i in range(5000)];raw=np.arange(1,5001)
    axis=geneformer_axis(genes,vocab,{g:1 for g in genes},{g.upper():g for g in genes})
    ranked=axis['tokens'][np.argsort(-raw)]
    expected=env['format_cell_features']({'input_ids':ranked.copy()})['input_ids']
    actual=geneformer_cell(raw,axis,vocab,max_tokens=max_tokens,special_tokens=special)['input_ids']
    assert actual==list(map(int,expected))


def test_geneformer_alias_collapse_matches_downloaded_official_h5ad_function(tmp_path):
    import anndata as ad
    import pandas as pd
    from scipy import sparse
    env=official_functions(ASSETS/'source/geneformer_tokenizer.py',{'sum_ensembl_ids','rank_genes'},
        {'np':np,'pd':pd,'sp':sparse,'Counter':Counter,'sc':SimpleNamespace(read_h5ad=ad.read_h5ad,concat=ad.concat,AnnData=ad.AnnData),
         'ad':ad,'tqdm':lambda x,**k:x})
    raw=np.array([[2,3,4,9],[1,2,5,0]])
    a=ad.AnnData(sparse.csr_matrix(raw),obs=pd.DataFrame({'n_counts':raw.sum(1)},index=['c0','c1']),
        var=pd.DataFrame({'ensembl_id':['A','OLD_A','B','UNKNOWN']},index=['A','OLD_A','B','UNKNOWN']))
    path=tmp_path/'source.h5ad';a.write_h5ad(path)
    vocab={'<pad>':0,'<mask>':1,'A':10,'B':20};mapping={'A':'A','OLD_A':'A','B':'B'};medians={'A':1,'B':2}
    official=env['sum_ensembl_ids'](path,True,mapping,vocab,None,False,file_format='h5ad',chunk_size=512)
    axis=geneformer_axis(['A','OLD_A','B','UNKNOWN'],vocab,medians,mapping)
    assert list(official.var['ensembl_id_collapsed'])==axis['genes']
    for i in range(2):
        vector=official.X[i].toarray().reshape(-1)
        pos=np.flatnonzero(vector)
        scores=vector[pos]/raw[i].sum()*10000/np.array([medians[g] for g in official.var['ensembl_id_collapsed'].iloc[pos]])
        tokens=np.array([vocab[g] for g in official.var['ensembl_id_collapsed'].iloc[pos]])
        expected=env['rank_genes'](scores,tokens).tolist()
        assert geneformer_cell(raw[i],axis,vocab,max_tokens=2048,special_tokens=False)['input_ids']==expected


def fixture_assets(root):
    files={}
    def save(name,value):
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True)
        if path.suffix=='.pkl':
            with path.open('wb') as stream:pickle.dump(value,stream)
        else:path.write_text(json.dumps(value) if isinstance(value,dict) else value)
        files[name]={'sha256':digest(path),'url':'fixture://'+name}
    save('scgpt/vocab.json',{'<pad>':0,'<cls>':1,'A':2,'B':3,'C':4})
    save('scgpt/args.json',{'n_bins':51})
    save('source/scgpt_preprocess.py','# synthetic asset fixture')
    save('source/scgpt_gene_tokenizer.py','# synthetic asset fixture')
    (root/'asset_manifest.json').write_text(json.dumps({'files':files,'model_weights_downloaded':False}))


def test_export_freezes_content_and_reports_cross_donor_native_duplicates(tmp_path):
    import anndata as ad
    import pandas as pd
    from scipy import sparse
    assets=tmp_path/'assets';assets.mkdir();fixture_assets(assets)
    matrix=np.tile([4,2,1],(128,1))
    obs=pd.DataFrame({'canonical_subject_code':['d0']*64+['d1']*64,
                      'soma_joinid':np.arange(128)},index=[str(i) for i in range(128)])
    var=pd.DataFrame({'feature_id':['ENSGA','ENSGB','ENSGC'],'feature_name':['A','B','C']})
    path=tmp_path/'raw.h5ad';ad.AnnData(sparse.csr_matrix(matrix),obs=obs,var=var).write_h5ad(path)
    rows=[{'candidate_id':f'd{d}:p{p}','donor_id':f'd{d}','site':'site',
           'h5ad_path':str(path),'cell_indices':list(range(d*64+p*16,d*64+(p+1)*16)),
           'member':d} for d in range(2) for p in range(4)]
    manifest=tmp_path/'queries.jsonl';manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    a=export_views(manifest,assets,tmp_path/'views',models=['scgpt'])
    assert a['models']['scgpt']['native_input_groups_shared_across_donors']==1
    assert a['models']['scgpt']['unique_unpadded_native_inputs']==1
    assert a['models']['scgpt']['cells']==128
    assert not a['post_split_input_dropping']
    assert not a['model_weights_loading_verified']
    for r in rows:r['member']=1-r['member']
    manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    b=export_views(manifest,assets,tmp_path/'views-label-swapped',models=['scgpt'])
    with gzip.open(tmp_path/'views/scgpt.cells.jsonl.gz','rt') as f:x=[json.loads(line) for line in f]
    with gzip.open(tmp_path/'views-label-swapped/scgpt.cells.jsonl.gz','rt') as f:y=[json.loads(line) for line in f]
    assert [r['native_input_sha256'] for r in x]==[r['native_input_sha256'] for r in y]
    assert [r['evaluation_mask_positions'] for r in x]==[r['evaluation_mask_positions'] for r in y]


def test_export_rejects_cells_that_change_donor_ownership(tmp_path):
    # The ownership and four-by-sixteen shape must be checked before any assets.
    path=tmp_path/'bad.jsonl';path.write_text(json.dumps({'candidate_id':'x','donor_id':'d','cell_indices':[0]})+'\n')
    with pytest.raises(ValueError,match='four 16-cell'):
        export_views(path,tmp_path/'missing',tmp_path/'views',models=['scgpt'])
