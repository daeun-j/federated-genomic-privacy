#!/usr/bin/env python3
"""Freeze utility-only donor/pool roles before downloading additional labelled cells."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'src'))
from fedgfm_privacy.core.io import sha256,write_json,write_records,read_records

DATASET='3faad104-2ab8-4434-816d-474d8d2641db'
PANEL={
    'B':['naive B cell','memory B cell','transitional stage B cell'],
    'NK':['natural killer cell','CD16-negative, CD56-bright natural killer cell, human'],
    'T':['central memory CD4-positive, alpha-beta T cell','naive thymus-derived CD4-positive, alpha-beta T cell',
         'effector memory CD8-positive, alpha-beta T cell','naive thymus-derived CD8-positive, alpha-beta T cell',
         'effector memory CD4-positive, alpha-beta T cell','regulatory T cell','gamma-delta T cell',
         'CD4-positive, alpha-beta cytotoxic T cell','central memory CD8-positive, alpha-beta T cell',
         'mucosal invariant T cell','CD4-positive, alpha-beta T cell','CD8-positive, alpha-beta T cell'],
}


def stable(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def allocate_pools(people,counts,seed=1729):
    from scipy.optimize import milp,Bounds,LinearConstraint
    roles=list(counts);pools=sorted(set(people.physical_batch_id));n=len(pools)*len(roles)
    coefficients=[];lower=[];upper=[]
    def constraint(vector,lo,hi):coefficients.append(vector);lower.append(lo);upper.append(hi)
    for index,pool in enumerate(pools):
        vector=np.zeros(n);vector[index*3:index*3+3]=1;constraint(vector,1,1)
    for role,count in enumerate(counts.values()):
        vector=np.zeros(n)
        for index,pool in enumerate(pools):vector[index*3+role]=int(people.physical_batch_id.eq(pool).sum())
        constraint(vector,count,count)
        for site in sorted(set(people.site)):
            vector=np.zeros(n);target=count*float(people.site.eq(site).mean())
            for index,pool in enumerate(pools):
                vector[index*3+role]=int((people.physical_batch_id.eq(pool)&people.site.eq(site)).sum())
            constraint(vector,max(1,np.floor(target)-3),np.ceil(target)+3)
    objective=np.asarray([int(stable([seed,pool,role])[:8],16)/2**32 for pool in pools for role in roles])
    import os
    bounds=Bounds(0,1)
    if os.environ.get('LEAN48_RECEIPT'):
        frozen=json.loads(Path(os.environ['LEAN48_RECEIPT']).read_text())['models']['geneformer-v1-10m']['utility']['pools']
        if set(pools)!=set(frozen):raise ValueError('Utility reserve pool roster changed')
        fixed=np.asarray([float(frozen[pool]==role) for pool in pools for role in roles])
        bounds=Bounds(fixed,fixed)
    result=milp(objective,integrality=np.ones(n),bounds=bounds,
        constraints=LinearConstraint(np.asarray(coefficients),lower,upper),options={'time_limit':60.,'mip_rel_gap':.05})
    if result.x is None or not np.allclose(result.x,np.round(result.x),atol=1e-5):
        raise ValueError('Cannot freeze requested donor counts with pool-disjoint utility roles; no donor-level fallback')
    assignment={pool:roles[int(np.argmax(result.x[index*3:index*3+3]))] for index,pool in enumerate(pools)}
    actual=Counter(people.physical_batch_id.map(assignment))
    if dict(actual)!=counts:raise ValueError('Utility role solution violates exact donor counts')
    return assignment,{'solver_status':int(result.status),'optimal':bool(result.success),
        'mip_gap':float(result.mip_gap),'pool_disjoint':True,'actual_counts':dict(actual)}


def prepare(metadata,assignments,output,*,cap=16,counts=None):
    metadata,assignments,output=Path(metadata),Path(assignments),Path(output)
    if output.exists():raise FileExistsError('Utility selection/roles are immutable; use a fresh output')
    inventory=json.loads((metadata/'source_metadata_complete.json').read_text())
    source=metadata/'source_obs_pool_metadata.parquet'
    if sha256(source)!=inventory['output_sha256'][source.name]:raise ValueError('Author cell/donor/pool mapping changed')
    roster=pd.read_csv(assignments,dtype=str)
    if roster.donor_id.duplicated().any():raise ValueError('Membership donor roster is not unique')
    people=roster[roster.split.eq('validation')].copy()
    if counts is None:counts={'train':88,'validation':44,'test':44}
    if len(people)!=sum(counts.values()):raise ValueError('Use the complete predefined reserve, never privacy test donors')
    people['source_donor_id']=people.donor_id.str.split(':').str[-1]
    people['documented_pool_id']=people.physical_batch_id.str.split(':').str[-1]
    frame=pd.read_parquet(source)
    frame=frame[frame.assay.eq("10x 3' v2")&frame.disease.eq('normal')&frame.is_primary_data.eq(True)].copy()
    lookup={fine:coarse for coarse,values in PANEL.items() for fine in values}
    frame['utility_label']=frame.cell_type.map(lookup)
    frame=frame[frame.utility_label.notna()].merge(people[['donor_id','source_donor_id','documented_pool_id','site','physical_batch_id']],
        on=['source_donor_id','documented_pool_id'],how='inner',validate='many_to_one',suffixes=('_census',''))
    coverage=frame.groupby(['donor_id','utility_label']).size().unstack(fill_value=0).reindex(people.donor_id,fill_value=0)
    if set(coverage.columns)!=set(PANEL) or not coverage.ge(1).all().all():
        raise ValueError('Prespecified B/NK/T panel lacks a class for a reserve donor; do not silently remove that person')
    pools,report=allocate_pools(people,counts)
    people['evaluation_split']=people.physical_batch_id.map(pools)
    frame['evaluation_split']=frame.physical_batch_id.map(pools)
    frame['selection_order']=frame.observation_joinid.astype(str).map(lambda x:stable([1729,'utility-cell',x]))
    selected=frame.sort_values('selection_order').groupby(['donor_id','utility_label'],observed=True).head(cap).copy()
    if selected.observation_joinid.duplicated().any():raise ValueError('Utility cell appears twice')
    output.mkdir(parents=True)
    people.to_csv(output/'utility_donor_roles.csv',index=False)
    selected.to_parquet(output/'selected_cells.parquet',index=False)
    coverage.to_csv(output/'source_type_coverage.csv')
    balance=frame[['donor_id','age','sex']].drop_duplicates()
    if balance.donor_id.duplicated().any():raise ValueError('Conflicting author age/sex for one utility donor')
    balance=people[['donor_id','evaluation_split']].merge(balance,on='donor_id',validate='one_to_one')
    balance.groupby('evaluation_split').agg(donors=('donor_id','size'),mean_age=('age','mean'),
        female_fraction=('sex',lambda x:float(x.eq('female').mean()))).to_csv(output/'clinical_balance.csv')
    write_json(output/'selection.json',{'membership_assignments_sha256':sha256(assignments),
        'original_metadata_sha256':sha256(source),'dataset_id':DATASET,'census_version':'2025-11-08',
        'panel':PANEL,'cell_cap_per_donor_type':cap,'cell_selection_seed':1729,
        'scope':'three_broad_PBMC_classes_not_all_fine_cell_types','reserve_donors':len(people),
        'selected_cells':len(selected),'roles':report,'target_membership_scores_used':False,
        'raw_counts_downloaded':False,'hashes':{name:sha256(output/name) for name in (
            'utility_donor_roles.csv','selected_cells.parquet','source_type_coverage.csv','clinical_balance.csv')}})
    return len(selected)


def download(output):
    import cellxgene_census as api
    from scipy import sparse
    output=Path(output);selection=json.loads((output/'selection.json').read_text())
    for name,value in selection['hashes'].items():
        if sha256(output/name)!=value:raise ValueError('Frozen utility selection changed')
    if (output/'READY.json').exists():raise FileExistsError('Utility raw download is already complete')
    selected=pd.read_parquet(output/'selected_cells.parquet');records=[];raw_hashes={}
    with api.open_soma(census_version=selection['census_version'],tiledb_config={
        'sm.compute_concurrency_level':'2','sm.io_concurrency_level':'4'}) as census:
        obs=pd.concat([t.to_pandas() for t in census['census_data']['homo_sapiens'].obs.read(
            value_filter=f'dataset_id == "{DATASET}" and is_primary_data == True',
            column_names=['soma_joinid','observation_joinid','donor_id','cell_type','assay'])],ignore_index=True)
        obs['observation_joinid']=obs.observation_joinid.astype(str)
        selected=selected.merge(obs,on='observation_joinid',how='left',validate='one_to_one',suffixes=('','_live'))
        if (selected.soma_joinid.isna().any() or not selected.source_donor_id.astype(str).eq(selected.donor_id_live.astype(str)).all()
                or not selected.cell_type.astype(str).eq(selected.cell_type_live.astype(str)).all()
                or not selected.assay.astype(str).eq(selected.assay_live.astype(str)).all()):
            raise ValueError('Utility source cell/donor/type differs from pinned Census')
        for split in ('train','validation','test'):
            wanted=selected[selected.evaluation_split.eq(split)].copy();path=output/(split+'.h5ad')
            if path.exists():raise FileExistsError('Partial utility raw file exists; inspect it instead of overwriting')
            data=api.get_anndata(census,organism='Homo sapiens',X_name='raw',
                obs_coords=wanted.soma_joinid.to_numpy(dtype=np.int64),
                obs_column_names=['soma_joinid','donor_id','cell_type'],var_column_names=['feature_id','feature_name'])
            data.X=sparse.csr_matrix(data.X)
            if data.n_obs!=len(wanted) or set(map(int,data.obs.soma_joinid))!=set(map(int,wanted.soma_joinid)):
                raise ValueError('Utility raw download omitted/added selected cells')
            info=wanted.set_index('soma_joinid').loc[data.obs.soma_joinid.to_numpy()]
            for name in ('donor_id','utility_label','physical_batch_id','evaluation_split','site'):
                data.obs['canonical_donor_id' if name=='donor_id' else name]=info[name].astype(str).to_numpy()
            if (not np.isfinite(data.X.data).all() or (data.X.data<0).any()
                    or not np.equal(data.X.data,np.floor(data.X.data)).all() or (np.asarray(data.X.sum(1)).ravel()<=0).any()):
                raise ValueError('Utility matrix is not original integer raw counts')
            for column in data.obs:
                if isinstance(data.obs[column].dtype,pd.CategoricalDtype) or data.obs[column].dtype.name.startswith('string'):
                    data.obs[column]=data.obs[column].astype(str).astype(object)
            data.write_h5ad(path,compression='gzip');raw_hashes[str(path.resolve())]=sha256(path)
            for index in range(data.n_obs):
                row=data.obs.iloc[index];donor=str(row.canonical_donor_id)
                records.append({'family':'GEFM','task':'OneK1K_B_NK_T','candidate_id':'utility:'+str(row.soma_joinid),
                    'donor_id':donor,'group_id':donor,'group_unit':'donor','label':str(row.utility_label),
                    'evaluation_split':split,'h5ad_path':str(path.resolve()),'cell_indices':[index],
                    'physical_batch_id':str(row.physical_batch_id),'site':str(row.site)})
    write_records(output/'utility.jsonl.gz',records)
    write_json(output/'READY.json',{'status':'actual_labelled_raw_utility_ready','family':'GEFM',
        'manifest_sha256':sha256(output/'utility.jsonl.gz'),'raw_sources_sha256':raw_hashes,
        'selection_sha256':sha256(output/'selection.json'),'roles_disjoint_by_donor_and_pool':True})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','download']);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--metadata',type=Path);p.add_argument('--assignments',type=Path)
    args=p.parse_args()
    if args.stage=='prepare':
        if args.metadata is None or args.assignments is None:p.error('prepare needs --metadata and --assignments')
        print('Selected utility cells:',prepare(args.metadata,args.assignments,args.output),flush=True)
    else:download(args.output)


if __name__=='__main__':main()
