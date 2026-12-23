#!/usr/bin/env python3
"""Prepare a separate within-study blood arm; never replace the four tissues.

Author donor/pool metadata establish within-study identities and shared pools.
They do not certify genome-wide unrelatedness, unknown health status, or
absence from pretraining. Raw downloads are restricted to64fixed cells/person.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'src'))
from fedgfm_privacy.core.io import write_json, write_records, read_records, sha256
from fedgfm_privacy.core.cohort_contract import stable
from fedgfm_privacy.core.donor_contract import raw_cell_profile_hash, probe_profile_hash

DATASET = '3faad104-2ab8-4434-816d-474d8d2641db'
CELL_TYPE = 'central memory CD4-positive, alpha-beta T cell'


def prepare(args):
    output, metadata = args.output.resolve(), args.metadata.resolve()
    if output.exists():
        raise FileExistsError('Do not overwrite a OneK1K source selection')
    output.mkdir(parents=True)
    source = json.loads((metadata/'source_metadata_complete.json').read_text())
    path = metadata/'source_obs_pool_metadata.parquet'
    if sha256(path) != source['output_sha256'][path.name]:
        raise ValueError('Original author donor/pool mapping changed')
    frame = pd.read_parquet(path)
    frame = frame[frame.assay.eq("10x 3' v2") & frame.cell_type.eq(CELL_TYPE)].copy()
    if not frame.observation_joinid.is_unique:
        raise ValueError('Original observations are not unique')
    counts = frame.groupby(['source_donor_id','documented_pool_id'], observed=True).size()
    choices = {}
    for (donor,pool), count in counts.items():
        if count >= 64:
            key = (-int(count),stable([1729,str(donor),str(pool)]))
            if donor not in choices or key < choices[donor][0]:
                choices[donor] = key,str(pool)
    pools = sorted({v[1] for v in choices.values()}, key=lambda x:int(x))
    pool_site = {pool:'blood_pool_group_'+str(i%4) for i,pool in enumerate(pools)}
    selected = frame[[str(p)==choices.get(str(d), (None,None))[1] for d,p in
                      zip(frame.source_donor_id, frame.documented_pool_id)]].copy()
    selected['source_only_cell_order'] = selected.observation_joinid.astype(str).map(lambda x:stable([1729,x]))
    selected = selected.sort_values('source_only_cell_order').groupby('source_donor_id',observed=True).head(64)
    if len(selected)!=64*len(choices):
        raise ValueError('Source-only64cell budgets differ')
    write_json(output/'source_review.json', {
        'source_manifest_path':str(metadata/'source_metadata_complete.json'),
        'source_manifest_sha256':sha256(metadata/'source_metadata_complete.json'),
        'original_metadata_sha256':sha256(path), 'source_study':'OneK1K_Yazar_2022',
        'sources':['https://onek1k.org/','https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE196830'],
        'identity_scope':'OneK1K documented single-subject donor IDs; merge all observations of a source subject, choose one pool before roles.',
        'batch_scope':'Original author pool_number, not inferred from a sample/library ID.',
        'independence_scope':'Within-study distinct author subjects; no new genotype kinship analysis, cross-study linkage, or global unrelatedness certification.',
        'clinical_scope':'Observed original age/sex; normal cell annotation only, unmeasured disease/medication not controlled.',
        'client_construction':'Four simulated blood clients by round-robin assignment of sorted physical pools; not four different tissues or biological groups.',
        'selected_source_subjects':len(choices), 'raw_QC_complete':False})
    selected.to_parquet(output/'selected_author_cells.parquet', index=False)
    if not args.download:
        write_json(output/'METADATA_ONLY.json', {'candidate_subjects':len(choices),
            'raw_counts_downloaded':False,'training_ready':False})
        return
    import cellxgene_census as api
    import anndata
    with api.open_soma(census_version='2025-11-08',tiledb_config={
        'sm.compute_concurrency_level':'2','sm.io_concurrency_level':'4','soma.init_buffer_bytes':'16777216'}) as census:
        columns = ['soma_joinid','dataset_id','donor_id','observation_joinid','cell_type','assay','disease','is_primary_data']
        tables = census['census_data']['homo_sapiens'].obs.read(
            value_filter=f'dataset_id == "{DATASET}" and is_primary_data == True and disease == "normal"',
            column_names=columns)
        obs = pd.concat((t.to_pandas() for t in tables),ignore_index=True)
        obs['observation_joinid'] = obs.observation_joinid.astype(str)
        selected['observation_joinid'] = selected.observation_joinid.astype(str)
        selected = selected.merge(obs[['soma_joinid','observation_joinid','donor_id']],
            on='observation_joinid',how='left',validate='one_to_one',suffixes=('','_census'))
        if selected.soma_joinid.isna().any() or not selected.source_donor_id.astype(str).eq(selected.donor_id_census.astype(str)).all():
            raise ValueError('Original author cells/donors do not exactly match the pinned Census')
        selected['soma_joinid'] = selected.soma_joinid.astype(np.int64)
        selected['site'] = selected.documented_pool_id.astype(str).map(pool_site)
        all_units, roster = [], []
        for site in sorted(set(pool_site.values())):
            chosen = selected[selected.site.eq(site)].copy()
            ids = chosen.soma_joinid.to_numpy(dtype=np.int64)
            print('[raw64]',site,'subjects',chosen.source_donor_id.nunique(),'cells',len(ids),flush=True)
            data = api.get_anndata(census,organism='Homo sapiens',X_name='raw',obs_coords=ids,
                obs_column_names=columns, var_column_names=['feature_id','feature_name'])
            data.X = sparse.csr_matrix(data.X)
            order = np.argsort(data.var.feature_id.astype(str).to_numpy())
            data = data[:,order].copy()
            data.X = sparse.csr_matrix(data.X)
            data.X.sum_duplicates()
            data.X.eliminate_zeros()
            data.X.sort_indices()
            if data.n_obs != len(ids) or set(map(int,data.obs.soma_joinid)) != set(ids):
                raise ValueError('Downloaded cells differ from the prespecified author selection')
            source_obs = chosen.set_index('soma_joinid').loc[data.obs.soma_joinid.to_numpy()].copy()
            for name in ['age','sex','documented_pool_id','source_donor_id']:
                data.obs['clinical_'+name if name in {'age','sex'} else name] = source_obs[name].astype(str).to_numpy()
            data.obs['clinical_age_numeric'] = pd.to_numeric(source_obs.age).to_numpy()
            data.obs['canonical_donor_id'] = ('OneK1K_2022:'+source_obs.source_donor_id.astype(str)).to_numpy()
            data.obs['source_study'] = 'OneK1K_Yazar_2022'
            data.obs['source_fine_cell_type'] = CELL_TYPE
            data.obs['clinical_condition'] = 'normal_cell_annotation_health_not_certified'
            data.obs['physical_batch_id'] = ('OneK1K_2022:pool:'+source_obs.documented_pool_id.astype(str)).to_numpy()
            data.obs['source_sample_id'] = ('OneK1K_2022:subject_pool:'+source_obs.source_donor_id.astype(str)+':'+source_obs.documented_pool_id.astype(str)).to_numpy()
            data.obs['site'] = site
            # AnnData cannot encode pandas StringDtype consistently across the
            # server/data environments; retain plain strings and numeric age.
            for col in data.obs:
                if isinstance(data.obs[col].dtype,pd.CategoricalDtype) or data.obs[col].dtype.name.startswith('string'):
                    data.obs[col] = data.obs[col].astype(str).astype(object)
            raw_file = output/(site+'.h5ad')
            data.write_h5ad(raw_file,compression='gzip')
            axis = __import__('hashlib').sha256(('\n'.join(data.var.feature_id.astype(str))).encode()).hexdigest()
            for donor, indices in data.obs.groupby('canonical_donor_id',observed=True).indices.items():
                indices = sorted(map(int,indices),key=lambda i:stable([1729,int(data.obs.iloc[i].soma_joinid)]))
                if len(indices)!=64:
                    raise ValueError('Raw donor budget changed')
                hashes = []
                for index in indices:
                    vector = data.X[index].tocsr()
                    if not np.isfinite(vector.data).all() or (vector.data<0).any() or not np.equal(vector.data,np.floor(vector.data)).all() or vector.sum()<=0:
                        raise ValueError('Raw fixed cell failed integer-count QC; do not silently replace it')
                    hashes.append(raw_cell_profile_hash(axis,vector.indices,vector.data))
                first = data.obs.iloc[indices[0]]
                person = {'donor_id':str(donor),'donor_aliases':[DATASET+':'+str(first.source_donor_id)],
                    'identity_verified':True,'independence_review_passed':True,
                    'independence_scope':'distinct_author_subjects_within_one_study_not_genomewide_kinship',
                    'site':site,'source_study':'OneK1K_Yazar_2022','assay':"10x 3' v2",'fine_cell_type':CELL_TYPE,
                    'clinical_condition':'normal_cell_annotation_health_not_certified',
                    'physical_batch_id':str(first.physical_batch_id),'physical_batch_verified':True,
                    'physical_batch_factor':'multiplexing_pool','usable_cells_single_sample':64,
                    'dependence_component':str(donor)}
                for prefix in ('identity','batch','independence'):
                    person[prefix+'_evidence_path'] = str(output/'source_review.json')
                    person[prefix+'_evidence_sha256'] = sha256(output/'source_review.json')
                roster.append(person)
                for probe in range(4):
                    cells = indices[probe*16:(probe+1)*16]
                    h = hashes[probe*16:(probe+1)*16]
                    content = probe_profile_hash(h)
                    all_units.append({'family':'GEFM','donor_id':str(donor),'site':site,
                        'candidate_id':stable([str(donor),probe,'OneK1K_v4'])[:24],
                        'probe_index':probe,'n_cells':16,'h5ad_path':str(raw_file),
                        'cell_indices':cells,'cell_ids':[str(data.obs_names[i]) for i in cells],
                        'cell_profile_hashes':h,'profile_hash':content,'sequence_hash':content,
                        'gene_axis_sha256':axis,'source_study':'OneK1K_Yazar_2022',
                        'assay':"10x 3' v2",'fine_cell_type':CELL_TYPE,
                        'physical_batch_id':str(first.physical_batch_id),
                        'data_condition':'OneK1K_same_type_same_assay_shared_pool_control',
                        'actual_training_exposures':None})
    write_records(output/'source_only_roster.jsonl',roster)
    write_records(output/'raw_pre_role_units.jsonl.gz',all_units)
    write_json(output/'RAW_COMPLETE.json', {'candidate_subjects':len(roster),'cells':64*len(roster),
        'original_cells_selected_before_membership':True,'clinical_age_sex_and_pool_observed':True,
        'full_clinical_or_genetic_unrelatedness_control_claimed':False,
        'source64_cell_budgets_and_raw_profiles_pending_v4_gate':True,
        'output_sha256':{p.name:sha256(p) for p in output.iterdir() if p.is_file()}})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--download',action='store_true')
    prepare(p.parse_args())
