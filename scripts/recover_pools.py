#!/usr/bin/env python3
"""Recover author pool-number metadata only; never read the expression matrix."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'src'))
from fedgfm_privacy.core.io import write_json, write_records, sha256


def main(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Never overwrite source metadata recovery')
    spec = importlib.util.spec_from_file_location('obs_reader',REPO/'scripts/recover_expression_metadata.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    url = reader.BASE+'3faad104-2ab8-4434-816d-474d8d2641db.h5ad'
    fields = ['donor_id','pool_number','cell_type','assay','disease','is_primary_data',
              'age','sex','observation_joinid']
    values, identity = {}, None
    for name in fields:
        column, source_info = reader._read_remote_obs(url,65536,name,expected_info=identity)
        identity = source_info
        values[name] = column
        print('[original obs column]',name,len(column),flush=True)
    data = pd.DataFrame(values)
    data = data.loc[data.disease.astype(str).eq('normal') & data.is_primary_data.eq(True)].copy()
    data['source_donor_id'] = data.donor_id.astype(str)
    data['documented_pool_id'] = data.pool_number.astype(str)
    output.mkdir(parents=True)
    data.to_parquet(output/'source_obs_pool_metadata.parquet',index=False)
    counts = data.groupby(['source_donor_id','documented_pool_id','assay','cell_type'],observed=True).size().rename('cells').reset_index()
    write_records(output/'donor_pool_condition_counts.csv',counts.to_dict(orient='records'))
    eligible = counts.loc[counts.cells>=64]
    best = eligible.groupby(['assay','cell_type'],observed=True).source_donor_id.nunique().sort_values(ascending=False)
    summary = {'status':'actual_original_donor_pool_metadata_recovered_raw_counts_not_downloaded',
        'source_uri':url,'source_identity':identity,'source_obs_rows':len(data),
        'observed_source_donor_ids':int(data.source_donor_id.nunique()),
        'observed_pool_numbers':int(data.documented_pool_id.nunique()),
        'best_same_pool_assay_cell_type_64cell_counts':[
            {'assay':key[0],'cell_type':key[1],'source_subject_codes':int(n)} for key,n in best.head(10).items()],
        'pool_number_requires_original_study_semantics_not_generic_sample_ID_inference':True,
        'paper_cohort':'https://www.onek1k.org/',
        'author_subject_and_pool_source_link_available':True,
        'global_independence_or_kinship_verified':False,
        'AIDA_cross_study_alias_review_complete':False,
        'counts_are_recruitment_candidates_not_completed_v4_cohort':True,
        'training_ready':False,'expression_matrix_decoded':False,
        'output_sha256':{p.name:sha256(p) for p in output.iterdir() if p.is_file()}}
    write_json(output/'source_metadata_complete.json',summary)
    print(json.dumps(summary,indent=2,default=str),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    main(p.parse_args().output)
