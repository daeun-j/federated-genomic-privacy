#!/usr/bin/env python3
"""Choose a prespecified source-size budget, then enforce actual v4 raw gates."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'src'))
from fedgfm_privacy.core.io import read_records,write_records,write_json,sha256


def freeze(source, output, time_limit=120):
    source,output=Path(source).resolve(),Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve the prior OneK1K allocation')
    report=json.loads((source/'RAW_COMPLETE.json').read_text())
    for name,digest in report['output_sha256'].items():
        if sha256(source/name)!=digest:
            raise ValueError('Actual pre-role OneK1K input changed: '+name)
    n=len(read_records(source/'source_only_roster.jsonl'))
    q=4*(n//24)
    if q<20:
        raise ValueError('Too few actual subjects for the declared four-client source-size budget')
    policy=json.loads((REPO/'configs/donor_cohort.json').read_text())
    policy.update(scope='Separate OneK1K within-study pool-matched blood arm; not a replacement for four-tissue results.',
        role_counts=dict(train=q,holdout=2*q,shadow_train=q,shadow_holdout=q,
                         validation=n-5*q,calibration_nonmember=0))
    policy['gefm'].update(exact_within_batch_role_ratio=True,
        independence_scope='distinct_documented_author_subjects_not_new_genetic_kinship',
        clinical_scope='observed_age_sex_QC_normal_cell_annotation; unobserved health/medication unresolved')
    policy['allocation_rule']='q=4*floor(actual_raw_subjects/24); train=q, final_negative=2q, shadow_train=q, fit_negative=q, validation=N-5q. No attack outcomes or old membership roles.'
    output.mkdir(parents=True)
    write_json(output/'effective_profile.json',policy)
    spec=importlib.util.spec_from_file_location('prepare_onek_v4_freeze',REPO/'scripts/build_cohorts.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    result=helper.freeze(argparse.Namespace(profile=str(output/'effective_profile.json'),
        roster=str(source/'source_only_roster.jsonl'),raw_units=str(source/'raw_pre_role_units.jsonl.gz'),
        covariates=None,donor_column='canonical_donor_id',output=str(output/'frozen'),time_limit=time_limit))
    if not result.get('data_freeze_complete'):
        return result
    root=output/'frozen'
    units=read_records(root/'units.jsonl.gz')
    for row in units:
        row['member']=int(row['split'] in {'train','shadow_train'})
    write_records(root/'candidates.jsonl.gz',units)
    write_records(root/'queries.jsonl.gz',units)
    people={r['donor_id']:{'donor_id':r['donor_id'],'site':r['site']} for r in units}
    write_records(root/'public_roster.jsonl',list(people.values()))
    write_json(root/'run_binding.json',{'family':'GEFM','manifest_sha256':sha256(root/'candidates.jsonl.gz'),
        'queries_sha256':sha256(root/'queries.jsonl.gz'),'role_counts':policy['role_counts'],
        'protocol_sha256':sha256(root/'protocol.json'),'native_model_preflight_pending':True,
        'public_source_people_not_genetic_independence_certificate':True})
    write_records(root/'site_role_counts.csv',[
        {'site':site,'split':role,'donors':len({r['donor_id'] for r in units if r['site']==site and r['split']==role}),
         'candidate_units':sum(r['site']==site and r['split']==role for r in units)}
        for site,role in sorted({(r['site'],r['split']) for r in units})])
    print(json.dumps({'status':result['status'],'role_counts':policy['role_counts'],
        'native_and_actual_training_pending':True,'output':str(root)},indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--time-limit',type=float,default=120)
    a=p.parse_args();freeze(a.source,a.output,a.time_limit)
