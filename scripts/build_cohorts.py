#!/usr/bin/env python3
"""Prepare v4 manifests only after evidence, count and confounding gates pass."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
from fedgfm_privacy.core.cohort_contract import assign_gefm, eligible_gefm, stable
from fedgfm_privacy.core.io import read_records, write_json, write_records, sha256


def actual_covariates(roster, raw_units, donor_column):
    """Derive QC/clinical balance features from the exact pre-role raw64 cells."""
    import anndata
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from fedgfm_privacy.core.donor_contract import _verify_gefm_sources, probe_profile_hash
    people = {r['donor_id']: r for r in roster}
    units = [u for u in read_records(raw_units) if u['donor_id'] in people]
    by_donor = defaultdict(list)
    for u in units:
        if u.get('n_cells')!=16 or len(u.get('cell_indices',[]))!=16:
            raise ValueError('Every actual raw probe must contain 16 cells')
        if probe_profile_hash(u['cell_profile_hashes'])!=u.get('profile_hash'):
            raise ValueError('Actual raw probe content hash does not match its cell hashes')
        by_donor[u['donor_id']].append(u)
    if len({u['candidate_id'] for u in units})!=len(units):
        raise ValueError('Repeated source candidate ID before role assignment')
    if set(by_donor)!=set(people) or any(len(g)!=4 or {u['probe_index'] for u in g}!={0,1,2,3}
                                         for g in by_donor.values()):
        raise ValueError('Source-only candidate QC requires four distinct raw probes for every eligible person')
    _verify_gefm_sources({u['candidate_id']:u for u in units},
                        {'gefm':{'canonical_donor_column':donor_column,'require_common_gene_axis':True}})
    handles, physical, content, result = {}, set(), set(), {}
    missing={'','nan','none','null','unknown','na','not_reported'}
    try:
        for donor, group in by_donor.items():
            if len({u['h5ad_path'] for u in group})!=1:
                raise ValueError('One donor cannot mix raw source matrices')
            path=group[0]['h5ad_path']
            if path not in handles:
                handles[path]=anndata.read_h5ad(path,backed='r')
            data=handles[path]
            indices=[i for u in group for i in u['cell_indices']]
            hashes=[h for u in group for h in u['cell_profile_hashes']]
            if len(indices)!=64 or len(set(indices))!=64:
                raise ValueError('Each candidate requires exactly 64 different actual raw cells')
            obs=data.obs.iloc[indices]
            for i,h in zip(indices,hashes):
                key=('soma',str(data.obs.iloc[i]['soma_joinid'])) if 'soma_joinid' in data.obs else (path,i)
                if key in physical or h in content:
                    raise ValueError('Physical cell or exact count profile repeated before role assignment')
                physical.add(key);content.add(h)
            p=people[donor]
            for field,expected in [('physical_batch_id',p['physical_batch_id']),
                    ('source_fine_cell_type',p['fine_cell_type']),('clinical_condition',p['clinical_condition']),
                    ('assay',p['assay']),('source_study',p['source_study'])]:
                if field not in obs or set(obs[field].astype(str))!={str(expected)}:
                    raise ValueError('Actual source condition does not support recruitment evidence: '+field)
            if 'source_sample_id' not in obs or obs.source_sample_id.astype(str).str.lower().isin(missing).any() or obs.source_sample_id.nunique()!=1:
                raise ValueError('Actual raw64 cells must come from one documented source sample')
            matrix=sparse.csr_matrix(data.X[indices,:]);matrix.eliminate_zeros()
            libraries=np.asarray(matrix.sum(axis=1)).ravel()
            genes=np.diff(matrix.indptr)
            names=data.var['feature_name'].astype(str) if 'feature_name' in data.var else pd.Series(dtype=str)
            mito=np.asarray(names.str.upper().str.startswith('MT-'))
            fraction=np.asarray(matrix[:,mito].sum(axis=1)).ravel()/libraries if mito.any() else None
            numeric={'log1p_median_library_size':float(np.log1p(np.median(libraries))),
                'log1p_median_detected_genes':float(np.log1p(np.median(genes))),
                'mitochondrial_fraction':float(np.median(fraction)) if fraction is not None else None,
                'observed_source_samples':1,'sample_identity_observed_fraction':1.0}
            categorical,proportions={},{}
            for field in ['age','bmi','parity']:
                key='clinical_'+field
                series=obs.get(key+'_numeric',obs.get(key,pd.Series(dtype=float)))
                valid=pd.to_numeric(series,errors='coerce').dropna()
                numeric[key]=float(valid.median()) if len(valid) else None
                reported=sorted(set(str(v) for v in obs.get(key,pd.Series(dtype=object))
                                    if not pd.isna(v) and str(v).lower() not in missing))
                categorical[key+'_reported_range']='__numeric_available__' if len(valid) else (
                    reported[0] if len(reported)==1 else '__multiple_or_missing__')
            for column in sorted(c for c in obs if c.startswith('clinical_') and not c.endswith('_source') and c!='clinical_status_evidence'):
                if column.endswith('_numeric') or column in {'clinical_condition','clinical_status','clinical_age','clinical_bmi','clinical_parity'}:
                    continue
                vals=obs[column].map(lambda v:'__missing__' if pd.isna(v) or str(v).lower() in missing else str(v))
                counts=Counter(vals)
                categorical[column]=next(iter(counts)) if len(counts)==1 else '__multiple__'
                if len(counts)>1:
                    proportions[column+'_proportions']={k:v/64 for k,v in counts.items()}
            technical=['sample_type_author','source__sample_type','source__sample_type_coarse',
                'source__tissue_sampling_method','source__tissue_dissociation_protocol',
                'source__fresh_or_frozen','source__sequencing_platform','source__sample_preservation_method',
                'source__suspension_derivation_process','source__suspension_dissociation_reagent',
                'sample_preservation_method','sample_collection_method','suspension_type']
            technical+=['institute','Country','site_of_sample_collection']
            for column in technical:
                if column not in obs:
                    continue
                counts=Counter('__missing__' if pd.isna(v) or str(v).lower() in missing else str(v) for v in obs[column])
                name='technical_'+column.removeprefix('source__')
                categorical[name]=next(iter(counts)) if len(counts)==1 else '__multiple__'
                if len(counts)>1:
                    proportions[name+'_proportions']={k:v/64 for k,v in counts.items()}
            if not any(k.startswith('clinical_') and v!='__missing__' for k,v in categorical.items()):
                raise ValueError('No observed clinical metadata; missingness cannot certify clinical balance')
            result[donor]={'donor_id':donor,'numeric_covariates':numeric,
                'categorical_covariates':categorical,'proportion_covariates':proportions,
                'source':'recomputed from exact pre-role64 actual count rows and source obs',
                'membership_roles_used':False}
    finally:
        for data in handles.values():
            data.file.close()
    return result


def freeze(args):
    policy = json.loads(Path(args.profile).read_text())
    destination = Path(args.output).resolve()
    if destination.exists():
        raise FileExistsError('Never overwrite a prior v4 recruitment decision')
    input_hashes={str(Path(p).resolve()):sha256(p)
                  for p in [args.profile,args.roster,args.covariates,args.raw_units] if p}
    roster = read_records(args.roster)
    covariates = {r['donor_id']: r for r in read_records(args.covariates)} if args.covariates else {}
    eligible,_ = eligible_gefm(roster,policy)
    raw_covariates_verified=False
    raw_sources_at_start={}
    if args.raw_units and len(eligible)>=sum(policy['role_counts'].values()):
        raw_sources_at_start={str(Path(u['h5ad_path']).resolve()):None for u in read_records(args.raw_units)}
        raw_sources_at_start={p:sha256(p) for p in raw_sources_at_start}
        covariates=actual_covariates(eligible,args.raw_units,args.donor_column)
        raw_covariates_verified=True
    if not args.raw_units and not args.covariates and len(eligible)>=sum(policy['role_counts'].values()):
        raise ValueError('Provide actual raw probes, or explicit covariates for an unverified role plan only')
    assigned, report = assign_gefm(roster, covariates, policy, time_limit=args.time_limit)
    destination.mkdir(parents=True)
    write_json(destination / 'protocol.json', policy)
    report['input_sha256'] = input_hashes
    report['raw_QC_and_clinical_covariates_recomputed_before_roles']=raw_covariates_verified
    if not assigned:
        write_json(destination / 'BLOCKED.json', report)
        print(json.dumps(report, indent=2))
        return report
    write_records(destination / 'donor_assignments.jsonl', assigned)
    write_records(destination / 'actual_source_covariates.jsonl',list(covariates.values()))
    write_records(destination / 'donor_assignments.csv', [
        {k: json.dumps(v) if isinstance(v, (tuple, list, dict)) else v for k, v in r.items()}
        for r in assigned])
    write_records(destination / 'balance.csv', [
        {**r, 'condition': json.dumps(r['condition'])} for r in report['balance']])
    if args.raw_units is None:
        report.update(status='role_plan_only_raw_cells_not_validated', data_freeze_complete=False)
        write_json(destination / 'ROLE_PLAN_ONLY.json', report)
        return report
    # Reuse the existing all-gene raw-count validator independently of legacy
    # five-role label normalization. V4 has an explicit sixth calibration role.
    from fedgfm_privacy.core.donor_contract import _verify_gefm_sources
    people = {r['donor_id']: r for r in assigned}
    units = [u for u in read_records(args.raw_units) if u['donor_id'] in people]
    by_donor = defaultdict(list)
    cells, profile_hashes, ids = set(), set(), set()
    old_labels = {'split', 'member', 'target_member', 'shadow_member', 'role_name',
                  'evaluation_scope', 'target_in_training', 'shadow_in_training'}
    frozen = []
    for original in units:
        u = {k: v for k, v in original.items() if k not in old_labels}
        p = people[u['donor_id']]
        if u.get('n_cells') != 16 or len(u.get('cell_indices', [])) != 16:
            raise ValueError('V4 requires exactly 16 cells per single-donor probe')
        if u['candidate_id'] in ids:
            raise ValueError('Duplicate query candidate ID')
        ids.add(u['candidate_id'])
        for index, content in zip(u['cell_indices'], u['cell_profile_hashes']):
            key = str(Path(u['h5ad_path']).resolve()), index
            if key in cells or content in profile_hashes:
                raise ValueError('Repeated physical cell or exact raw profile in fixed query budget')
            cells.add(key); profile_hashes.add(content)
        if u['site'] != p['site'] or u['source_study'] != p['source_study']:
            raise ValueError('Query/roster condition mismatch')
        u.update(split=p['split'], calibration_only=p['split'] == 'calibration_nonmember',
            target_in_training=p['split'] == 'train', shadow_in_training=p['split'] == 'shadow_train',
            actual_training_exposures=None, profile='donor_membership_v4',
            protocol_fingerprint=stable(policy))
        by_donor[u['donor_id']].append(u)
        frozen.append(u)
    if set(by_donor) != set(people) or any(len(g) != 4 or {u['probe_index'] for u in g} != {0,1,2,3}
                                         for g in by_donor.values()):
        raise ValueError('Every assigned donor requires four distinct fixed probes')
    for donor, group in by_donor.items():
        p = people[donor]
        for u in group:
            for field in ['physical_batch_id', 'assay', 'fine_cell_type']:
                if u.get(field) != p[field]:
                    raise ValueError('Actual query and recruitment evidence disagree: ' + field)
    axes = _verify_gefm_sources({u['candidate_id']: u for u in frozen},
        {'gefm': {'canonical_donor_column': args.donor_column, 'require_common_gene_axis': True}})
    import anndata
    sources = {}
    by_file = defaultdict(list)
    for u in frozen:
        by_file[u['h5ad_path']].append(u)
    for filename, group in by_file.items():
        data = anndata.read_h5ad(filename, backed='r')
        try:
            required = ['physical_batch_id', 'source_fine_cell_type', 'clinical_condition', 'source_sample_id']
            if any(k not in data.obs for k in required):
                raise ValueError('Actual source observations lack v4 sample/batch/clinical conditions')
            samples = defaultdict(set)
            for u in group:
                p = people[u['donor_id']]
                for i in u['cell_indices']:
                    obs = data.obs.iloc[i]
                    for column, expected in [('physical_batch_id', p['physical_batch_id']),
                            ('source_fine_cell_type', p['fine_cell_type']),
                            ('clinical_condition', p['clinical_condition'])]:
                        if str(obs[column]) != str(expected):
                            raise ValueError('Actual source condition differs from reviewed recruitment: ' + column)
                    sample = str(obs['source_sample_id']).strip()
                    if sample.lower() in {'', 'nan', 'none', 'unknown'}:
                        raise ValueError('Source sample identity is missing')
                    samples[u['donor_id']].add(sample)
            if any(len(v) != 1 for v in samples.values()):
                raise ValueError('A v4 donor query budget mixes multiple source samples')
            sources[str(Path(filename).resolve())] = sha256(filename)
        finally:
            data.file.close()
    write_records(destination / 'units.jsonl.gz', frozen)
    write_records(destination / 'target_training_index.jsonl', [u for u in frozen if u['split'] == 'train'])
    write_records(destination / 'shadow_training_index.jsonl', [u for u in frozen if u['split'] == 'shadow_train'])
    write_records(destination / 'attack_fit_index.jsonl', [u for u in frozen if u['split'] in {'shadow_train', 'shadow_holdout'}])
    write_records(destination / 'calibration_index.jsonl', [u for u in frozen if u['split'] == 'calibration_nonmember'])
    write_records(destination / 'final_test_index.jsonl', [u for u in frozen if u['split'] in {'train', 'holdout'}])
    report.update(status='raw_six_role_data_frozen_native_model_validation_pending',
        data_freeze_complete=True, raw_counts_verified=True, gene_axes=axes,
        native_preprocessing_verified=False, model_forward_verified=False,
        metadata_baseline_executed=False, pretrained_control_executed=False,
        actual_training_exposures=None, training_ready=False,
        source_h5ad_sha256=sources,
        legacy_five_role_consumers_allowed=False,
        output_sha256={p.name: sha256(p) for p in destination.iterdir() if p.is_file()})
    evidence = {r[prefix+'_evidence_path']:r[prefix+'_evidence_sha256']
                for r in assigned for prefix in ['identity','batch','independence']}
    if any(sha256(path)!=expected for path,expected in evidence.items()):
        raise ValueError('Recruitment evidence changed during source QC/role assignment')
    if any(sha256(path)!=expected for path,expected in {**input_hashes,**raw_sources_at_start}.items()):
        raise ValueError('Frozen recruitment/raw input changed during source QC/role assignment')
    report['source_evidence_sha256']=evidence
    write_json(destination / 'dataset_complete.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', default=str(REPO / 'configs/donor_cohort.json'))
    p.add_argument('--roster', required=True, help='Pre-role evidence-backed donor records, JSONL')
    p.add_argument('--covariates', help='Only for a role-plan preview; actual raw freezes recompute covariates')
    p.add_argument('--raw-units', help='Optional complete raw fixed-cell probes; omitted means role-plan only')
    p.add_argument('--donor-column', default='canonical_donor_id')
    p.add_argument('--time-limit', type=float, default=60)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    r = freeze(args)
    print(json.dumps({k: v for k, v in r.items() if k not in {'balance', 'exclusions'}}, indent=2))


if __name__ == '__main__':
    main()
