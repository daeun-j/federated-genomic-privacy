#!/usr/bin/env python3
"""Freeze real v4 GSFM data under an explicit archived or revised role policy."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
from fedgfm_privacy.core.cohort_contract import ROLES, stable
from fedgfm_privacy.core.io import read_records, write_records, write_json, sha256


def assign(people, policy):
    counts = policy['role_counts']
    if len(people) != sum(counts.values()):
        raise ValueError('Actual source-QC count differs from the explicitly declared sensitivity budget')
    n = len(people)
    index = lambda i, r: i*len(ROLES) + ROLES.index(r)
    rr, cc, vv, lo, hi = [], [], [], [], []

    def constraint(values, lower, upper):
        j = len(lo)
        for i, v in values.items():
            rr.append(j); cc.append(i); vv.append(v)
        lo.append(lower); hi.append(upper)

    populations, ancestries = defaultdict(list), defaultdict(list)
    for i, person in enumerate(people):
        constraint({index(i, r): 1 for r in ROLES}, 1, 1)
        populations[person['site'], person['population']].append(i)
        ancestries[person['site']].append(i)
    for role in ROLES:
        constraint({index(i, role): 1 for i in range(n)}, counts[role], counts[role])
    for indices in populations.values():
        for role in ROLES:
            quota = len(indices)*counts[role]/n
            constraint({index(i, role): 1 for i in indices}, np.floor(quota), np.ceil(quota))
    for indices in ancestries.values():
        pairs = [('train', 'shadow_train')]
        if counts['calibration_nonmember'] == counts['holdout']:
            pairs.append(('holdout', 'calibration_nonmember'))
        for a, b in pairs:
            constraint({**{index(i, a): 1 for i in indices}, **{index(i, b): -1 for i in indices}}, 0, 0)
    matrix = coo_matrix((vv, (rr, cc)), shape=(len(lo), n*len(ROLES))).tocsc()
    costs = np.array([int(stable([policy['split_seed'], p['donor_id'], r])[:12],16)/16**12
                      for p in people for r in ROLES])
    result = milp(costs, integrality=np.ones(len(costs)), bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, np.array(lo), np.array(hi)),
        options={'time_limit': 60., 'mip_rel_gap': 0.})
    if result.x is None:
        raise ValueError('No feasible sensitivity assignment; no labels written: ' + result.message)
    observed = matrix @ result.x
    if (observed < np.array(lo)-1e-6).any() or (observed > np.array(hi)+1e-6).any():
        raise ValueError('Solver incumbent does not satisfy frozen allocation constraints')
    assigned = [{**p, 'split': r, 'planned_membership_not_actual_exposure': True}
                for i, p in enumerate(people) for r in ROLES if result.x[index(i,r)] > .5]
    return assigned, {'status': result.message, 'optimal': result.status == 0,
        'mip_gap': None if result.get('mip_gap') is None else float(result.mip_gap)}


def freeze(args):
    root, output = Path(args.audit_root).resolve(), Path(args.output).resolve()
    if output.exists():
        raise FileExistsError('Never overwrite a sensitivity freeze')
    policy = json.loads(Path(args.profile).read_text())
    source = json.loads((root / 'feasibility.json').read_text())
    if not source.get('actual_source_indels_preserved') or source.get('truncation_or_synthetic_sequence_used'):
        raise ValueError('Actual complete-allele source required')
    for name, expected in source['artifact_sha256'].items():
        if sha256(root / name) != expected:
            raise ValueError('Closed longer-input source changed: ' + name)
    metadata = root / 'larger_panel_metadata/gnomad_meta_updated.tsv'
    metadata_marker=json.loads(metadata.with_suffix('.tsv.source.json').read_text())
    if sha256(metadata)!=metadata_marker['sha256']:
        raise ValueError('Published source QC/relatedness metadata changed')
    with metadata.open() as stream:
        meta = {r['s']: r for r in csv.DictReader(stream, delimiter='\t')}
    population = {r['donor_id']: r for r in read_records(root / 'strict_source_candidate_roster.csv')}
    people, excluded = [], []
    for donor, row in sorted(population.items()):
        m = meta.get(donor, {})
        if not (m.get('high_quality') == 'true' and m.get('sample_filters.release_related') == 'false'
                and m.get('sample_filters.release_duplicate') == 'false'):
            excluded.append({'donor_id': donor, 'reason': 'published_QC_or_relatedness_flag_not_passed_or_metadata_missing'})
        else:
            people.append({'family': 'GSFM', 'donor_id': donor, 'site': row['ancestry'],
                'population': row['population'], 'dependence_component': donor,
                'published_independence_filter_passed': True,
                'new_kinship_analysis_performed': False})
    import os
    replay = os.environ.get('LEAN48_RECEIPT')
    old = json.loads(Path(replay).read_text())['models']['hyenadna-small'] if replay else None
    if old:
        if set(old['roles']) != {p['donor_id'] for p in people}:
            raise ValueError('Downloaded GSFM donors differ from the original LR cohort')
        assigned = [{**p, 'split':old['roles'][p['donor_id']], 'planned_membership_not_actual_exposure':True} for p in people]
        solver = {'method':'verified_original_donor_roles','receipt_sha256':sha256(replay)}
    else:
        assigned, solver = assign(people, policy)
    by_id = {p['donor_id']: p for p in assigned}
    units = [r for r in read_records(root / 'strict_raw_sensitivity_candidates.jsonl.gz') if r['donor_id'] in by_id]
    owners, slots = defaultdict(set), defaultdict(list)
    for r in units:
        content = hashlib.sha256(r['sequence'].encode()).hexdigest()
        if content != r['sequence_hash']:
            raise ValueError('Actual source sequence/hash mismatch')
        owners[content].add(r['donor_id'])
        slots[r['donor_id']].append(r)
    if any(len(v) > 1 for v in owners.values()):
        raise ValueError('Exact model-input content is shared between retained people')
    if set(slots) != set(by_id) or any(len(v) != 4 for v in slots.values()):
        raise ValueError('Every retained person requires exactly two loci x two real haplotypes')
    output.mkdir(parents=True)
    write_json(output / 'protocol.json', policy)
    write_records(output / 'source_QC_exclusions.csv', excluded)
    frozen = []
    fingerprint = stable({'policy': policy, 'source': sha256(root / 'feasibility.json'),
                          'metadata': sha256(metadata)})
    for donor, rows in slots.items():
        locus_groups = defaultdict(list)
        for r in rows:
            locus_groups[str(r['chromosome']), r['start'], r['end']].append(r)
        if any({r['haplotype'] for r in group} != {0, 1} for group in locus_groups.values()):
            raise ValueError('Invalid real haplotype coverage')
        package = stable([[*l, sorted(r['sequence_hash'] for r in locus_groups[l])] for l in sorted(locus_groups)])
        by_id[donor]['package_fingerprint'] = package
        for r in rows:
            r.pop('membership_role', None)
            person = by_id[donor]
            role = person['split']
            r.update(candidate_id=stable([fingerprint, donor, r['chromosome'], r['start'], r['haplotype']])[:24],
                split=role, package_fingerprint=package, protocol_fingerprint=fingerprint,
                cohort_arm=policy['profile'], profile='donor_membership_v4',
                population=person['population'], target_in_training=role == 'train',
                shadow_in_training=role == 'shadow_train', calibration_only=role == 'calibration_nonmember',
                actual_training_exposures=None, sequence_length=len(r['sequence']))
            if old:
                slot = json.dumps([donor,r['chromosome'],r['start'],r['haplotype']],separators=(',',':'))
                r['candidate_id'] = old['slots'][slot]
            frozen.append(r)
    write_records(output / 'donor_assignments.jsonl', assigned)
    write_records(output / 'donor_assignments.csv', assigned)
    write_records(output / 'units.jsonl.gz', frozen)
    write_records(output / 'unit_catalog.csv', [{k:v for k,v in u.items() if k not in {'sequence', 'reference_sequence'}} for u in frozen])
    for name, roles in [('target_training_index', {'train'}), ('shadow_training_index', {'shadow_train'}),
                        ('attack_fit_index', {'shadow_train', 'shadow_holdout'}),
                        ('calibration_index', {'calibration_nonmember'}), ('final_test_index', {'train','holdout'}),
                        ('utility_validation_index', {'validation'})]:
        write_records(output / (name + '.jsonl'), [
            {k:u[k] for k in ['candidate_id','donor_id','site','split','sequence_hash','actual_training_exposures']}
            for u in frozen if u['split'] in roles])
    by_pop = defaultdict(list)
    for p in assigned:
        by_pop[p['site'], p['population']].append(p['donor_id'])
    swap = {}
    for donors in by_pop.values():
        donors = sorted(donors, key=lambda d: stable([1729,d]))
        if len(donors) > 1:
            swap.update({d:donors[(i+1)%len(donors)] for i,d in enumerate(donors)})
    hashes = {(u['donor_id'],u['chromosome'],u['start'],u['haplotype']):u['sequence_hash'] for u in frozen}
    write_records(output / 'counterfactual_control_pairs.csv', [{
        'candidate_id': u['candidate_id'], 'donor_id': u['donor_id'], 'site': u['site'],
        'original_hash': u['sequence_hash'],
        'reference_hash': hashlib.sha256(u['reference_sequence'].encode()).hexdigest(),
        'same_population_swap_donor': swap.get(u['donor_id']),
        'swap_hash': hashes.get((swap.get(u['donor_id']),u['chromosome'],u['start'],u['haplotype'])),
        'swap_unavailable_small_population': u['donor_id'] not in swap,
        'counterfactual_membership_ground_truth': None} for u in frozen])
    counts = Counter(p['split'] for p in assigned)
    complete = {'status': ('actual_v4_revised_5pct_primary_data_frozen' if policy.get('primary_fpr') == .05
                           else 'actual_v4_six_role_small_N_sensitivity_data_frozen'),
        'donors': len(assigned), 'units': len(frozen), 'role_counts': dict(counts),
        'site_role_counts': {s:dict(Counter(p['split'] for p in assigned if p['site']==s))
                             for s in sorted({p['site'] for p in assigned})},
        'source_candidate_donors': len(population), 'published_QC_or_relatedness_exclusions': len(excluded),
        'cross_donor_and_cross_role_exact_input_hashes': 0,
        'actual_haplotype_sequences_verified': True, 'solver': solver,
        'confirmed_1pct_FPR_count_gate_passed': False, 'training_ready': False,
        'primary_fpr': policy.get('primary_fpr'),
        'secondary_fprs': policy.get('secondary_fprs', []),
        'evaluation_mode': policy.get('evaluation_mode', 'archived_sensitivity'),
        'test_fpr_resolution': 1 / counts['holdout'],
        'native_model_forward_verified': False, 'actual_training_exposures': None,
        'legacy_five_role_consumers_allowed': False,
        'input_sha256': {'audit_feasibility': sha256(root/'feasibility.json'),
                         'published_metadata': sha256(metadata), 'sensitivity_profile': sha256(args.profile)},
        'output_sha256': {p.name:sha256(p) for p in output.iterdir() if p.is_file()}}
    write_json(output / 'dataset_complete.json', complete)
    return complete


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', default=str(REPO/'configs/sequence_disjoint.json'))
    p.add_argument('--audit-root', required=True)
    p.add_argument('--output', required=True)
    result = freeze(p.parse_args())
    print(json.dumps(result, indent=2))
