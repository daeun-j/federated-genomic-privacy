"""Strict v4 recruitment gates and six-role donor assignment.

This module never promotes source identifiers or profile hashes to person
identity evidence. It does not execute a model or declare training readiness.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROLES = ('train', 'holdout', 'validation', 'shadow_train', 'shadow_holdout',
         'calibration_nonmember')


def stable(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def true(value):
    return value is True or str(value).lower() in {'true', '1', 'yes'}


def low_fpr_gate(counts, policy):
    needed = {'train': policy['minimum_test_members'],
              'holdout': policy['minimum_test_nonmembers'],
              'calibration_nonmember': policy['minimum_calibration_nonmembers']}
    missing = {k: max(0, int(n) - int(counts.get(k, 0))) for k, n in needed.items()}
    return {'count_gate_passed': not any(missing.values()), 'shortfalls': missing,
            'primary_fpr': policy.get('primary_fpr', policy['nominal_fpr']),
            'evaluation_mode': policy.get('evaluation_mode', 'independent_calibration'),
            'actual_FPR_verified': False, 'threshold_and_exposure_verification_pending': True,
            'test_FPR_step_percent': 100 / counts['holdout'] if counts.get('holdout', 0) else None,
            'count_gate_is_not_a_coverage_or_privacy_guarantee': True}


def eligible_gefm(rows, policy):
    """Return auditable source-condition eligibility, before membership roles."""
    allowed = set(policy['gefm']['allowed_physical_batch_factors'])
    retained, excluded, seen, alias_owner, evidence_cache = [], [], set(), {}, {}
    conditions = policy['gefm']['condition_fields']
    evidence_fields = ('identity', 'batch', 'independence')
    for original in rows:
        row = dict(original)
        if any(k in row for k in ('split', 'member', 'target_member', 'attack_score', 'AUROC')):
            raise ValueError('Recruitment may not consume previous roles or model/attack outcomes')
        donor = str(row.get('donor_id', '')).strip()
        if not donor or donor in seen:
            raise ValueError('Exactly one canonical donor record is required; merge tissues/samples before v4')
        seen.add(donor)
        for alias in [donor] + row.get('donor_aliases', []):
            if alias in alias_owner and alias_owner[alias] != donor:
                raise ValueError('Resolve known same-person alias conflicts before role assignment')
            alias_owner[alias] = donor
        reasons = []
        if not true(row.get('identity_verified')) or true(row.get('identity_ambiguous', False)):
            reasons.append('documented_single_person_identity_not_verified')
        if not true(row.get('independence_review_passed')):
            reasons.append('source_relatedness_and_overlap_review_not_passed')
        for prefix in evidence_fields:
            field = prefix + '_evidence_sha256'
            value = str(row.get(field, ''))
            if len(value) != 64 or any(c not in '0123456789abcdef' for c in value.lower()):
                reasons.append(field + '_missing')
                continue
            path = Path(str(row.get(prefix + '_evidence_path', '')))
            if path.is_file() and str(path.resolve()) not in evidence_cache:
                evidence_cache[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
            if not path.is_file() or evidence_cache.get(str(path.resolve())) != value:
                reasons.append(prefix + '_evidence_file_missing_or_changed')
        if not true(row.get('physical_batch_verified')) or row.get('physical_batch_factor') not in allowed:
            reasons.append('shared_physical_factor_not_verified')
        for field in conditions + ['physical_batch_id', 'dependence_component']:
            if str(row.get(field, '')).strip().lower() in {'', 'none', 'null', 'nan', 'unknown', 'na'}:
                reasons.append(field + '_missing')
        if int(row.get('usable_cells_single_sample', 0)) < policy['gefm']['cells_per_donor']:
            reasons.append('insufficient_fixed_condition_single_sample_cells')
        if reasons:
            excluded.append({'donor_id': donor, 'reasons': reasons})
        else:
            row['condition_key'] = tuple(str(row[k]) for k in conditions)
            row['batch_key'] = row['condition_key'] + (str(row['physical_batch_id']),)
            retained.append(row)
    # Known related people are not separate independent low-FPR observations.
    # Choose a source-only representative, before labels or model scores.
    components = defaultdict(list)
    for row in retained:
        components[row['dependence_component']].append(row)
    retained = []
    for group in components.values():
        ordered = sorted(group, key=lambda p: (-int(p['usable_cells_single_sample']),
                                               stable([policy['query_seed'], p['donor_id']])))
        retained.append(ordered[0])
        excluded.extend({'donor_id': p['donor_id'],
                         'reasons': ['known_related_component_source_only_representative_retained']}
                        for p in ordered[1:])
    return retained, excluded


def source_features(people, covariates):
    """Source-only numeric/one-hot columns, not attack classifier preprocessing."""
    numeric = sorted({k for r in covariates.values() for k in r.get('numeric_covariates', {})})
    categorical = sorted({k for r in covariates.values() for k in r.get('categorical_covariates', {})})
    proportions = sorted({k for r in covariates.values() for k in r.get('proportion_covariates', {})})
    forbidden = {'donor_id', 'canonical_donor_id', 'sample_id', 'library_id', 'candidate_id',
                 'split', 'member', 'target_member', 'shadow_member', 'AUROC', 'attack_score',
                 'filename', 'source_observation_id', 'alias'}
    if {n.lower() for n in numeric + categorical + proportions} & {n.lower() for n in forbidden}:
        raise ValueError('Identity, role and attack outcomes are not balance covariates')
    columns, names = [], []
    for name in numeric:
        values = np.array([covariates[p['donor_id']].get('numeric_covariates', {}).get(name)
                           if covariates[p['donor_id']].get('numeric_covariates', {}).get(name) is not None else np.nan
                           for p in people], dtype=float)
        missing = ~np.isfinite(values)
        fill = float(np.median(values[~missing])) if (~missing).any() else 0.
        values[missing] = fill
        columns.append(values); names.append(name)
        if missing.any():
            columns.append(missing.astype(float)); names.append(name + ':missing')
    for name in categorical:
        values = [str(covariates[p['donor_id']].get('categorical_covariates', {}).get(name, '__missing__')) for p in people]
        for level in sorted(set(values)):
            columns.append(np.array([v == level for v in values], float)); names.append(name + ':' + level)
    for name in proportions:
        values = [covariates[p['donor_id']].get('proportion_covariates', {}).get(name, {}) for p in people]
        for value in values:
            if value and (any(not math.isfinite(float(v)) or float(v)<0 for v in value.values()) or
                          not math.isclose(sum(value.values()), 1., abs_tol=1e-6)):
                raise ValueError('Observed composition proportions must sum to one')
        for level in sorted({k for value in values for k in value}):
            columns.append(np.array([value.get(level,0.) for value in values],float))
            names.append(name+':'+level)
    if not columns:
        raise ValueError('Observed clinical/QC covariates are required; an empty balance claim is invalid')
    raw = np.column_stack(columns)
    scale = raw.std(axis=0)
    keep = scale > 1e-12
    return raw[:, keep], (raw[:, keep] - raw[:, keep].mean(axis=0)) / scale[keep], [n for n, k in zip(names, keep) if k]


def balance_table(people, raw, names, assignment):
    results = []
    for a_role, b_role in [('train', 'holdout'), ('shadow_train', 'shadow_holdout'),
                           ('calibration_nonmember', 'holdout')]:
        if a_role == 'calibration_nonmember' and a_role not in assignment.values():
            continue
        a = [i for i, p in enumerate(people) if assignment.get(p['donor_id']) == a_role]
        b = [i for i, p in enumerate(people) if assignment.get(p['donor_id']) == b_role]
        for j, name in enumerate(names):
            difference = float(raw[a, j].mean() - raw[b, j].mean()) if a and b else None
            pooled = (((len(a)-1)*raw[a, j].var(ddof=1) + (len(b)-1)*raw[b, j].var(ddof=1)) /
                      (len(a)+len(b)-2)) if min(len(a), len(b)) >= 2 else None
            if pooled is not None and pooled > 1e-24:
                smd = difference / math.sqrt(pooled)
            else:
                smd = 0.0 if difference == 0 else None
            results.append({'positive_role': a_role, 'negative_role': b_role, 'feature': name,
                'positive_donors': len(a), 'negative_donors': len(b), 'SMD': smd,
                'unequal_constant_or_unestimable': smd is None})
    return results


def assign_gefm(rows, covariates, policy, *, time_limit=60):
    """Exact six-role MILP with within-condition and physical-factor constraints.

    Infeasible cohorts remain unassigned. Failure of post-split pooled-SD balance
    rejects the primary freeze; no target-score-guided retries are performed.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    people, exclusions = eligible_gefm(rows, policy)
    needed = {r: int(policy['role_counts'][r]) for r in ROLES}
    if any(n <= 0 for r, n in needed.items() if r != 'calibration_nonmember') or needed['calibration_nonmember'] < 0:
        raise ValueError('Five core roles must be positive; optional calibration may be zero')
    report = {'profile': policy['profile'], 'input_donors': len(rows),
        'condition_eligible_donors': len(people), 'required_donors': sum(needed.values()),
        'exclusions': exclusions, 'training_ready': False, 'assignment_available': False}
    if len(people) < sum(needed.values()):
        report.update(status='blocked_insufficient_verified_condition_eligible_donors',
                      donor_shortfall=sum(needed.values())-len(people))
        return [], report
    if set(p['donor_id'] for p in people) - set(covariates):
        raise ValueError('Every eligible person requires explicit pre-role covariates')
    people = sorted(people, key=lambda p: p['donor_id'])
    groups, batches, components = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, person in enumerate(people):
        groups[person['condition_key']].append(i)
        batches[person['batch_key']].append(i)
        components[str(person['dependence_component'])].append(i)
    nroles = len(ROLES)
    index = lambda i, r: i*nroles + ROLES.index(r)
    dimensions = len(people)*nroles + len(batches)*2
    rr, cc, vv, lows, highs = [], [], [], [], []

    def constraint(values, low, high):
        row = len(lows)
        for col, value in values.items():
            rr.append(row); cc.append(col); vv.append(value)
        lows.append(low); highs.append(high)

    def contrast(indices, a, b, a_den=1, b_den=1):
        return {**{index(i, a): 1/a_den for i in indices},
                **{index(i, b): -1/b_den for i in indices}}

    for i in range(len(people)):
        constraint({index(i, r): 1 for r in ROLES}, 0, 1)
    for role in ROLES:
        constraint({index(i, role): 1 for i in range(len(people))}, needed[role], needed[role])
    # Keep related/repeated dependence components in one role, or exclude them
    # together. A component never supplies calibration and test simultaneously.
    for indices in components.values():
        for i in indices[1:]:
            for role in ROLES:
                constraint({index(i, role): 1, index(indices[0], role): -1}, 0, 0)
    balance_rows = []
    for key, indices in groups.items():
        constraint(contrast(indices, 'train', 'shadow_train'), 0, 0)
        constraint(contrast(indices, 'train', 'shadow_holdout', needed['train'], needed['shadow_holdout']), 0, 0)
        if needed['calibration_nonmember']:
            constraint(contrast(indices, 'holdout', 'calibration_nonmember', needed['holdout'], needed['calibration_nonmember']), 0, 0)
        constraint(contrast(indices, 'train', 'holdout', needed['train'], needed['holdout']), 0, 0)
        local_people = [people[i] for i in indices]
        raw, standardized, names = source_features(local_people, covariates)
        for a, b in [('train', 'holdout'), ('shadow_train', 'shadow_holdout'),
                     ('calibration_nonmember', 'holdout')]:
            if not needed[a] or not needed[b]:
                continue
            for j, name in enumerate(names):
                values = {**{index(i, a): float(standardized[k, j])/needed[a] for k, i in enumerate(indices)},
                          **{index(i, b): -float(standardized[k, j])/needed[b] for k, i in enumerate(indices)}}
                tolerance = policy['gefm']['max_absolute_source_standardized_mean_difference']
                upper_values = dict(values)
                lower_values = dict(values)
                for i in indices:
                    upper_values[index(i, a)] -= tolerance/needed[a]
                    lower_values[index(i, a)] += tolerance/needed[a]
                constraint(upper_values, -np.inf, 0)
                constraint(lower_values, 0, np.inf)
        balance_rows.append((key, indices, raw, names))
    for j, indices in enumerate(batches.values()):
        for scope, a, b in [(0, 'train', 'holdout'), (1, 'shadow_train', 'shadow_holdout')]:
            flag = len(people)*nroles + 2*j + scope
            for role in (a, b):
                constraint({**{index(i, role): 1 for i in indices}, flag: -len(indices)}, -np.inf, 0)
                constraint({**{index(i, role): 1 for i in indices}, flag: -1}, 0, np.inf)
        if policy['gefm'].get('exact_within_batch_role_ratio', False):
            for a, b in [('train', 'holdout'), ('shadow_train', 'shadow_holdout')]:
                constraint(contrast(indices, a, b, needed[a], needed[b]), 0, 0)
        if needed['calibration_nonmember']:
            constraint(contrast(indices, 'holdout', 'calibration_nonmember', needed['holdout'], needed['calibration_nonmember']), 0, 0)
    matrix = coo_matrix((vv, (rr, cc)), shape=(len(lows), dimensions)).tocsc()
    costs = np.zeros(dimensions)
    for i, person in enumerate(people):
        for role in ROLES:
            costs[index(i, role)] = int(stable([policy['split_seed'], person['donor_id'], role])[:12], 16)/16**12
    import os
    replay = os.environ.get('LEAN48_RECEIPT')
    lower = np.zeros(dimensions)
    upper = np.ones(dimensions)
    if replay:
        frozen = json.loads(Path(replay).read_text())['models']['geneformer-v1-10m']['roles']
        if set(frozen) != {p['donor_id'] for p in people}: raise ValueError('OneK1K donor roster changed')
        for i,p in enumerate(people):
            for role in ROLES:
                lower[index(i,role)] = upper[index(i,role)] = int(frozen[p['donor_id']]==role)
    result = milp(costs, integrality=np.ones(dimensions), bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix, np.array(lows), np.array(highs)),
        options={'time_limit': float(time_limit), 'mip_rel_gap': 0.})
    report.update(solver_status=int(result.status), solver_message=result.message,
                  solver_optimal=result.status == 0,
                  solver_gap=None if result.get('mip_gap') is None else float(result.mip_gap))
    if result.x is None:
        report['status'] = 'blocked_no_feasible_condition_balanced_assignment'
        return [], report
    actual_constraint_values = matrix @ result.x
    if ((actual_constraint_values < np.array(lows)-1e-6).any() or
            (actual_constraint_values > np.array(highs)+1e-6).any()):
        raise ValueError('Solver incumbent fails the declared hard constraints')
    selected = {p['donor_id']: r for i, p in enumerate(people) for r in ROLES if result.x[index(i, r)] > .5}
    if {r: Counter(selected.values())[r] for r in ROLES} != needed:
        raise ValueError('Rounded solver incumbent does not retain exact role totals')
    balances = []
    for key, indices, raw, names in balance_rows:
        local = balance_table([people[i] for i in indices], raw, names, selected)
        balances.extend({**row, 'condition': list(key)} for row in local
                        if row['positive_donors'] or row['negative_donors'])
    bad = [r for r in balances if r['unequal_constant_or_unestimable'] or
           abs(r['SMD']) > policy['gefm']['max_absolute_postsplit_SMD'] + 1e-9]
    report.update(balance=balances, rejected_balance_rows=len(bad), proposed_counts=dict(Counter(selected.values())))
    if bad:
        report['status'] = 'blocked_postsplit_clinical_or_QC_balance_gate'
        return [], report
    assigned = [{**p, 'split': selected[p['donor_id']], 'membership_labels': 'planned_until_actual_FL_exposure',
                 'legacy_five_role_consumer_allowed': False}
                for p in people if p['donor_id'] in selected]
    report.update(status='six_role_assignment_frozen_native_and_model_checks_pending',
                  assignment_available=True, low_FPR=low_fpr_gate(Counter(selected.values()), policy['low_FPR']))
    return assigned, report
