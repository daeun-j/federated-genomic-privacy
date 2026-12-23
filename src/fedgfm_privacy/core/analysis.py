"""Paired endpoints, ROC source data and honest joint privacy/utility uncertainty."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_curve

from .statistics import donor_scores, membership_metrics, resample_clusters, _point


def paired_metrics(rows, left, right, *, repeats=1000, seed=42):
    def matches(row, values):
        return all(str(row.get(k, '')) == str(v) for k, v in values.items())
    a = donor_scores([r for r in rows if matches(r, left)])
    b = donor_scores([r for r in rows if matches(r, right)])
    keys = ('family', 'backbone', 'site', 'attack', 'seed', 'donor_id', 'member', 'training_protocol')
    if left.get('attack') and right.get('attack') and left['attack'] != right['attack']:
        keys = tuple(k for k in keys if k != 'attack')
    identity = lambda r: tuple(str(r.get(k, '')) for k in keys)
    if not a or not b or len({identity(r) for r in a}) != len(a) or len({identity(r) for r in b}) != len(b):
        raise ValueError('Contrast requires one unambiguous setting and both paired arms')
    if {identity(r) for r in a} != {identity(r) for r in b}:
        raise ValueError('Paired contrast donor/seed/attack coverage differs')
    combined = [{**r, 'contrast_arm': arm} for arm, values in (('left', a), ('right', b)) for r in values]
    def contrast(sample):
        first = _point([r for r in sample if r['contrast_arm'] == 'left'])
        second = _point([r for r in sample if r['contrast_arm'] == 'right'])
        return {k: second[k] - first[k] for k in first}
    point, rng = contrast(combined), np.random.default_rng(seed)
    draws = [contrast(resample_clusters(combined, rng)) for _ in range(repeats)]
    return [{'metric': metric, 'right_minus_left': value,
             'ci_low': float(np.quantile([r[metric] for r in draws], .025)),
             'ci_high': float(np.quantile([r[metric] for r in draws], .975)),
             'n_donors': len({r['donor_id'] for r in a}), 'n_seeds': len({r['seed'] for r in a}),
             'uncertainty': 'paired_crossed_seed_donor', 'not_a_causal_effect': True}
            for metric, value in point.items()]


def roc_source(rows):
    groups, result = defaultdict(list), []
    keys = ('family', 'backbone', 'defense', 'experiment_id', 'training_protocol', 'seed', 'round', 'attack', 'site', 'training_donor_fraction', 'endpoint_round')
    for r in donor_scores(rows):
        groups[tuple(r.get(k, '') for k in keys)].append(r)
    for key, group in sorted(groups.items()):
        fpr, tpr, threshold = roc_curve([int(r['member']) for r in group], [float(r['score']) for r in group], drop_intermediate=False)
        for f, t, cutoff in zip(fpr, tpr, threshold):
            result.append({**dict(zip(keys, key)), 'fpr': float(f), 'tpr': float(t),
                           'threshold': float(cutoff) if np.isfinite(cutoff) else None})
    return result


def frozen_threshold_metrics(rows):
    """Evaluate a shadow-frozen threshold without selecting on target labels."""
    from scipy.stats import beta
    groups, result = defaultdict(list), []
    keys = ('family', 'backbone', 'defense', 'experiment_id', 'training_protocol', 'attack', 'site', 'seed', 'training_donor_fraction', 'endpoint_round')
    for row in rows:
        groups[tuple(str(row.get(k, '')) for k in keys)].append(row)
    for key, group in sorted(groups.items()):
        if len({r['donor_id'] for r in group}) != len(group):
            raise ValueError('Frozen threshold evaluation requires one score per donor per seed/site')
        values = {k: v for k, v in zip(keys, key)}
        for label, endpoint in ((0, 'fpr'), (1, 'tpr')):
            subset = [r for r in group if int(r['member']) == label]
            n = len(subset)
            if not n:
                raise ValueError('Frozen threshold endpoint lacks a membership class')
            hits = sum(float(r['score']) >= float(r['frozen_threshold']) for r in subset)
            values.update({endpoint: hits / n, endpoint + '_n_donors': n,
                endpoint + '_ci_low': float(beta.ppf(.025, hits, n-hits+1)) if hits else 0.,
                endpoint + '_ci_high': float(beta.ppf(.975, hits+1, n-hits)) if hits < n else 1.})
        values['interpretation'] = 'target_operating_point_not_a_guarantee_of_1pct_fpr'
        result.append(values)
    return result


def joint_frontier(rows, utilities, *, repeats=1000, seed=42):
    """Reselect privacy max and share training-seed draws with utility.

    Utility inputs are per-training-seed task aggregates. Its intervals are
    explicitly seed-only, conditional on the supplied fixed downstream cohort;
    individual downstream unit draws can instead be supplied in utility_draws.
    No fake donor pairing between separate downstream/attack datasets is made.
    """
    from .statistics import frontier_bootstrap
    import json
    from pathlib import Path
    result = frontier_bootstrap(rows, repeats=repeats, seed=seed)
    rng = np.random.default_rng(seed)
    # Generate exactly the same crossed draws as the privacy maximum routine.
    donors = donor_scores(rows)
    observed_rounds = {str(r.get('endpoint_round') or r['round']) for r in donors}
    if any(str(u.get('round', '')) not in observed_rounds for u in utilities):
        raise ValueError('Utility checkpoint round does not match privacy endpoint')
    draws = []
    for _ in range(repeats):
        sample = resample_clusters(donors, rng)
        mapping = {str(r['seed']): str(r['source_seed']) for r in sample}
        draws.append(list(mapping.values()))
    for r in result:
        matching = [u for u in utilities if all(str(u.get(k, '')) == str(r.get(k, ''))
                    for k in ('family', 'defense', 'experiment_id'))]
        if not matching or any(u.get('split') != 'test' for u in matching):
            raise ValueError('Joint frontier requires matching held-out test utilities for every setting')
        expected_backbones = {r['backbone'] for r in donors if all(str(r.get(k, '')) == str(matching[0].get(k, ''))
                              for k in ('family', 'defense', 'experiment_id'))}
        if {u['backbone'] for u in matching} != expected_backbones:
            raise ValueError('Utility backbone coverage differs from privacy frontier')
        if len({u['utility_metric'] for u in matching}) != 1:
            raise ValueError('Do not average different utility metrics')
        grouped = defaultdict(list)
        cohort_draws = {}
        for u in matching:
            grouped[str(u['seed'])].append(float(u['utility']))
            if u.get('utility_draws_path'):
                data = json.loads(Path(u['utility_draws_path']).read_text())
                if len(data) < repeats:
                    raise ValueError('Downstream bootstrap draws are fewer than frontier replicates')
                cohort_draws[str(u['seed']), u['backbone']] = data
        if any(set(draw) - set(grouped) for draw in draws):
            raise ValueError('Utility training-seed coverage differs from attack coverage')
        complete = all((str(u['seed']), u['backbone']) in cohort_draws for u in matching)
        values = [float(np.mean([np.mean([cohort_draws[s, u['backbone']][i]
                                        for u in matching if str(u['seed']) == s])
                                if complete else np.mean(grouped[s]) for s in draw]))
                  for i, draw in enumerate(draws)]
        r.update(utility=float(np.mean([np.mean(v) for v in grouped.values()])),
                 utility_ci_low=float(np.quantile(values, .025)), utility_ci_high=float(np.quantile(values, .975)),
                 utility_metric=matching[0]['utility_metric'],
                 utility_uncertainty='shared_seed_and_independent_downstream_group_resampling' if complete
                 else 'shared_training_seed_only_conditional_on_fixed_downstream_cohort')
    return result
