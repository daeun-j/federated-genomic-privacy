"""Signed ROC metrics and paired seed/donor cluster bootstrap."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def membership_metrics(labels, scores, *, fpr=0.01):
    labels, scores = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    if not 0 < fpr < 1 or len(labels) != len(scores) or not np.isfinite(scores).all():
        raise ValueError('Invalid labels, scores, or FPR')
    if set(labels.tolist()) != {0, 1}:
        raise ValueError('Membership evaluation requires both classes')
    auc = float(roc_auc_score(labels, scores))
    fp, tp, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    nonmembers = int(np.sum(labels == 0))
    def endpoint(alpha):
        indices = np.flatnonzero(fp <= alpha + 1e-15)
        chosen = max(indices, key=lambda i: (tp[i], -fp[i]))
        cutoff=float(thresholds[chosen])
        return float(tp[chosen]),float(fp[chosen]),cutoff if np.isfinite(cutoff) else None
    result = {'auroc': auc, 'signed_auroc_minus_chance': auc - 0.5,
            'absolute_auroc_distance': abs(auc - 0.5),
            'tpr_at_target_fpr': endpoint(fpr)[0], 'target_fpr': fpr,
            'n_member': int(np.sum(labels == 1)), 'n_nonmember': nonmembers,
            'fpr_resolution': 1 / nonmembers,
            'expected_false_positives_at_target': fpr * nonmembers,
            'low_fpr_status': 'sparse_tail' if nonmembers * fpr < 10 else 'resolved_tail',
            'roc_interpolation': False}
    for percent in (1, 5, 10):
        tpr, achieved, cutoff = endpoint(percent / 100)
        result.update({f'tpr_at_{percent}pct_fpr': tpr,
                       f'achieved_fpr_at_{percent}pct': achieved,
                       f'false_positives_at_{percent}pct': int(round(achieved * nonmembers)),
                       f'true_positives_at_{percent}pct':int(round(tpr*result['n_member'])),
                       f'cutoff_at_{percent}pct':cutoff,
                       f'cutoff_predicts_no_members_at_{percent}pct':cutoff is None,
                       f'expected_FP_at_{percent}pct': nonmembers * percent / 100})
    return result


def donor_scores(rows, *, method='mean'):
    """Aggregate one run/round/channel per donor; use mean as the primary analysis."""
    if method not in {'mean', 'max', 'top_k_mean'}:
        raise ValueError('Unknown donor aggregation')
    group_columns = ('family', 'backbone', 'defense', 'seed', 'round', 'attack', 'site',
                     'donor_id', 'member', 'cohort', 'experiment_id', 'training_protocol', 'protocol_fingerprint', 'endpoint_round', 'training_donor_fraction', 'physical_batch_id')
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(str(row.get(k, '')) for k in group_columns)].append(row)
    result = []
    for key, group in sorted(groups.items()):
        loci = defaultdict(list)
        for r in group:
            loci[r.get('chromosome', ''), r.get('start', ''), r.get('end', '')].append(float(r['score']))
        values = np.asarray([np.mean(v) for v in loci.values()] if all(k in group[0] for k in ('chromosome', 'start', 'end'))
                            else [float(r['score']) for r in group])
        score = float(values.mean() if method == 'mean' else values.max() if method == 'max'
                      else np.sort(values)[-min(5, len(values)):].mean())
        row = dict(zip(group_columns, key))
        for name in ('split','checkpoint_sha256','query_seed','query_manifest_sha256','defense_parameters_json',
                     'epsilon','planned_role','observed_member_at_round',
                     'actual_donor_candidate_exposures_at_round','query_budget','observation','control'):
            if all(name in r for r in group) and len({str(r[name]) for r in group})==1:
                row[name]=group[0][name]
        row.update(score=score, candidate_id='donor:' + row['donor_id'],
                   n_candidate_units=group[0].get('n_candidate_units',1) if len(group)==1 else len(group), aggregation=method)
        result.append(row)
    return result


def _point(rows):
    if not rows:
        raise ValueError('No scores available for this endpoint')
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[str(row['seed'])].append(row)
    values = [membership_metrics([int(r['member']) for r in group], [float(r['score']) for r in group])
              for group in by_seed.values()]
    names = ('auroc', 'signed_auroc_minus_chance', 'tpr_at_1pct_fpr', 'tpr_at_5pct_fpr')
    return {k: float(np.mean([v[k] for v in values])) for k in names}


def resample_clusters(rows, rng):
    """Crossed seed/donor bootstrap for a fixed donor split reused across seeds.

    Membership assignments must be identical across conditions in a seed/site.
    All windows, cells, rounds and attacks of a sampled donor move together.
    """
    seeds = sorted({str(r['seed']) for r in rows})
    donor_sites, donor_roles = defaultdict(set), defaultdict(set)
    by_seed_donor = defaultdict(list)
    for row in rows:
        donor_sites[row['donor_id']].add(str(row.get('family','')) + ':' + str(row['site']))
        donor_roles[row['donor_id']].add(int(row['member']))
        by_seed_donor[str(row['seed']), row['donor_id']].append(row)
    coverage = [{donor for observed_seed, donor in by_seed_donor if observed_seed == seed} for seed in seeds]
    if any(value != coverage[0] for value in coverage[1:]):
        raise ValueError('Fixed-split crossed bootstrap needs identical donor coverage across seeds')
    if any(len(v) != 1 for v in donor_roles.values()):
        raise ValueError('A donor has inconsistent membership across compared conditions')
    strata = defaultdict(list)
    for donor in sorted(donor_roles):
        strata[tuple(sorted(donor_sites[donor])), next(iter(donor_roles[donor]))].append(donor)
    batch_by_donor = defaultdict(set)
    for row in rows:
        if row.get('physical_batch_id'):
            batch_by_donor[row['donor_id']].add(str(row['physical_batch_id']))
    if batch_by_donor:
        if any(len(v) != 1 for v in batch_by_donor.values()):
            raise ValueError('Shared-batch bootstrap needs one observed batch per donor')
        batch_scopes={tuple(sorted(donor_sites[d])) for d in batch_by_donor}
        if any(tuple(sorted(donor_sites[d])) in batch_scopes for d in set(donor_roles)-set(batch_by_donor)):
            raise ValueError('Do not mix observed and unobserved batches in one bootstrap cohort')
        blocks = defaultdict(lambda: defaultdict(list))
        for donor in sorted(batch_by_donor):
            blocks[tuple(sorted(donor_sites[donor]))][next(iter(batch_by_donor[donor]))].append(donor)
        donor_draw = []
        for batches in blocks.values():
            names = sorted(batches)
            for batch in rng.choice(names, len(names), replace=True):
                group = batches[batch]
                for label in (0, 1):
                    members = [d for d in group if next(iter(donor_roles[d])) == label]
                    donor_draw.extend(rng.choice(members, len(members), replace=True))
        for _, donors in sorted(strata.items()):
            unbatched=[d for d in donors if d not in batch_by_donor]
            donor_draw.extend(rng.choice(unbatched,len(unbatched),replace=True))
    else:
        donor_draw = [donor for _, donors in sorted(strata.items())
                      for donor in rng.choice(donors, len(donors), replace=True)]
    result = []
    for bootstrap_seed, seed in enumerate(rng.choice(seeds, size=len(seeds), replace=True)):
        for index, donor in enumerate(donor_draw):
            result.extend({**r, 'seed': str(bootstrap_seed), 'source_seed': str(seed),
                           'bootstrap_cluster': f'{index}:{donor}'}
                          for r in by_seed_donor[str(seed), donor])
    return result


def bootstrap_summary(rows, *, repeats=1000, seed=42, confidence=0.95):
    if repeats < 20:
        raise ValueError('Use at least 20 bootstrap replicates; production default is 1000')
    point, rng = _point(rows), np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(repeats):
        metrics = _point(resample_clusters(rows, rng))
        for name, value in metrics.items():
            draws[name].append(value)
    tail = (1 - confidence) / 2
    for name, values in draws.items():
        point[name + '_ci_low'], point[name + '_ci_high'] = map(float, np.quantile(values, [tail, 1 - tail]))
    seed_counts = defaultdict(lambda: CounterClasses())
    for row in rows:
        seed_counts[str(row['seed'])].add(row)
    counts = [v.counts() for v in seed_counts.values()]
    point.update(n_seeds=len(seed_counts), min_member_donors=min(v[1] for v in counts),
                 min_nonmember_donors=min(v[0] for v in counts), bootstrap_repeats=repeats,
                 donor_fpr_resolution=1 / min(v[0] for v in counts),
                 expected_donor_false_positives_at_1pct=.01 * min(v[0] for v in counts),
                 expected_donor_false_positives_at_5pct=.05 * min(v[0] for v in counts),
                 roc_interpolation=False,
                 low_fpr_status='sparse_tail' if min(v[0] for v in counts) < 1000 else 'resolved_tail',
                 uncertainty='crossed_seed_shared_batch_donor_percentile' if any(r.get('physical_batch_id') for r in rows)
                 else 'crossed_seed_donor_cluster_percentile')
    return point


class CounterClasses:
    def __init__(self):
        self.values = {0: set(), 1: set()}

    def add(self, row):
        self.values[int(row['member'])].add(row['donor_id'])

    def counts(self):
        return {label: len(ids) for label, ids in self.values.items()}


def evaluate_groups(rows, *, unit='donor', repeats=1000, seed=42):
    if unit == 'donor':
        rows = donor_scores(rows)
    elif unit != 'candidate':
        raise ValueError('unit must be donor or candidate')
    keys = ('family', 'backbone', 'defense', 'round', 'attack', 'site', 'cohort', 'experiment_id', 'training_protocol', 'training_donor_fraction', 'endpoint_round')
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(str(row.get(k, '')) for k in keys)].append(row)
    return [{**dict(zip(keys, key)), 'unit': unit,
             **bootstrap_summary(group, repeats=repeats, seed=seed)} for key, group in sorted(groups.items())]


def frontier_bootstrap(rows, *, repeats=1000, seed=42, fpr=.01):
    """Recompute the maximum across observed backbone/attack/site combinations in every draw."""
    if fpr not in (.01, .05):
        raise ValueError('Frontier supports prespecified 1% and 5% FPR endpoints')
    metric = f'tpr_at_{int(fpr*100)}pct_fpr'
    rows = donor_scores(rows)
    protocols = {r.get('training_protocol', '') for r in rows}
    if len(protocols) > 1:
        raise ValueError('Do not pool different training protocols into one frontier')
    coverage = defaultdict(set)
    for row in rows:
        coverage[row['defense'], row.get('experiment_id', '')].add(
            tuple(row.get(k, '') for k in ('family', 'backbone', 'attack', 'site', 'seed', 'donor_id', 'member')))
    if coverage and any(value != next(iter(coverage.values())) for value in coverage.values()):
        raise ValueError('Frontier settings require identical backbone/attack/site/seed/donor coverage')
    # Frontier comparisons use only a single declared endpoint round per model.
    rounds = defaultdict(set)
    for row in rows:
        rounds[row['family'], row['backbone'], row['defense']].add(str(row['round']))
    if any(len(v) > 1 for v in rounds.values()):
        raise ValueError('Filter one endpoint round per backbone before computing the frontier')

    def worst(sample):
        groups, result = defaultdict(list), defaultdict(list)
        for row in sample:
            groups[row['family'], row['defense'], row.get('experiment_id', ''), row['backbone'], row['attack'], row['site']].append(row)
        for (family, defense, experiment_id, backbone, attack, site), group in groups.items():
            result[family, defense, experiment_id].append((_point(group)[metric], backbone, attack, site))
        return {key: max(values) for key, values in result.items()}

    point, draws, rng = worst(rows), defaultdict(list), np.random.default_rng(seed)
    for _ in range(repeats):
        for key, value in worst(resample_clusters(rows, rng)).items():
            draws[key].append(value[0])
    result = []
    for (family, defense, experiment_id), value in sorted(point.items()):
        ci = np.quantile(draws[family, defense, experiment_id], [0.025, 0.975])
        result.append({'family': family, 'defense': defense, 'experiment_id': experiment_id,
                       'worst_' + metric: value[0], 'nominal_fpr': fpr,
                       'worst_backbone': value[1], 'worst_attack': value[2], 'worst_site': value[3],
                       'ci_low': float(ci[0]), 'ci_high': float(ci[1]),
                       'scope': 'maximum_over_observed_combinations', 'bootstrap_repeats': repeats})
    return result
