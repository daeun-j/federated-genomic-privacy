"""Defense-aware shadow attacker; all fitting and orientation use shadow donors."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold

from .statistics import donor_scores


def _features(rows, attacks, rounds):
    groups, columns = defaultdict(dict), set()
    for row in rows:
        if row.get('control', 'original') != 'original' or row['attack'] == 'random_update_alignment':
            continue
        if row['attack'] not in attacks or (rounds is not None and str(row['round']) not in rounds):
            continue
        key = str(row['seed']), row['site'], row['donor_id']
        col = f"{row['attack']}:r{row['round']}"
        columns.add(col)
        group = groups[key]
        group.setdefault('values', defaultdict(list))[col].append(float(row['score']))
        if 'meta' in group and int(group['meta']['member']) != int(row['member']):
            raise ValueError('Inconsistent membership labels within donor')
        group['meta'] = row
    return groups, sorted(columns)


def shadow_attack(shadow_rows, target_rows, *, observation='server', attacks=None,
                  rounds=None, require_fingerprint=True, fpr=0.01,
                  calibration='grouped_oof', calibration_fraction=.25):
    if any(r.get('cohort') != 'shadow' for r in shadow_rows):
        raise ValueError('Attacker fitting requires explicitly labelled shadow-model outputs')
    if any(r.get('cohort') != 'target' for r in target_rows):
        raise ValueError('Target evaluation requires explicitly labelled target-model outputs')
    target_donors = {r['donor_id'] for r in target_rows}
    if target_donors & {r['donor_id'] for r in shadow_rows}:
        raise ValueError('Shadow donors overlap target donors')
    for field in ('backbone', 'defense'):
        left, right = {r[field] for r in shadow_rows}, {r[field] for r in target_rows}
        if len(left) != 1 or left != right:
            raise ValueError(f'Shadow/target {field} must match exactly')
    allowed = {'GA', 'GD', 'RA'} if observation == 'server' else {'GD', 'RA'} if observation == 'external' else set()
    if not allowed:
        raise ValueError('observation must be server or external')
    attacks = set(attacks or sorted(allowed))
    if not attacks or not attacks <= allowed:
        raise ValueError('Attack features exceed the declared observation scope')
    if not 0 < fpr < 1:
        raise ValueError('fpr must be in (0,1)')
    if require_fingerprint:
        left = {r.get('protocol_fingerprint') for r in shadow_rows}
        right = {r.get('protocol_fingerprint') for r in target_rows}
        if len(left) != 1 or left != right or not next(iter(left)):
            raise ValueError('Shadow/target protocol fingerprints must match, including defense settings and data')
    rounds = None if rounds is None else {str(r) for r in rounds}
    shadow, left_columns = _features(donor_scores(shadow_rows), attacks, rounds)
    target, right_columns = _features(donor_scores(target_rows), attacks, rounds)
    if left_columns != right_columns:
        raise ValueError('Shadow/target round and attack features differ; align evaluated rounds first')
    columns = left_columns
    if not columns:
        raise ValueError('No attacker features found')
    def matrix(groups):
        keys = sorted(groups)
        if any(set(groups[k]['values']) != set(columns) for k in keys):
            raise ValueError('Incomplete score channels for a donor; do not impute with membership labels')
        return keys, np.asarray([[np.mean(groups[k]['values'][c]) for c in columns] for k in keys])
    shadow_keys, train = matrix(shadow)
    target_keys, test = matrix(target)
    labels = [int(shadow[k]['meta']['member']) for k in shadow_keys]
    if set(labels) != {0, 1}:
        raise ValueError('Shadow donors must contain both member and nonmember classes')
    def estimator():
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=0))
    labels = np.asarray(labels)
    donor_groups = np.asarray([k[2] for k in shadow_keys])
    if calibration == 'heldout_donors':
        return _heldout_attack(shadow, target, shadow_keys, train, target_keys, test, labels,
            estimator, columns, observation, attacks, target_rows, rounds, fpr,
            calibration_fraction, require_fingerprint)
    if calibration != 'grouped_oof':
        raise ValueError('Unknown shadow calibration protocol')
    per_class = [len(set(donor_groups[labels == value])) for value in (0, 1)]
    folds = min(5, min(per_class))
    if folds < 2:
        raise ValueError('Need at least two distinct shadow donors per class for grouped calibration')
    oof = np.empty(len(train))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=1729)
    for fit, calibration in splitter.split(train, labels, donor_groups):
        if set(labels[fit]) != {0, 1}:
            raise ValueError('Shadow group fold lacks both classes; provide more shadow donors')
        model = estimator().fit(train[fit], labels[fit])
        oof[calibration] = model.predict_proba(train[calibration])[:, 1]
    # One negative score per independent donor, not one per seed.
    negatives = oof[labels == 0].tolist()
    threshold = float(np.nextafter(max(negatives), np.inf))
    for candidate in sorted(set(negatives)):
        candidate = float(np.nextafter(candidate, np.inf))
        if np.mean(np.asarray(negatives) >= candidate) <= fpr:
            threshold = candidate
            break
    classifier = estimator().fit(train, labels)
    probabilities = classifier.predict_proba(test)[:, 1]
    endpoint_round = max(int(float(r['round'])) for r in target_rows if r['attack'] in attacks
                         and (rounds is None or str(r['round']) in rounds))
    result = []
    for key, value in zip(target_keys, probabilities):
        meta = target[key]['meta']
        result.append({**{k: meta.get(k, '') for k in ('family', 'backbone', 'defense', 'seed', 'site', 'donor_id', 'member', 'experiment_id', 'training_protocol', 'protocol_fingerprint', 'training_donor_fraction')},
                       'round': 'trajectory', 'endpoint_round': endpoint_round,
                       'cohort': 'target', 'attack': 'adaptive_' + observation + '_' + '_'.join(sorted(attacks)),
                       'observation': observation, 'candidate_id': 'donor:' + key[2],
                       'score': float(value), 'frozen_threshold': threshold,
                       'predicted_member': int(value >= threshold)})
    scale = classifier.named_steps['standardscaler']
    linear = classifier.named_steps['logisticregression']
    return result, {'attacker': 'defense_matched_shadow_logistic', 'features': columns,
                    'C': 1.0, 'target_labels_used_for_fit_or_selection': False,
                    'n_shadow_donors': len({k[2] for k in shadow_keys}),
                    'n_target_donors': len({k[2] for k in target_keys}),
                    'observation': observation, 'protocol_fingerprint_checked': require_fingerprint,
                    'calibration': 'shadow_donor_grouped_out_of_fold', 'folds': folds,
                    'threshold': threshold, 'calibration_negative_donors': per_class[0],
                    'calibration_score_records': len(negatives),
                    'threshold_uncertainty': 'not_a_guarantee_of_target_fpr',
                    'scaler_mean': scale.mean_.tolist(), 'scaler_scale': scale.scale_.tolist(),
                    'coefficient': linear.coef_.tolist(), 'intercept': linear.intercept_.tolist(),
                    'scope': 'one adaptive attacker, not exhaustive adaptive robustness'}


def _heldout_attack(shadow, target, shadow_keys, train, target_keys, test, labels,
                    estimator, columns, observation, attacks, target_rows, rounds,
                    fpr, fraction, fingerprint_checked):
    """Freeze the SAME fitted classifier and calibrate on disjoint donor IDs."""
    import hashlib
    if not 0 < fraction < 1:
        raise ValueError('Shadow calibration fraction must be between zero and one')
    strata, seen = defaultdict(set), {}
    for key, label in zip(shadow_keys, labels):
        donor = key[2]
        value = key[1], int(label)
        if donor in seen and seen[donor] != value:
            raise ValueError('One shadow donor crosses sites or membership roles')
        seen[donor] = value
        strata[value].add(donor)
    calibration_donors = set()
    for donors in strata.values():
        if len(donors) < 2:
            raise ValueError('Each shadow site/class needs disjoint fitting and calibration donors')
        ordered = sorted(donors, key=lambda d: hashlib.sha256(('calibration:1729:' + d).encode()).hexdigest())
        count = min(len(donors) - 1, max(1, int(np.ceil(len(donors) * fraction))))
        calibration_donors.update(ordered[:count])
    fit = np.asarray([k[2] not in calibration_donors for k in shadow_keys])
    model = estimator().fit(train[fit], labels[fit])
    calibration_indices = np.flatnonzero(~fit)
    probability = model.predict_proba(train[~fit])[:, 1]
    negatives = defaultdict(list)
    for index, value in zip(calibration_indices, probability):
        if labels[index] == 0:
            negatives[shadow_keys[index][0]].append((shadow_keys[index][2], float(value)))
    thresholds, counts = {}, {}
    for seed, values in negatives.items():
        if len({d for d, _ in values}) != len(values):
            raise ValueError('Calibration counts must be one observation per donor/seed')
        scores = np.asarray([v for _, v in values])
        threshold = float(np.nextafter(scores.max(), np.inf))
        for candidate in sorted(set(scores)):
            candidate = float(np.nextafter(candidate, np.inf))
            if np.mean(scores >= candidate) <= fpr:
                threshold = candidate
                break
        thresholds[seed], counts[seed] = threshold, len(scores)
    endpoint = max(int(float(r['round'])) for r in target_rows if r['attack'] in attacks
                   and (rounds is None or str(r['round']) in rounds))
    values = model.predict_proba(test)[:, 1]
    result = []
    for key, value in zip(target_keys, values):
        if key[0] not in thresholds:
            raise ValueError('Target seed lacks its disjoint shadow calibration negatives')
        meta, threshold = target[key]['meta'], thresholds[key[0]]
        result.append({**{k: meta.get(k, '') for k in ('family', 'backbone', 'defense', 'seed', 'site',
            'donor_id', 'member', 'experiment_id', 'training_protocol', 'protocol_fingerprint', 'training_donor_fraction')},
            'round': 'trajectory', 'endpoint_round': endpoint, 'cohort': 'target',
            'attack': 'adaptive_' + observation + '_' + '_'.join(sorted(attacks)),
            'observation': observation, 'candidate_id': 'donor:' + key[2], 'score': float(value),
            'frozen_threshold': threshold, 'predicted_member': int(value >= threshold)})
    return result, {'attacker': 'defense_matched_shadow_logistic', 'features': columns,
        'calibration': 'heldout_donors_same_classifier_no_refit', 'calibration_fraction': fraction,
        'fit_donor_ids': sorted({k[2] for k in shadow_keys if k[2] not in calibration_donors}),
        'calibration_donor_ids': sorted(calibration_donors), 'thresholds_by_seed': thresholds,
        'calibration_negative_donors_by_seed': counts,
        'calibration_expected_FP_at_1pct_by_seed': {s: .01 * n for s, n in counts.items()},
        'target_labels_used_for_fit_or_selection': False, 'protocol_fingerprint_checked': fingerprint_checked,
        'threshold_uncertainty': 'conditional_calibration_not_a_guarantee_of_target_fpr',
        'scope': 'one defense-aware attacker_not_LiRA_not_exhaustive_adaptive_robustness',
        'coefficient': model.named_steps['logisticregression'].coef_.tolist()}
