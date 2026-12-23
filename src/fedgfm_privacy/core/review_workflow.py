"""Control experiments on frozen donors; missing evidence is never a result."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .io import read_records, write_records, write_json


def stratified_roles(rows, profile):
    from .final_protocol import allocate
    from .donor_roles import assign_roles
    spec = profile['gefm']
    fields = spec['split_strata']
    minimum = int(spec.get('minimum_per_role_per_stratum', 2))
    by_donor, groups = defaultdict(list), defaultdict(list)
    for row in rows:
        by_donor[row['donor_id']].append(row)
    roster = []
    for donor, units in sorted(by_donor.items()):
        values = {k: {str(r.get(k, '')).strip() for r in units} for k in fields}
        if any(len(v) != 1 or next(iter(v)).lower() in {'', 'nan', 'unknown', 'none'} for v in values.values()):
            raise ValueError('GEFM donor needs one observed site/study/assay before stratified splitting')
        stratum = json.dumps([next(iter(values[k])) for k in fields])
        package = hashlib.sha256(json.dumps(sorted(r['sequence_hash'] for r in units)).encode()).hexdigest()
        record = {'donor_id': donor, 'site': units[0]['site'], 'stratum_id': stratum,
                  'package_fingerprint': package}
        groups[stratum].append(record)
    excluded = [{'stratum': s, 'donors': len(v), 'reason': 'fewer_than_five_role_minima'}
                for s, v in sorted(groups.items()) if len(v) < 5 * minimum]
    if excluded and spec.get('small_stratum_policy') != 'exclude_before_roles_and_report':
        raise ValueError('Small observed study/assay strata cannot support all five roles')
    eligible = {s: v for s, v in groups.items() if len(v) >= 5 * minimum}
    required = sum(profile['role_counts'].values())
    base = 5 * minimum * len(eligible)
    counts = allocate(required - base, {s: len(v) - 5 * minimum for s, v in eligible.items()})
    for s, records in sorted(eligible.items()):
        selected = sorted(records, key=lambda r: hashlib.sha256(
            f"{profile['seed']}:cohort:{r['donor_id']}".encode()).hexdigest())[:counts[s] + 5 * minimum]
        roster.extend(selected)
    assigned, report = assign_roles(roster, exact_quotas=profile['role_counts'], seed=profile['seed'],
                                    minimum_per_role_per_stratum=minimum)
    if spec.get('metadata_balance', False):
        from .donor_confounding import balance_roles, covariates_from_raw_units
        people = {r['donor_id'] for r in assigned}
        raw = [{k: v for k, v in r.items() if k not in {'split', 'member'}}
               for r in rows if r['donor_id'] in people]
        covariates = covariates_from_raw_units(raw, donor_column='donor_id', batch_column=spec.get('batch_column'))
        assigned, balance = balance_roles(assigned, covariates, seed=profile['seed'])
        report['metadata_balance'] = balance
    roles = {r['donor_id']: r['split'] for r in assigned}
    output = [{**r, 'split': roles[r['donor_id']],
               'member': int(roles[r['donor_id']] in {'train', 'shadow_train'})}
              for r in rows if r['donor_id'] in roles]
    if {r['site'] for r in output} != set(spec['sites']):
        raise ValueError('Study/assay restriction removed a required tissue; no fallback is allowed')
    report.update(stratum_fields=fields, excluded_before_roles=excluded,
                  no_membership_scores_used=True, roles_are_planned_not_actual_exposures=True)
    return output, report


def metadata_diagnostics(queries, output, *, batch_column=None):
    """Fit a metadata-only negative-control classifier on shadow donors only."""
    from .donor_confounding import covariates_from_raw_units
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from .statistics import membership_metrics
    output = Path(output)
    raw = [{k: v for k, v in r.items() if k not in {
        'split', 'member', 'target_member', 'shadow_member'}} for r in queries]
    covariates = covariates_from_raw_units(raw, donor_column='donor_id', batch_column=batch_column)
    roles = {r['donor_id']: r['split'] for r in queries}
    features, donors = [], []
    batch_people = defaultdict(set)
    for r in covariates:
        donor = r['donor_id']
        x = {k: str(r[k]) for k in ('site', 'source_study', 'assay')}
        x.update(log_library=float(np.log1p(r['median_library_size'])),
                 log_detected=float(np.log1p(r['median_detected_genes'])))
        for k, v in r['cell_type_proportions'].items():
            x['cell_type_fraction:' + k] = float(v)
        for k, v in r['batch_proportions'].items():
            # A batch ID alone is not globally meaningful across studies.
            qualified = str((r['source_study'], k))
            x['batch_fraction:' + qualified] = float(v)
            batch_people[qualified].add(donor)
        features.append(x); donors.append(donor)
    fit = [i for i, d in enumerate(donors) if roles[d] in {'shadow_train', 'shadow_holdout'}]
    test = [i for i, d in enumerate(donors) if roles[d] in {'train', 'holdout'}]
    if not fit or not test:
        raise ValueError('Metadata control needs separate shadow and target donors')
    classifier = make_pipeline(DictVectorizer(), LogisticRegression(max_iter=2000, random_state=0))
    classifier.fit([features[i] for i in fit], [int(roles[donors[i]] == 'shadow_train') for i in fit])
    p = classifier.predict_proba([features[i] for i in test])[:, 1]
    records = [{'donor_id': donors[i], 'site': covariates[i]['site'],
                'member': int(roles[donors[i]] == 'train'), 'score': float(value)}
               for i, value in zip(test, p)]
    metrics = []
    for site in sorted({r['site'] for r in records}):
        group = [r for r in records if r['site'] == site]
        metrics.append({'site': site, **membership_metrics([r['member'] for r in group], [r['score'] for r in group])})
    write_records(output / 'donor_covariates.jsonl', covariates)
    write_records(output / 'metadata_only_scores.csv', records)
    write_records(output / 'metadata_only_metrics.csv', metrics)
    write_json(output / 'metadata_control.json', {
        'fit_cohort': 'shadow_only', 'target_labels_used_for_fit_or_selection': False,
        'target_metrics_must_not_select_split_seed': True, 'batch_column': batch_column,
        'observed_batch_count': len(batch_people),
        'donor_batch_nonidentifiable': bool(batch_people) and all(len(v) == 1 for v in batch_people.values()),
        'batch_absent_is_not_proof_of_no_batch_effect': True,
        'chance_metadata_baseline_is_not_proof_of_no_confounding': True,
        'genetic_variants_are_not_measured_by_this_expression_control': True})
    return metrics


def pretrained_report(runs, output, *, repeats=1000):
    from .analysis import paired_metrics, roc_source
    from .statistics import evaluate_groups
    groups, raw, contrasts = defaultdict(list), [], []
    for path in sorted(Path(runs).rglob('run_config.json')):
        if not (path.parent / 'completion.json').exists():
            continue
        config = json.loads(path.read_text())
        values = read_records(path.parent / 'attack_scores.csv')
        if not values or values[0].get('cohort') != 'target':
            continue
        selected = [r for r in values if r['attack'] == 'RA' and r.get('control', 'original') == 'original'
                    and int(r['round']) in (0, config['rounds'])]
        raw.extend(selected)
        for site in sorted({r['site'] for r in selected}):
            key = config['backbone'], config['experiment_id'], config['training_protocol'], site, config['rounds']
            groups[key].extend(r for r in selected if r['site'] == site)
    for key, group in sorted(groups.items()):
        contrasts.extend({'backbone': key[0], 'experiment_id': key[1], 'training_protocol': key[2],
            'site': key[3], **r} for r in paired_metrics(group, {'round': 0}, {'round': key[4]}, repeats=repeats))
    if not raw:
        raise ValueError('No completed paired pretrained/finetuned RA observations')
    output = Path(output)
    write_records(output / 'pretrained_raw_scores.csv', raw)
    write_records(output / 'pretrained_donor_metrics.csv', evaluate_groups(raw, repeats=repeats))
    write_records(output / 'pretrained_roc.csv', roc_source(raw))
    write_records(output / 'pretrained_paired_contrasts.csv', contrasts)
    write_json(output / 'pretrained_control.json', {'round_zero_RA': 'original_pretrained_weights_same_queries',
        'GA_GD_at_round_zero': 'undefined_not_zero_filled', 'pretraining_overlap': 'not_certified_absent',
        'paired_differences_are_not_a_causal_leakage_measure': True})


def export_pretrained(plan_rows, output, *, repeats=1000,cohort='target'):
    """Score real original weights before training; no optimizer or fake GA/GD."""
    import torch
    from .adapters import build_adapter
    from .protocol import fingerprint, verify_inputs
    from .training import score_candidates
    from .statistics import evaluate_groups
    from .io import sha256
    raw = []
    if cohort not in {'target','shadow'}:raise ValueError('Unknown original control cohort')
    for row in plan_rows:
        config = json.loads(Path(row['config']).read_text())
        verify_inputs(config)
        output = Path(output)
        dest = output / config['backbone'] / ('seed_' + str(config['seed']))
        marker = dest / 'control.json'
        binding = {'config_sha256': sha256(row['config']), 'optimizer_steps': 0,
                   'control_cohort':cohort,
                   'checkpoint_scope': 'original_pretrained_parameters_plus_declared_adapter_initialization'}
        from .ordered_gates import original_binding
        binding['original_input_binding']=original_binding(config)
        if marker.exists():
            saved = json.loads(marker.read_text())
            if any(saved.get(k) != v for k, v in binding.items()) or saved['score_sha256'] != sha256(dest / 'scores.csv'):
                raise ValueError('Pretrained control changed; use a new root')
            values = read_records(dest / 'scores.csv')
        else:
            import random
            random.seed(config['seed'])
            np.random.seed(config['seed'])
            torch.manual_seed(config['seed'])
            config['protocol_fingerprint'] = fingerprint(config)
            source = read_records(config['manifest'])
            valid = {r['candidate_id'] for r in source}
            roles={'train','holdout'} if cohort=='target' else {'shadow_train','shadow_holdout'}
            candidates = [r for r in read_records(config['query_manifest'])
                          if r['candidate_id'] in valid and r['split'] in roles]
            adapter = build_adapter(config, source)
            values = score_candidates(adapter, candidates, config, round_num=0, cohort=cohort)
            if {r['attack'] for r in values} != {'RA'}:
                raise ValueError('Original pretrained control must not invent training-update signals')
            write_records(dest / 'scores.csv', values)
            write_json(marker, {**binding, 'score_sha256': sha256(dest / 'scores.csv'),
                                 'pretraining_overlap_certified_absent': False})
            del adapter
            if str(config['device']).startswith('cuda'):
                torch.cuda.empty_cache()
        raw.extend(values)
    if not raw:
        raise ValueError('No planned undefended targets for original checkpoint control')
    pooled=[]
    for marker in sorted(Path(output).glob('*/seed_*/control.json')):
        value=json.loads(marker.read_text());scores=marker.parent/'scores.csv'
        if value.get('optimizer_steps')!=0 or value['score_sha256']!=sha256(scores):
            raise ValueError('A preserved pretrained control changed')
        pooled.extend(read_records(scores))
    write_records(Path(output) / 'donor_metrics.csv', evaluate_groups(pooled, repeats=repeats))
    # Release controller CUDA cache before starting isolated training workers.
    if 'adapter' in locals():del adapter
    import gc
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return raw


def utility_privacy_report(postprocessing, output, *, repeats=1000):
    """Join validation-selected pairs to test outcomes, retaining failed matches."""
    from .analysis import paired_metrics, frozen_threshold_metrics
    root, output = Path(postprocessing), Path(output)
    utilities = read_records(root / 'utility_all.csv')
    test = {r['config_id']: r for r in utilities if r['split'] == 'test'}
    attack_rows = defaultdict(list)
    for path in sorted(root.glob('adaptive_*.csv')):
        for r in read_records(path):
            identity = f"{r['experiment_id']}:{r['backbone']}:s{r['seed']}"
            attack_rows[identity].append(r)
    pairs, contrasts, gaps = [], [], []
    grouped = defaultdict(list)
    for path in sorted(root.glob('utility_matches_*.csv')):
        for match in read_records(path):
            pairs.append(match)
            if match['status'] != 'matched':
                gaps.append({**match, 'reason': 'no_validation_utility_overlap'})
                continue
            left, right = match['target_config'], match['matched_config']
            if left not in test or right not in test:
                gaps.append({**match, 'reason': 'missing_test_utility'})
                continue
            a, b = attack_rows[left], attack_rows[right]
            attacks = {r['attack'] for r in a} & {r['attack'] for r in b}
            # CDP protects the global release, not the server's raw uploads.
            required = 'adaptive_external_GD_RA'
            if required not in attacks:
                gaps.append({**match, 'reason': 'missing_matched_external_adaptive_attack'})
            for attack in sorted(attacks):
                if match['dp_mode'] == 'donor_cdp' and not attack.startswith('adaptive_external_'):
                    continue
                key = (match['family'], match['backbone'], left.rsplit(':s', 1)[0], match['dp_mode'], attack)
                grouped[key].append((match, test[left], test[right],
                    [r for r in a if r['attack'] == attack], [r for r in b if r['attack'] == attack]))
    for key, selected in sorted(grouped.items()):
        rows = [dict(r, experiment_id=arm) for _, _, _, a, b in selected
                for arm, values in (('LF_or_AS', a), ('DP', b)) for r in values]
        for result in paired_metrics(rows, {'experiment_id': 'LF_or_AS'}, {'experiment_id': 'DP'}, repeats=repeats):
            contrasts.append({'family': key[0], 'backbone': key[1], 'target_setting': key[2],
                'dp_mode': key[3], 'attack': key[4], **result,
                'positive_difference_means': 'DP_has_higher_empirical_exposure_not_a_formal_guarantee_comparison',
                'selected_epsilons_by_seed': json.dumps({m['seed']: m['matched_epsilon'] for m, _, _, _, _ in selected}),
                'test_utility_DP_minus_target': float(np.mean([float(b['utility']) - float(a['utility'])
                                                              for _, a, b, _, _ in selected])),
                'uncertainty_conditioning': 'fixed_validation_selection_and_fixed_shadow_attackers',
                'utility_test_equivalence_not_established_by_validation_matching': True})
    write_records(output / 'validation_selected_pairs.csv', pairs)
    write_records(output / 'utility_matched_privacy_contrasts.csv', contrasts)
    write_records(output / 'utility_comparison_gaps.csv', gaps)
    selected_ids = {m[k] for m in pairs if m['status'] == 'matched' for k in ('target_config', 'matched_config')}
    operating = [r for identity in sorted(selected_ids) for r in attack_rows[identity]]
    write_records(output / 'utility_matched_operating_points.csv', frozen_threshold_metrics(operating) if operating else [])
    status = {'status': 'comparisons_available_with_gaps' if contrasts and gaps else
                       'comparisons_available' if contrasts else 'no_completed_comparisons',
              'pair_rows': len(pairs), 'contrast_rows': len(contrasts), 'gaps': len(gaps),
              'LF_AS_formal_DP_guarantee': False, 'test_metrics_selected_hyperparameters': False}
    write_json(output / 'utility_comparison_status.json', status)
    if not pairs:
        raise ValueError('No validation-selected utility pairs; supply real labelled downstream manifests')
    return status
