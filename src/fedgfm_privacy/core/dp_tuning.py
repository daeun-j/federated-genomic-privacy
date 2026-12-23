"""Shadow-only DP utility tuning and bounded, validation-only epsilon refinement."""
from collections import defaultdict
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .defense_tuning import immutable_json, stable, original_entries
from .io import read_records, write_records, write_json, sha256

MODES = ('donor_cdp', 'donor_ldp')
TARGETS = ('leakage_filter', 'advsmooth')


def epsilon_key(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('DP epsilon must be finite and positive')
    return format(value, '.10g')


def candidates(policy, base_lr):
    if (policy.get('schema') != 'auxiliary-dp-search-v1'
            or policy.get('training_data') != 'shadow_train_only'
            or policy.get('utility_data') != 'independent_utility_fit_and_validation_only'
            or any(policy.get(k) is not False for k in
                   ('target_membership_results_used', 'test_utility_used', 'attack_scores_used_for_ranking'))
            or policy.get('selection_order') != ['negative_mean_validation_utility', 'arm_id']
            or policy.get('matching_targets') != list(TARGETS)
            or policy.get('numerical_failure')!='exclude_arm_if_any_seed_has_explicit_training_FloatingPointError'
            or policy.get('refinement') != 'actual_training_at_geometric_midpoint_of_observed_validation_bracket'):
        raise ValueError('Unsupported or leakage-prone DP search policy')
    if (not math.isfinite(base_lr) or base_lr <= 0 or policy['finalist_count'] < 1
            or policy['max_refinements_per_target'] < 0):
        raise ValueError('Invalid DP search budget or base learning rate')
    result = []
    pairs=policy.get('joint_candidates')
    if pairs is None:pairs=[{'clip_norm':c,'learning_rate_multiplier':m}
        for c in policy['clip_bounds'] for m in policy['learning_rate_multipliers']]
    for pair in pairs:
        c,multiplier=pair['clip_norm'],pair['learning_rate_multiplier']
        if (c not in policy['clip_bounds'] or multiplier not in policy['learning_rate_multipliers']
                or not all(math.isfinite(x) and x>0 for x in (c,multiplier))):
            raise ValueError('DP joint candidate is outside the declared clipping/LR ranges')
        result.append({'arm_id':f'dp_c{len(result):02d}','clip_norm':float(c),
            'learning_rate':float(base_lr*multiplier),'learning_rate_multiplier':float(multiplier)})
    if not result or len({stable({k: r[k] for k in ('clip_norm', 'learning_rate')}) for r in result}) != len(result):
        raise ValueError('Duplicate or empty DP search candidates')
    return result


def design_report(paths, policy):
    n = len(paths['models']) if paths['review_models'] == ['all'] else len(paths['review_models'])
    arms = len(candidates(policy, 1e-4))
    extra = len(TARGETS) * policy['max_refinements_per_target']
    points = n * len(MODES) * (len(paths['epsilons']) + extra)
    per_point = arms * len(policy['screen_seeds']) + min(arms, policy['finalist_count']) * len(policy['refit_seeds'])
    return {'status': 'design_only_not_executed', 'representative_backbones': n,
            'candidates_per_mode_epsilon': arms, 'maximum_epsilon_points': points,
            'maximum_auxiliary_DP_training_runs': points * per_point,
            'maximum_added_final_target_shadow_runs': n * len(MODES) * extra * 2 * len(paths['seeds']),
            'refinement_is_actual_training_not_interpolation': True,
            'global_optimality_claimed': False}


def selection_base(config):
    if config.get('model_search_required'):
        from .model_tuning import selected_base
        return selected_base(config,'donor_matched')
    value = copy.deepcopy(config)
    if value.get('dp_search_base_learning_rate') is not None:
        value['learning_rate'] = value['dp_search_base_learning_rate']
    return value


def implementation_hashes():
    root=Path(__file__).parent
    return {name:sha256(root/name) for name in
            ('dp_tuning.py','privacy.py','training.py','cli.py','utility.py','utility_contract.py','protocol.py')}


def binding(config):
    from .defense_tuning import tuning_binding, selection_path as lf_selection_path
    base = selection_base(config)
    roster=base['dp'].get('public_roster')
    return stable({'LF_AS_input_binding': tuning_binding(base, 'donor_matched'),
                   'LF_AS_selection_sha256': sha256(lf_selection_path(base, 'donor_matched')),
                   'DP_policy_sha256': base['expected_dp_search_policy_sha256'],
                   'DP_implementation_sha256': implementation_hashes(),
                   'coarse_epsilons': base['dp_search_coarse_epsilons'],
                   'utility_tolerance': base['dp_search_utility_tolerance'],
                   'delta': base['dp']['delta'], 'adjacency': base['dp']['adjacency'],
                   'DP_public_normalizer':base['dp']['public_normalizer'],
                   'public_roster_sha256':sha256(roster) if roster else None})


def policy_for(config):
    path = Path(config['dp_search_policy_file'])
    if sha256(path) != config['expected_dp_search_policy_sha256']:
        raise ValueError('Frozen DP tuning policy changed')
    value = json.loads(path.read_text())
    candidates(value, config['dp_search_base_learning_rate'])
    return value


def selection_path(config):
    return Path(config['dp_tuning_root']) / config['backbone'] / 'donor_matched' / 'SELECTION.json'


def verify_hashes(entries):
    for filename, digest in entries.items():
        if sha256(filename) != digest:
            raise ValueError('Frozen DP tuning evidence changed: ' + str(filename))


def rank(values):
    if not values or any(not math.isfinite(float(r['mean_validation_utility'])) for r in values):
        raise ValueError('No valid validation utility for DP selection; no default fallback')
    return sorted(values, key=lambda r: (-r['mean_validation_utility'], r['arm_id']))


def require_selection(config):
    config = selection_base(config)
    path = selection_path(config)
    if not path.is_file():
        raise ValueError('Complete auxiliary DP tuning and epsilon refinement before planning: ' + str(path))
    result = json.loads(path.read_text()); policy = policy_for(config)
    if result.get('status') != 'selected_on_shadow_validation_only' or result.get('input_binding') != binding(config):
        raise ValueError('DP tuning selection is stale or bound to different data/model/settings')
    verify_hashes(result['evidence_sha256'])
    if set(result['modes']) != set(MODES):
        raise ValueError('Both donor CDP and LDP require auxiliary selections')
    allowed = {r['arm_id']: r for r in candidates(policy, config['dp_search_base_learning_rate'])}
    for mode, entries in result['modes'].items():
        keys = [epsilon_key(r['epsilon']) for r in entries]
        coarse = {epsilon_key(e) for e in config['dp_search_coarse_epsilons']}
        if (len(keys) != len(set(keys)) or not coarse <= set(keys)
                or len(keys) > len(coarse) + len(TARGETS) * policy['max_refinements_per_target']):
            raise ValueError('DP epsilon catalog lacks coarse points or exceeds refinement budget')
        for entry in entries:
            saved = json.loads(Path(entry['selection_file']).read_text())
            if saved['input_binding'] != binding(config) or saved['mode'] != mode or saved['epsilon'] != entry['epsilon']:
                raise ValueError('DP epsilon selection belongs to another protocol')
            verify_hashes(saved['evidence_sha256'])
            for stage in ('screen', 'refit'):
                summary = json.loads((Path(entry['selection_file']).parent / (stage + '_SUMMARY.json')).read_text())
                verify_hashes(summary['assessment_sha256'])
            refit = json.loads((Path(entry['selection_file']).parent / 'refit_SUMMARY.json').read_text())['candidates']
            winner = rank(refit)[0]
            if (saved['winner'] != winner or entry['settings'] != allowed.get(winner['arm_id'])
                    or entry['selection_sha256'] != sha256(entry['selection_file'])
                    or entry['mean_validation_utility'] != winner['mean_validation_utility']
                    or entry['settings'] != saved['settings']):
                raise ValueError('DP selected parameters do not match the frozen validation ranking')
        authorized={epsilon_key(e) for e in config['dp_search_coarse_epsilons']}
        for step in range(policy['max_refinements_per_target']):
            for method in TARGETS:
                decision=selection_path(config).parent/'refinement'/f'{mode}_step{step}_{method}.json'
                value=validate_decision(config,mode,decision)
                if value['epsilon'] is not None:authorized.add(epsilon_key(value['epsilon']))
        if set(keys)!=authorized:
            raise ValueError('DP epsilon catalog differs from the validation-only refinement decisions')
    return result


def apply_selection(config, mode, epsilon):
    result = require_selection(config)
    matches = [r for r in result['modes'][mode] if epsilon_key(r['epsilon']) == epsilon_key(epsilon)]
    if len(matches) != 1:
        raise ValueError('DP epsilon is outside the auxiliary-frozen evaluated catalog')
    winner = matches[0]
    config['learning_rate'] = winner['settings']['learning_rate']
    config['dp'].update(epsilon=float(epsilon), clip_norm=winner['settings']['clip_norm'])
    config.update(dp_selection_file=str(selection_path(config)),
                  expected_dp_selection_sha256=sha256(selection_path(config)),
                  dp_selected_arm_id=winner['settings']['arm_id'])


def require_final_config(config):
    from .defense_tuning import require_selection as require_lf
    require_lf(selection_base(config), 'donor_matched')
    if config.get('training_protocol') != 'donor_matched' or config.get('local_training_unit') != 'donor':
        raise ValueError('Tuned DP requires the matched donor-local training protocol')
    expected = copy.deepcopy(config)
    apply_selection(expected, config['defense'], config['dp']['epsilon'])
    for name in ('learning_rate', 'dp_selected_arm_id', 'expected_dp_selection_sha256', 'dp_selection_file'):
        if config.get(name) != expected[name]:
            raise ValueError('DP run overrides the auxiliary-selected ' + name)
    if config['dp']['clip_norm'] != expected['dp']['clip_norm']:
        raise ValueError('DP run overrides the auxiliary-selected clipping bound')
    if config['rounds'] != config['planned_training_rounds']:
        raise ValueError('Final DP training budget differs from the full-budget auxiliary refit')


def write_stage_plan(base, mode, epsilon, arms, policy, directory, stage):
    authorize_epsilon(base,mode,epsilon)
    directory = Path(directory); plan = directory / (stage + '_PLAN.json'); entries = []
    for arm in arms:
        for seed in policy[stage + '_seeds']:
            filename = directory / 'configs' / f'{stage}_{arm["arm_id"]}_s{seed}.json'
            config = copy.deepcopy(base)
            config.update(defense=mode, defense_kwargs={}, seed=int(seed), rounds=policy[stage + '_rounds'],
                          evaluate_rounds=[policy[stage + '_rounds']], cohort='shadow', local_epochs=1,
                          learning_rate=arm['learning_rate'], weight_decay=base.get('weight_decay', .01),
                          batch_size=base.get('batch_size', 1), query_seed=base.get('query_seed', 1729),
                          local_training_unit='donor', training_protocol='donor_matched', training_donor_fraction=1.,
                          save_client_uploads=True, dp_tuning_trial=True, dp_tuning_arm_id=arm['arm_id'],
                          dp_tuning_stage=stage, dp_tuning_config_file=str(filename), dp_tuning_plan=str(plan),
                          utility_all_checkpoints=False, round_adaptive_curves=False,
                          experiment_id=f'dp_tuning_{mode}_eps{epsilon_key(epsilon)}_{stage}_{arm["arm_id"]}',
                          pretrained_control_root=str(Path(base['dp_tuning_root']) / 'pretrained_only'),
                          output=str(directory / 'runs' / f'{stage}_{arm["arm_id"]}_s{seed}'))
            config['dp'].update(epsilon=float(epsilon), clip_norm=arm['clip_norm'])
            immutable_json(filename, config)
            entries.append({'config': str(filename), 'sha256': sha256(filename), 'arm_id': arm['arm_id'], 'seed': seed})
    immutable_json(plan, {'input_binding': binding(base), 'mode': mode, 'epsilon': float(epsilon),
                         'stage': stage, 'rounds': policy[stage + '_rounds'], 'seeds': policy[stage + '_seeds'],
                         'trials': entries, 'target_results_or_test_used': False})
    return entries


def require_trial(config):
    if (config.get('cohort') != 'shadow' or config.get('training_protocol') != 'donor_matched'
            or config.get('local_training_unit') != 'donor'):
        raise ValueError('DP tuning must train shadow donors only, never target donors')
    policy = policy_for(config); saved = json.loads(Path(config['dp_tuning_plan']).read_text())
    filename = Path(config['dp_tuning_config_file'])
    matches = [r for r in saved['trials'] if r['config'] == str(filename)]
    if (saved['input_binding'] != binding(config) or len(matches) != 1
            or sha256(filename) != matches[0]['sha256'] or json.loads(filename.read_text()) != config):
        raise ValueError('DP tuning trial differs from its frozen auxiliary plan')
    stage = config['dp_tuning_stage']
    if (saved['seeds'] != policy[stage + '_seeds'] or saved['rounds'] != policy[stage + '_rounds']
            or config['seed'] not in saved['seeds'] or config['rounds'] != saved['rounds']):
        raise ValueError('DP tuning seed or budget changed')
    allowed = {r['arm_id']: r for r in candidates(policy, config['dp_search_base_learning_rate'])}
    arm = allowed.get(config['dp_tuning_arm_id'])
    if (not arm or config['defense'] not in MODES or config['defense'] != saved['mode']
            or float(config['dp']['epsilon']) != saved['epsilon'] or config['defense_kwargs']
            or config['dp']['clip_norm'] != arm['clip_norm'] or config['learning_rate'] != arm['learning_rate']):
        raise ValueError('DP tuning trial is outside the predeclared candidate space')
    authorize_epsilon(config,config['defense'],config['dp']['epsilon'])
    if (sha256(config['manifest']) != sha256(config['native_source_manifest'])
            or sha256(config['query_manifest']) != config['tuning_source_query_sha256']):
        raise ValueError('DP tuning must retain the full frozen source roles and query budget')


def check_accounting(config,run):
    from .privacy import gaussian_noise_multiplier,composed_epsilon
    ledger=json.loads((Path(run)/'privacy_ledger.json').read_text());settings=config['dp']
    multiplier=gaussian_noise_multiplier(settings['epsilon'],settings['delta'],config['rounds'])
    normalizer=settings['public_normalizer'] if config['defense']=='donor_cdp' else 1
    sensitivity=settings['clip_norm']*(2 if settings['adjacency']=='replace_one' else 1)/normalizer
    if len(ledger)!=config['rounds']:
        raise ValueError('DP tuning accounting has incomplete release coverage')
    for round_num,row in enumerate(ledger,1):
        expected={'target_epsilon':settings['epsilon'],'delta':settings['delta'],
                  'noise_multiplier':multiplier,'noise_std':multiplier*sensitivity,
                  'l2_clip_norm':settings['clip_norm'],'public_normalizer':normalizer,
                  'composed_epsilon':composed_epsilon(multiplier,settings['delta'],round_num)}
        if (row.get('round')!=round_num or row.get('releases')!=round_num
                or row.get('privacy_unit')!='donor' or row.get('adjacency')!=settings['adjacency']
                or row.get('noise_rng')!='independent_private_seed_not_exported'
                or any(not math.isclose(float(row.get(k,float('nan'))),v,rel_tol=1e-9,abs_tol=1e-12)
                       for k,v in expected.items())):
            raise ValueError('DP tuning accounting differs from selected clipping/noise/budget')
    return ledger[-1]


def record_numerical_failure(config,message):
    require_trial(config)
    marker=Path(config['output'])/'NUMERICAL_FAILURE.json'
    immutable_json(marker,{'status':'invalid_training_numerical_failure','exception_type':'FloatingPointError',
        'message':message,'input_binding':binding(config),'config_sha256':sha256(config['dp_tuning_config_file']),
        'seed':config['seed'],'arm_id':config['dp_tuning_arm_id'],'cohort':'shadow',
        'incomplete_run_preserved':True,'successful_completion_claimed':False})


def numerical_failure(config):
    from .protocol import fingerprint
    run=Path(config['output']);marker=run/'NUMERICAL_FAILURE.json'
    if not marker.exists():return None
    saved=json.loads(marker.read_text())
    run_config=json.loads((run/'run_config.json').read_text())
    if ((run/'completion.json').exists() or saved.get('status')!='invalid_training_numerical_failure'
            or saved.get('exception_type')!='FloatingPointError' or saved.get('cohort')!='shadow'
            or saved.get('input_binding')!=binding(config)
            or saved.get('config_sha256')!=sha256(config['dp_tuning_config_file'])
            or run_config.get('cohort')!='shadow' or fingerprint(run_config)!=fingerprint(config)):
        raise ValueError('Invalid or stale numerical-failure evidence')
    return {**saved,'failure_marker':str(marker),'failure_sha256':sha256(marker)}


def run_trial(entry, policy):
    from .protocol import fingerprint
    from .utility import export_embeddings, evaluate_embeddings, bootstrap_embeddings
    filename = Path(entry['config']); config = json.loads(filename.read_text()); run = Path(config['output'])
    if sha256(filename) != entry['sha256']:
        raise ValueError('Frozen DP tuning config changed')
    require_trial(config)
    failure=numerical_failure(config)
    if failure is not None:return failure
    if not (run / 'completion.json').is_file():
        env = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[2]) +
               (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')}
        try:
            subprocess.run([sys.executable, '-m', 'fedgfm_privacy.core.cli', 'train',
                            '--config', str(filename), '--cohort', 'shadow'], check=True, env=env)
        except subprocess.CalledProcessError:
            failure=numerical_failure(config)
            if failure is None:raise
            return failure
    saved = json.loads((run / 'run_config.json').read_text())
    if (fingerprint(saved) != fingerprint(config) or saved.get('cohort') != 'shadow'
            or json.loads((run / 'completion.json').read_text()).get('status') != 'complete'):
        raise ValueError('Completed DP tuning run mismatch')
    scores = read_records(run / 'attack_scores.csv')
    actual = {r['donor_id']: int(r['observed_member']) for r in read_records(run / 'actual_donor_membership.csv')}
    if not scores or any(r['cohort'] != 'shadow' or r['split'] not in {'shadow_train', 'shadow_holdout'}
                         or actual.get(r['donor_id']) != int(r['member']) for r in scores):
        raise ValueError('DP tuning exposure audit includes target donors or inconsistent membership')
    checkpoint = run / f'checkpoint_{config["rounds"]:04d}.pt'; analysis = run / 'dp_tuning_assessment'
    accounting=check_accounting(config,run)
    family = 'GSFM' if config['adapter'] == 'gsfm' else 'GEFM'
    inputs = {'config_sha256': sha256(run / 'run_config.json'), 'checkpoint_sha256': sha256(checkpoint),
              'score_sha256': sha256(run / 'attack_scores.csv'), 'policy_sha256': config['expected_dp_search_policy_sha256'],
              'privacy_ledger_sha256':sha256(run/'privacy_ledger.json'),
              'utility_manifest_sha256': config['expected_utility_manifest_sha256'][family]}
    marker = analysis / 'RESULT.json'
    if marker.exists():
        result = json.loads(marker.read_text())
        if result['inputs'] != inputs:
            raise ValueError('Cached DP auxiliary assessment has different inputs')
        verify_hashes(result['artifact_sha256']); return result
    exported = export_embeddings(config, checkpoint, read_records(config['utility_manifests'][family]),
                                 analysis / 'validation_utility', split='validation')
    metrics = evaluate_embeddings(exported)
    repeats = policy[config['dp_tuning_stage'] + '_bootstrap_repeats']
    draws = analysis / 'validation_utility_draws.json'
    write_json(draws, bootstrap_embeddings(exported, repeats=repeats, seed=policy['bootstrap_seed']))
    metrics['utility_draws_path'] = str(draws.resolve())
    write_json(analysis / 'validation_utility_metrics.json', metrics)
    result = {'inputs': inputs, 'arm_id': config['dp_tuning_arm_id'], 'seed': config['seed'],
              'cohort': 'shadow', 'mode': config['defense'], 'epsilon': config['dp']['epsilon'],
              'utility': metrics, 'attack_scores_used_for_ranking': False,
              'verified_final_DP_accounting':accounting,
              'target_results_or_test_utility_used': False,
              'artifact_sha256': {str(p): sha256(p) for p in [draws, analysis / 'validation_utility_metrics.json',
                                                           analysis / 'validation_utility/utility_config.json']}}
    write_json(marker, result); return result


def summarize(entries, arms, policy, directory, stage, *, trial_runner=None, assessment_name='dp_tuning_assessment'):
    groups = defaultdict(list); markers = {}; summaries = [];invalid=[]
    for entry in entries:
        result = (trial_runner or run_trial)(entry, policy); groups[result['arm_id']].append(result)
        if result.get('status')=='invalid_training_numerical_failure':
            markers[result['failure_marker']]=result['failure_sha256'];continue
        config = json.loads(Path(entry['config']).read_text())
        marker = Path(config['output']) / assessment_name / 'RESULT.json'; markers[str(marker)] = sha256(marker)
    for arm in arms:
        results = groups[arm['arm_id']]
        if {r['seed'] for r in results} != set(policy[stage + '_seeds']):
            raise ValueError('Incomplete auxiliary DP seed coverage')
        if any(r.get('status')=='invalid_training_numerical_failure' for r in results):
            invalid.append({**arm,'status':'excluded_any_seed_numerical_failure',
                'failed_seeds':[r['seed'] for r in results if r.get('status')=='invalid_training_numerical_failure'],
                'successful_seed_subset_utility_not_used':True});continue
        if len({r['utility']['utility_input_sha256'] for r in results}) != 1:
            raise ValueError('Auxiliary DP utility cohort changed across seeds')
        arrays = [np.asarray(json.loads(Path(r['utility']['utility_draws_path']).read_text())) for r in results]
        repeats = policy[stage + '_bootstrap_repeats']; sizes = {len(x) for x in arrays}
        if len(sizes) != 1 or next(iter(sizes)) < repeats:
            raise ValueError('Missing synchronized validation utility draws')
        rng = np.random.default_rng(policy['bootstrap_seed']); values = []
        for _ in range(repeats):
            draw = int(rng.integers(0, next(iter(sizes)))); seeds = rng.integers(0, len(arrays), len(arrays))
            values.append(float(np.mean([arrays[i][draw] for i in seeds])))
        summaries.append({**arm, 'mean_validation_utility': float(np.mean([r['utility']['utility'] for r in results])),
                          'validation_utility_ci_low': float(np.quantile(values, .025)),
                          'validation_utility_ci_high': float(np.quantile(values, .975))})
    path = Path(directory) / (stage + '_SUMMARY.json')
    immutable_json(path, {'candidates': summaries, 'assessment_sha256': markers,
                         'invalid_candidates':invalid,
                         'target_results_test_utility_or_attack_metrics_used': False})
    write_records(path.with_suffix('.csv'),[{**r,'status':'complete_all_seeds'} for r in summaries]+invalid)
    rank(summaries)
    return summaries


def evaluate_epsilon(base, mode, epsilon, policy, root):
    directory = Path(root) / mode / ('eps_' + epsilon_key(epsilon)); marker = directory / 'EPSILON_SELECTION.json'
    arms = candidates(policy, base['dp_search_base_learning_rate'])
    screen_entries = write_stage_plan(base, mode, epsilon, arms, policy, directory, 'screen')
    screen = summarize(screen_entries, arms, policy, directory, 'screen')
    selected = {r['arm_id'] for r in rank(screen)[:policy['finalist_count']]}
    finalists = [r for r in arms if r['arm_id'] in selected]
    refit_entries = write_stage_plan(base, mode, epsilon, finalists, policy, directory, 'refit')
    refit = summarize(refit_entries, finalists, policy, directory, 'refit'); winner = rank(refit)[0]
    files = [directory / name for name in ('screen_PLAN.json', 'screen_SUMMARY.json', 'refit_PLAN.json', 'refit_SUMMARY.json')]
    settings = next(r for r in arms if r['arm_id'] == winner['arm_id'])
    immutable_json(marker, {'input_binding': binding(base), 'mode': mode, 'epsilon': float(epsilon),
                            'settings': settings, 'winner': winner,
                            'evidence_sha256': {str(p): sha256(p) for p in files},
                            'full_budget_restart_not_screen_checkpoint_warm_start': True})
    return {'epsilon': float(epsilon), 'settings': settings, 'mean_validation_utility': winner['mean_validation_utility'],
            'selection_file': str(marker), 'selection_sha256': sha256(marker)}


def refinement_decision(points, target, tolerance):
    """Bracket actual observed utilities; do not assume monotonicity or extrapolate."""
    points = sorted(points, key=lambda r: r['epsilon'])
    if any(abs(r['mean_validation_utility'] - target) <= tolerance for r in points):
        return {'status': 'observed_validation_match', 'epsilon': None}
    brackets = [(a, b) for a, b in zip(points, points[1:])
                if (a['mean_validation_utility'] - target) * (b['mean_validation_utility'] - target) < 0]
    if not brackets:
        return {'status': 'no_observed_bracket_no_extrapolation', 'epsilon': None}
    a, b = min(brackets, key=lambda p: (math.log(p[1]['epsilon'] / p[0]['epsilon']), p[0]['epsilon']))
    midpoint = float(epsilon_key(math.sqrt(a['epsilon'] * b['epsilon'])))
    if midpoint in {r['epsilon'] for r in points} or not a['epsilon'] < midpoint < b['epsilon']:
        return {'status': 'numerical_refinement_limit', 'epsilon': None}
    return {'status': 'evaluate_new_epsilon', 'epsilon': midpoint,
            'lower_epsilon': a['epsilon'], 'upper_epsilon': b['epsilon'],
            'lower_validation_utility': a['mean_validation_utility'],
            'upper_validation_utility': b['mean_validation_utility']}


def validate_decision(config,mode,filename):
    from .defense_tuning import require_selection as require_lf
    value=json.loads(Path(filename).read_text());policy=policy_for(config)
    if (value['input_binding']!=binding(config) or value['mode']!=mode or value['method'] not in TARGETS
            or not 0<=value['step']<policy['max_refinements_per_target']):
        raise ValueError('Refinement decision belongs to another protocol or exceeds its budget')
    target=require_lf(selection_base(config),'donor_matched')['winners'][value['method']]['mean_validation_utility']
    verify_hashes(value['prior_evaluations_sha256'])
    points=[]
    for path in value['prior_evaluations_sha256']:
        saved=json.loads(Path(path).read_text())
        if saved['mode']!=mode or saved['input_binding']!=binding(config):
            raise ValueError('Refinement bracket includes an incompatible DP evaluation')
        points.append({'epsilon':saved['epsilon'],'mean_validation_utility':saved['winner']['mean_validation_utility']})
    expected=refinement_decision(points,target,config['dp_search_utility_tolerance'])
    if value['target_validation_utility']!=target or any(value.get(k)!=v for k,v in expected.items()):
        raise ValueError('Refinement is not the predeclared midpoint of an observed validation bracket')
    return value


def authorize_epsilon(config,mode,epsilon):
    key=epsilon_key(epsilon)
    if mode not in MODES:raise ValueError('Unsupported donor DP mode')
    if key in {epsilon_key(e) for e in config['dp_search_coarse_epsilons']}:return
    policy=policy_for(config)
    for step in range(policy['max_refinements_per_target']):
        for method in TARGETS:
            path=selection_path(config).parent/'refinement'/f'{mode}_step{step}_{method}.json'
            if path.exists():
                value=validate_decision(config,mode,path)
                if value['epsilon'] is not None and epsilon_key(value['epsilon'])==key:return
    raise ValueError('Epsilon is neither coarse nor authorized by a frozen validation-only refinement decision')


def search(paths, model_configs):
    from .ordered_gates import require_utility
    from .native_preflight import require_native_preflight
    from .defense_tuning import require_selection as require_lf
    from .review_workflow import export_pretrained
    result_rows = []; root = Path(paths['work_root']) / 'dp_tuning'
    selected = [json.loads(Path(p).read_text()) for p in model_configs
                if paths['review_models'] == ['all'] or json.loads(Path(p).read_text())['backbone'] in paths['review_models']]
    if not selected:
        raise ValueError('DP tuning requires at least one configured representative backbone')
    for base in selected:
        base=selection_base(base)
        policy = policy_for(base); require_utility(base); require_native_preflight(base)
        lf = require_lf(base, 'donor_matched')
        if policy['refit_rounds'] != paths['rounds'] or policy['refit_rounds'] < 200:
            raise ValueError('DP full-budget refit must match final production rounds')
        aux_seeds = policy['screen_seeds'] + policy['refit_seeds']
        lf_policy = json.loads(Path(base['defense_search_policy_file']).read_text())
        if (len(set(aux_seeds)) != len(aux_seeds)
                or set(aux_seeds) & set(paths['seeds'] + lf_policy['screen_seeds'] + lf_policy['refit_seeds'])):
            raise ValueError('DP auxiliary seeds must be distinct from LF/AS tuning and final seeds')
        directory = selection_path(base).parent
        if not selection_path(base).exists():
            aux = {r['donor_id']: r['split'] for r in read_records(base['manifest'])
                   if r['split'] in {'shadow_train', 'shadow_holdout'}}
            immutable_json(directory / 'INPUTS.json', {'input_binding': binding(base), 'auxiliary_roles': aux,
                                                      'implementation_sha256':implementation_hashes(),
                                                      'target_results_and_test_utility_used': False})
            entries = original_entries([base], aux_seeds, root / 'pretrained_configs', cohort='shadow')
            export_pretrained(entries, root / 'pretrained_only', repeats=policy['screen_bootstrap_repeats'], cohort='shadow')
            catalog = {}; decision_files = []
            for mode in MODES:
                points = {epsilon_key(e): evaluate_epsilon(base, mode, float(e), policy, directory)
                          for e in base['dp_search_coarse_epsilons']}
                for step in range(policy['max_refinements_per_target']):
                    for method in TARGETS:
                        target = lf['winners'][method]['mean_validation_utility']
                        decision = refinement_decision(list(points.values()), target, base['dp_search_utility_tolerance'])
                        filename = directory / 'refinement' / f'{mode}_step{step}_{method}.json'
                        immutable_json(filename, {**decision, 'method': method, 'target_validation_utility': target,
                            'mode':mode,'step':step,
                            'input_binding': binding(base), 'prior_evaluations_sha256':
                                {r['selection_file']: r['selection_sha256'] for r in points.values()},
                            'source': 'LF_AS_shadow_refit_validation_utility_not_target_results'})
                        decision_files.append(filename)
                        if decision['epsilon'] is not None:
                            e = decision['epsilon']; points[epsilon_key(e)] = evaluate_epsilon(base, mode, e, policy, directory)
                catalog[mode] = sorted(points.values(), key=lambda r: r['epsilon'])
            matches=[]
            for mode,points in catalog.items():
                for method in TARGETS:
                    target=lf['winners'][method]['mean_validation_utility']
                    eligible=[r for r in points if abs(r['mean_validation_utility']-target)<=base['dp_search_utility_tolerance']]
                    nearest=min(points,key=lambda r:abs(r['mean_validation_utility']-target))
                    match=min(eligible,key=lambda r:r['epsilon']) if eligible else None
                    matches.append({'mode':mode,'target_defense':method,'target_shadow_validation_utility':target,
                        'status':'matched_auxiliary_validation' if match else 'no_match_after_bounded_auxiliary_search',
                        'matched_epsilon':match['epsilon'] if match else None,
                        'nearest_epsilon':nearest['epsilon'],
                        'nearest_validation_gap':nearest['mean_validation_utility']-target,
                        'final_target_validation_match_not_guaranteed':True,'test_or_target_attack_results_used':False})
            write_records(directory/'MATCHING_STATUS.csv',matches)
            files = [directory / 'INPUTS.json', *decision_files,
                     directory/'MATCHING_STATUS.csv',
                     *[Path(r['selection_file']) for values in catalog.values() for r in values]]
            immutable_json(selection_path(base), {'status': 'selected_on_shadow_validation_only',
                'input_binding': binding(base), 'modes': catalog, 'policy_sha256': base['expected_dp_search_policy_sha256'],
                'evidence_sha256': {str(p): sha256(p) for p in files},
                'target_results_or_test_used': False, 'global_optimality_claimed': False,
                'auxiliary_scores_are_selection_results_not_target_evidence': True,
                'per_run_epsilon_not_joint_public_release_budget': True})
        frozen = require_selection(base)
        for mode, entries in frozen['modes'].items():
            for entry in entries:
                result_rows.append({'backbone': base['backbone'], 'defense': mode, 'epsilon': entry['epsilon'],
                    **entry['settings'], 'mean_shadow_validation_utility': entry['mean_validation_utility'],
                    'selected_clipping_on_grid_boundary':entry['settings']['clip_norm'] in
                        {min(policy['clip_bounds']),max(policy['clip_bounds'])},
                    'selected_learning_rate_on_grid_boundary':entry['settings']['learning_rate_multiplier'] in
                        {min(policy['learning_rate_multipliers']),max(policy['learning_rate_multipliers'])},
                    'origin': 'coarse' if entry['epsilon'] in base['dp_search_coarse_epsilons'] else 'actual_refinement',
                    'selection_file': str(selection_path(base)), 'selection_sha256': sha256(selection_path(base))})
    write_records(root / 'SELECTED_DP_PARAMETERS.csv', result_rows)
    return result_rows
