"""Bounded shadow development, immutable final plans and verified train/evaluate jobs.

Development uses a small finite search (LF/AS candidates and an epsilon/clip grid)
on shadow donors only. Target labels and utility-test outcomes never enter
development ranking.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import time

from .common import REPOSITORY, checked_call, defense_methods, digest, load, save, source_hashes
from fedgfm_privacy.core.io import read_records, write_records

BRANCHES = ('site_fedavg', 'donor_matched')
DEFENSES = ('none', 'leakage_filter', 'advsmooth')
DP_MODES = ('donor_cdp', 'donor_ldp')


def reference_file(root):
    """Workspace copy of the per-model learning rates and defense parameters."""
    copy = Path(root) / 'reproduction.json'
    return copy if copy.is_file() else REPOSITORY / 'configs/reproduction.json'


def base_config(paths, model, branch):
    return load(Path(paths['work_root']) / 'branch_configs' / model / (branch + '.json'))


def freeze(root, settings, paths):
    """Freeze a Site FedAvg LR and explicitly reuse it for donor-matched work."""
    from fedgfm_privacy.core.model_tuning import require_selection, selection_path
    from fedgfm_privacy.core.ordered_gates import require_utility
    from fedgfm_privacy.core.native_preflight import require_native_preflight
    reference_path=reference_file(root)
    reference=load(reference_path)['models'];models={}
    for model in settings['models']:
        site=base_config(paths,model,'site_fedavg')
        path=selection_path(site,'site_fedavg')
        if path.exists():
            chosen=require_selection(site,'site_fedavg')
            lr=chosen['settings']['learning_rate'];source=str(path)
            origin='shadow_validation_Site_FedAvg_search'
        else:
            lr=reference[model]['learning_rate'];source=str(reference_path)
            origin='reference_configuration_replay; no new LR search claimed'
        branches={}
        for branch in BRANCHES:
            base=base_config(paths,model,branch)
            require_utility(base);require_native_preflight(base)
            branches[branch]=dict(lr=lr,selection_file=source,selection_sha256=digest(source),
                selection_protocol='site_fedavg',selection_origin=origin,
                donor_LR_separately_searched=False,base_config_sha256=digest(
                    Path(paths['work_root'])/'branch_configs'/model/(branch+'.json')))
        models[model]=dict(branches=branches)
    value=dict(schema='fedgfm-bounded-contract-v1',models=models,protocol=settings['protocol'],
        paths_sha256=digest(root/'paths.json'),code_sha256=source_hashes(),
        target_data_used_for_selection=False,test_utility_used_for_selection=False)
    save(root/'CONTRACT.json',value,frozen=True)
    return value


def require_config(config):
    """Reject changed code, parameter subsets, target tuning and stale inputs."""
    job=Path(config['public_job'])
    if load(job)!=config:raise ValueError('Runtime config differs from its immutable public job')
    contract_file=Path(config['public_contract']);root=contract_file.parent
    if digest(contract_file)!=config['public_contract_sha256']:raise ValueError('Changed public contract')
    contract=load(contract_file)
    if job.resolve().parent!=(root/'jobs').resolve():raise ValueError('Job is outside its bound workspace')
    if digest(root/'paths.json')!=contract['paths_sha256']:raise ValueError('Changed source paths')
    for relative,expected in contract['code_sha256'].items():
        if digest(REPOSITORY/relative)!=expected:raise ValueError('Changed executable source: '+relative)
    selected=contract['models'][config['backbone']]['branches'][config['training_protocol']]
    if config['learning_rate']!=selected['lr'] or digest(selected['selection_file'])!=selected['selection_sha256']:
        raise ValueError('Job differs from its frozen Site FedAvg LR')
    if (config.get('lora') is not None or config.get('trainable_regex')
            or config.get('finetuning_mode')!='full'):
        raise ValueError('This release trains every backbone parameter, including HyenaDNA Small')
    policy=contract['protocol']
    from .setup import batch_size
    expected=dict(rounds=policy['rounds'],batch_size=batch_size(policy,config['backbone']),
        local_epochs=policy['exposure_local_epochs'] if config['public_phase']=='exposure' else policy['local_epochs'],
        weight_decay=policy['weight_decay'],gradient_clip=policy['gradient_clip'])
    for key,value in expected.items():
        if config.get(key)!=value:raise ValueError(f'Job {key}={config.get(key)!r} differs from the frozen protocol value {value!r}')
    if config['public_phase']=='development':
        if config['cohort']!='shadow' or config['seed']!=policy['development_seed']:
            raise ValueError('Development must use shadow donors only')
    else:
        if config['defense'] not in policy['primary_methods']:
            raise ValueError('Final defense is outside the frozen workspace selection.')
        if config['seed'] not in policy['final_seeds']:raise ValueError('Undeclared final seed')
        path=root/'DEFENSE_SELECTION.json'
        if digest(path)!=config['public_selection_sha256']:raise ValueError('Changed defense settings')
        selected=load(path)
        if config['defense'] in DEFENSES[1:]:
            expected=selected['defenses'][config['backbone']]['donor_matched'][config['defense']]['params']
            if config['defense_kwargs']!=expected:raise ValueError('Changed LF/AS parameters')
        elif config['defense'] in DP_MODES:
            if config['dp']['epsilon']!=policy['final_epsilon']:
                raise ValueError(f"The primary comparison fixes epsilon={policy['final_epsilon']}")
            points=selected['dp'][config['backbone']][config['defense']]
            if not any(p['epsilon']==policy['final_epsilon'] and p['clip']==config['dp']['clip_norm'] for p in points):
                raise ValueError('Changed donor-DP clipping')
        elif config['defense']!='none':
            expected=load(reference_file(root))['models'][config['backbone']]['adapted_defenses'][config['defense']]
            if config['defense_kwargs']!=expected:raise ValueError('Changed fixed adaptation settings')


def job_config(root, paths, model, branch, defense, seed, cohort, phase,
               *, label=None, parameters=None, epsilon=None, clip=None):
    """Write one immutable job; all four donor queries retain their global role."""
    from fedgfm_privacy.defenses import targeted_defense_defaults
    from .setup import batch_size
    contract = load(root / 'CONTRACT.json')
    policy = contract['protocol']
    base = base_config(paths, model, branch)
    selected = contract['models'][model]['branches'][branch]
    experiment = f'{phase}_{branch}_{label or defense}'
    name = f'{model}__{experiment}__s{seed}_{cohort}'
    filename = root / 'jobs' / (name + '.json')
    development = phase == 'development'
    config = deepcopy(base)
    config.update(public_contract=str(root / 'CONTRACT.json'),
        public_contract_sha256=digest(root / 'CONTRACT.json'), public_job=str(filename),
        public_phase=phase, seed=seed, cohort=cohort, rounds=policy['rounds'],
        evaluate_rounds=policy['checkpoints'],
        local_epochs=policy['exposure_local_epochs'] if phase == 'exposure' else policy['local_epochs'],
        weight_decay=policy['weight_decay'], gradient_clip=policy['gradient_clip'],
        batch_size=batch_size(policy, model), finetuning_mode='full', lora=None, trainable_regex=None,
        learning_rate=selected['lr'], selected_model_learning_rate=selected['lr'],
        expected_model_selection_sha256=selected['selection_sha256'],
        training_protocol=branch, local_training_unit='site' if branch == 'site_fedavg' else 'donor',
        training_donor_fraction=.5 if phase == 'size' else 1., defense=defense,
        defense_kwargs={**(targeted_defense_defaults(defense) if defense in DEFENSES[1:] else {}), **(parameters or {})},
        experiment_id=experiment, save_client_uploads=True,
        utility_all_checkpoints=False,
        round_adaptive_curves=False, output=str(root / ('development' if development else 'runs') / name),
        pretrained_control_root=str(Path(base['model_tuning_root']) / 'pretrained_only' if development else Path(paths['work_root']) / 'pretrained_only'))
    if not development:
        config['public_selection_sha256'] = digest(root / 'DEFENSE_SELECTION.json')
    if branch == 'site_fedavg':
        config.pop('public_normalizer', None)
    if epsilon is not None:
        config['dp'].update(epsilon=epsilon, clip_norm=clip)
    if phase == 'size':
        from fedgfm_privacy.core.data import nested_training_subset
        from fedgfm_privacy.core.native_preflight import validate_rows
        subset_file = root / 'subsets' / (model + '.jsonl.gz')
        if not subset_file.exists():
            subset = nested_training_subset(read_records(base['manifest']), .5,
                       roles=('train', 'shadow_train'), validator=validate_rows)
            write_records(subset_file, subset)
        config.update(manifest=str(subset_file), query_manifest=str(subset_file),
                      expected_manifest_sha256=digest(subset_file),
                      expected_query_manifest_sha256=digest(subset_file),
                      expected_role_counts=validate_rows(read_records(subset_file))['role_counts'])
    save(filename, config, frozen=True)
    return filename


def train_one(filename):
    """Reuse a verified complete run, but never overwrite an interrupted training job."""
    from fedgfm_privacy.core.protocol import fingerprint
    config = load(filename)
    run = Path(config['output'])
    if (run / 'completion.json').exists():
        saved = load(run / 'run_config.json')
        if (load(run / 'completion.json').get('status') != 'complete'
                or fingerprint(config) != fingerprint(saved)
                or not (run / f'checkpoint_{config["rounds"]:04d}.pt').exists()):
            raise ValueError('Completed run/config/checkpoint mismatch: ' + str(run))
        require_config(config)
        return
    if run.exists() and any(run.iterdir()):
        raise FileExistsError(f'Incomplete training is preserved at {run}. See docs/RECOVERY.md; no silent restart.')
    checked_call('-m', 'fedgfm_privacy.public.worker', 'train', filename)


def assess(filename, split='validation', number=None, *, privacy=False):
    """Compute real downstream utility from native embeddings, never from training loss."""
    config = load(filename)
    number = number or config['rounds']
    output = Path(config['public_contract']).parent / 'assessments' / filename.stem / f'{split}_{number}'
    checkpoint = Path(config['output']) / f'checkpoint_{number:04d}.pt'
    binding = dict(config=digest(filename), checkpoint=digest(checkpoint), privacy=privacy)
    marker = output / 'RESULT.json'
    if marker.exists():
        result = load(marker)
        if result['binding'] != binding or digest(result['utility_draws_path']) != result['draws_sha256']:
            raise ValueError('Cached utility assessment changed.')
        return result
    request = output / 'REQUEST.json'
    save(request, dict(config=str(filename), split=split, number=number, privacy=privacy), frozen=True)
    checked_call('-m', 'fedgfm_privacy.public.worker', 'assess', request)
    return load(marker)


def eligible_best(candidates, reference, limit):
    """Apply the paired validation floor before ranking shadow-only privacy."""
    import numpy as np
    choices = []
    for row in candidates:
        delta = np.asarray(row['draws']) - np.asarray(reference['draws'])
        if np.quantile(delta, .025) >= -limit:
            choices.append(row)
    if not choices:
        raise ValueError('No defense candidate satisfies the declared validation utility floor.')
    return min(choices, key=lambda r: (r['tpr_at_5pct_fpr_ci_high'], r['auroc_ci_high'], -r['utility'], r['tag']))


def development(root, settings, paths):
    """Evaluate the bounded LF/AS and donor-DP grid on shadow donors only."""
    from fedgfm_privacy.core.defense_tuning import candidate_settings
    policy = settings['protocol']
    methods = defense_methods(policy['primary_methods'])
    arms = {row['arm_id']: row for row in candidate_settings(load(REPOSITORY / 'configs/defense_search.json'))}
    winners, points, matches, failures = {}, {}, [], []
    catalog = load(REPOSITORY / 'configs/models.json')
    def trial(model, branch, defense, label, **kwargs):
        job = job_config(root, paths, model, branch, defense, policy['development_seed'], 'shadow', 'development', label=label, **kwargs)
        current=load(job)
        control=Path(current['pretrained_control_root'])/model/f"seed_{policy['development_seed']}"/'control.json'
        if not control.exists():
            from fedgfm_privacy.core.defense_tuning import original_entries
            from fedgfm_privacy.core.review_workflow import export_pretrained
            entries=original_entries([base_config(paths,model,branch)],[policy['development_seed']],
                root/'auxiliary_controls'/branch,cohort='shadow')
            export_pretrained(entries,Path(current['pretrained_control_root']),repeats=2000,cohort='shadow')
        failure_file = root / 'numerical_failures' / (job.stem + '.json')
        if failure_file.exists():
            if load(failure_file)['config_sha256'] != digest(job):
                raise ValueError('Preserved numerical failure belongs to a changed config.')
            failures.append(str(failure_file))
            return None
        # Only explicit nonfinite floating-point failures are excluded. OOM,
        # network, data, code and interrupted jobs remain errors that need repair.
        try:
            train_one(job)
            value = assess(job, privacy=defense in DEFENSES[1:])
        except Exception as error:
            run = Path(load(job)['output'])
            marker = run / 'numerical_failure.json'
            if not marker.exists():
                raise
            saved = load(marker)
            if (saved.get('status')!='explicit_nonfinite_training_failure'
                    or saved.get('exception_type')!='FloatingPointError'
                    or saved.get('config_sha256')!=digest(job) or saved.get('cohort')!='shadow'):
                raise ValueError('Numerical failure marker is stale or outside shadow development.')
            save(failure_file, dict(config_sha256=digest(job), failure=saved), frozen=True)
            failures.append(str(failure_file))
            return None
        return {**value, 'tag': label, 'draws': load(value['utility_draws_path'])}
    for model in settings['models']:
        family = catalog[model]['family']
        branches = BRANCHES if model in policy['representatives'] else ('donor_matched',)
        winners[model] = {}
        for branch in branches:
            winners[model][branch] = {}
            # LF/AS tuning needs an undefended shadow reference, even when the
            # final comparison omits it. Fixed baselines and DP do not need it.
            if not set(methods).intersection(DEFENSES[1:]):
                continue
            reference = trial(model, branch, 'none', 'none')
            if reference is None:
                raise ValueError('The shadow baseline failed numerically; selection cannot proceed.')
            for defense, tags in [('leakage_filter', policy['lf_candidates']), ('advsmooth', policy['as_candidates'])]:
                if defense not in methods:
                    continue
                values = [trial(model, branch, defense, tag, parameters=arms[tag]['parameters']) for tag in tags]
                best = eligible_best([r for r in values if r is not None], reference, policy['max_validation_utility_drop'])
                winners[model][branch][defense] = dict(tag=best['tag'], params=arms[best['tag']]['parameters'], utility=best['utility'])
        points[model] = {}
        for mode in DP_MODES:
            if mode not in methods:
                continue
            mids = []
            for clip in [load(reference_file(root))['models'][model]['donor_dp'][mode]['clip_norm'] * factor for factor in (1.,10.)]:
                value = trial(model, 'donor_matched', mode, f"{mode}_e{policy['final_epsilon']}_c{clip}", epsilon=policy['final_epsilon'], clip=clip)
                if value is not None:
                    mids.append(dict(epsilon=policy['final_epsilon'], clip=clip, utility=value['utility']))
            if not mids:
                raise ValueError(f"No numerically valid DP clipping arm at epsilon={policy['final_epsilon']}.")
            mid = min(mids, key=lambda x: (-x['utility'], x['clip']))
            group = [mid]
            for epsilon in [e for e in policy['epsilon_grid'] if e != policy['final_epsilon']]:
                value = trial(model, 'donor_matched', mode, f'{mode}_e{epsilon}_c{mid["clip"]}', epsilon=epsilon, clip=mid['clip'])
                if value is not None:
                    group.append(dict(epsilon=epsilon, clip=mid['clip'], utility=value['utility']))
            points[model][mode] = sorted(group, key=lambda x: x['epsilon'])
            for defense in DEFENSES[1:]:
                if defense not in methods:
                    continue
                reference = winners[model]['donor_matched'][defense]['utility']
                eligible = [x for x in group if abs(x['utility'] - reference) <= policy['utility_tolerances'][family]]
                chosen = min(eligible, key=lambda x: x['epsilon']) if eligible else None
                matches.append(dict(model=model, method=defense, mode=mode,
                    epsilon=chosen['epsilon'] if chosen else None, reference_utility=reference,
                    status='matched' if chosen else 'no_match'))
    save(root / 'DEFENSE_SELECTION.json', dict(defenses=winners, dp=points, matches=matches,
        selected_defenses=methods,
        failures=failures, contract_sha256=digest(root / 'CONTRACT.json'),
        target_data_used_for_selection=False, test_utility_used_for_selection=False), frozen=True)


def reference_selection(root, settings):
    """Replay provided settings without manufacturing fresh validation results."""
    path=root/'DEFENSE_SELECTION.json'
    if path.exists():return load(path)
    reference=load(reference_file(root))['models']
    result=dict(defenses={},dp={},matches=[],failures=[],
        origin='reference_configuration_replay; not a newly executed hyperparameter search',
        source_sha256=digest(reference_file(root)),target_data_used_for_selection=False)
    for model in settings['models']:
        r=reference[model]
        result['defenses'][model]={'donor_matched':{k:{'params':v,'tag':'reference'} for k,v in r['defenses'].items()}}
        result['dp'][model]={k:[{'epsilon':settings['protocol']['final_epsilon'],'clip':v['clip_norm']}] for k,v in r['donor_dp'].items()}
    save(path,result,frozen=True)
    return result


def final_plan(root, settings, paths):
    """Create one target/shadow pair per selected defense and model (20 jobs per model for all ten)."""
    methods = defense_methods(settings['protocol']['primary_methods'])
    if not (root/'CONTRACT.json').exists():freeze(root,settings,paths)
    if methods != load(root/'CONTRACT.json')['protocol']['primary_methods']:
        raise ValueError('Defense selection differs from the frozen contract; use a new workspace.')
    selection=reference_selection(root,settings)
    reference=load(reference_file(root))['models']
    policy=settings['protocol'];seed=policy['final_seeds'][0]
    entries=[];catalog=load(REPOSITORY/'configs/models.json')
    for model in settings['models']:
        for defense in methods:
            params={};extra={}
            if defense in DEFENSES[1:]:params=selection['defenses'][model]['donor_matched'][defense]['params']
            elif defense in DP_MODES:
                chosen=next(x for x in selection['dp'][model][defense] if x['epsilon']==policy['final_epsilon'])
                extra=dict(epsilon=policy['final_epsilon'],clip=chosen['clip'])
            elif defense!='none':params=reference[model]['adapted_defenses'][defense]
            for cohort in ('target','shadow'):
                filename=job_config(root,paths,model,'donor_matched',defense,seed,cohort,'matched',parameters=params,**extra)
                entries.append(dict(config=str(filename),family=catalog[model]['family'],backbone=model,
                    cohort=cohort,seed=seed,phase='matched',defense=defense,training_protocol='donor_matched'))
    assert len(entries)==2*len(methods)*len(settings['models'])
    save(root/'FINAL_PLAN.json',entries,frozen=True)
    write_records(root/'plan/all_plan.csv',entries)
    return entries
