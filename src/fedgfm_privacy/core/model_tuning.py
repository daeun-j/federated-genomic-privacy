"""Backbone/protocol-specific learning rates, selected on auxiliary utility only."""
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from .defense_tuning import stable, immutable_json, original_entries
from .io import read_records, write_json, write_records, sha256


def candidates(policy, reference):
    if (policy.get('schema')!='auxiliary-model-lr-search-v1'
            or policy.get('training_data')!='shadow_train_only'
            or policy.get('utility_data')!='independent_utility_fit_and_validation_only'
            or any(policy.get(k) is not False for k in ('target_results_used','test_utility_used','attack_metrics_used_for_selection'))
            or policy.get('selection')!='maximum_mean_validation_utility_then_arm_id'
            or policy.get('numerical_failure')!='exclude_arm_if_any_seed_has_explicit_training_FloatingPointError'):
        raise ValueError('Unsupported or leakage-prone model learning-rate search policy')
    values=policy['learning_rate_multipliers']
    if (not values or len(values)!=len(set(values)) or not math.isfinite(reference) or reference<=0
            or any(not math.isfinite(x) or x<=0 for x in values) or policy['finalist_count']<1):
        raise ValueError('Invalid model learning-rate candidates')
    return [{'arm_id':f'lr_{i:02d}','learning_rate':float(reference*x),'learning_rate_multiplier':float(x)}
            for i,x in enumerate(values)]


def design_report(paths,policy):
    models=len(paths['models']);review=models if paths['review_models']==['all'] else len(paths['review_models'])
    arms=len(candidates(policy,1e-4));branches=models+review
    return {'backbone_protocol_combinations':branches,'candidates_per_protocol':arms,
        'maximum_model_tuning_runs':branches*(arms*len(policy['screen_seeds'])
            +min(arms,policy['finalist_count'])*len(policy['refit_seeds'])),
        'status':'design_only_not_executed','global_optimality_claimed':False}


def policy_for(config):
    path=Path(config['model_search_policy_file'])
    if sha256(path)!=config['expected_model_search_policy_sha256']:
        raise ValueError('Frozen model tuning policy changed')
    policy=json.loads(path.read_text());candidates(policy,config['model_search_reference_learning_rate'])
    return policy


def binding(config,branch):
    from .native_preflight import native_binding
    family='GSFM' if config['adapter']=='gsfm' else 'GEFM'
    root=Path(__file__).parent
    return stable({'native_binding':native_binding(config),'branch':branch,
        'preflight_sha256':sha256(config['native_preflight_file']),
        'full_query_sha256':config['tuning_source_query_sha256'],
        'utility_sha256':config['expected_utility_manifest_sha256'][family],
        'policy_sha256':config['expected_model_search_policy_sha256'],
        'ledger_sha256':config['expected_defense_parameter_ledger_sha256'],
        'reference_lr':config['model_search_reference_learning_rate'],
        'rounds':config['planned_training_rounds'],'weight_decay':config.get('weight_decay',.01),
        'local_epochs':config.get('local_epochs',1),'batch_size':config.get('batch_size',1),
        'query_seed':config.get('query_seed',1729),
        'public_normalizer':config.get('public_normalizer') if branch=='donor_matched' else None,
        'implementation_sha256':{name:sha256(root/name) for name in
            ('model_tuning.py','dp_tuning.py','training.py','cli.py','utility.py','utility_contract.py','protocol.py')}})


def selection_path(config,branch):
    return Path(config['model_tuning_root'])/config['backbone']/branch/'SELECTION.json'


def require_selection(config,branch):
    from .dp_tuning import verify_hashes,rank
    path=selection_path(config,branch)
    if not path.is_file():raise ValueError('Complete model-specific auxiliary LR tuning first: '+str(path))
    saved=json.loads(path.read_text());policy=policy_for(config)
    if saved.get('status')!='selected_on_shadow_validation_only' or saved.get('input_binding')!=binding(config,branch):
        raise ValueError('Model learning-rate selection is stale or bound to another backbone/protocol')
    verify_hashes(saved['evidence_sha256'])
    for stage in ('screen','refit'):
        summary=json.loads((path.parent/(stage+'_SUMMARY.json')).read_text());verify_hashes(summary['assessment_sha256'])
    summary=json.loads((path.parent/'refit_SUMMARY.json').read_text())['candidates'];winner=rank(summary)[0]
    settings=next((r for r in candidates(policy,config['model_search_reference_learning_rate']) if r['arm_id']==winner['arm_id']),None)
    if saved['winner']!=winner or saved['settings']!=settings:
        raise ValueError('Model learning rate differs from the frozen validation ranking')
    return saved


def selected_base(config,branch):
    result=copy.deepcopy(config)
    if not config.get('model_search_required'):return result
    selected=require_selection(config,branch)
    result.update(learning_rate=selected['settings']['learning_rate'],
        selected_model_learning_rate=selected['settings']['learning_rate'],
        model_selection_file=str(selection_path(config,branch)),
        expected_model_selection_sha256=sha256(selection_path(config,branch)))
    if branch=='donor_matched' and config.get('dp_search_required'):
        result['dp_search_base_learning_rate']=result['learning_rate']
    return result


def require_config(config):
    branch=config['training_protocol'];expected=selected_base(config,branch)
    for name in ('model_selection_file','expected_model_selection_sha256','selected_model_learning_rate'):
        if config.get(name)!=expected[name]:raise ValueError('Model LR selection is missing, changed or overridden: '+name)
    if config['defense'] not in {'donor_cdp','donor_ldp'} and config['learning_rate']!=expected['learning_rate']:
        raise ValueError('Non-DP run overrides its model/protocol-selected learning rate')
    if branch=='donor_matched' and config.get('dp_search_required'):
        if config['dp_search_base_learning_rate']!=expected['learning_rate']:
            raise ValueError('DP learning-rate grid is not anchored to the model-specific selection')


def write_stage_plan(base,branch,arms,policy,directory,stage):
    directory=Path(directory);plan=directory/(stage+'_PLAN.json');entries=[]
    for arm in arms:
        for seed in policy[stage+'_seeds']:
            filename=directory/'configs'/f'{stage}_{arm["arm_id"]}_s{seed}.json'
            config=copy.deepcopy(base)
            config.update(defense='none',defense_kwargs={},seed=int(seed),rounds=policy[stage+'_rounds'],
                evaluate_rounds=[policy[stage+'_rounds']],cohort='shadow',learning_rate=arm['learning_rate'],
                local_epochs=1,weight_decay=base.get('weight_decay',.01),batch_size=base.get('batch_size',1),
                query_seed=base.get('query_seed',1729),training_protocol=branch,
                local_training_unit='site' if branch=='site_fedavg' else 'donor',training_donor_fraction=1.,
                model_tuning_trial=True,model_tuning_stage=stage,model_tuning_arm_id=arm['arm_id'],
                model_tuning_config_file=str(filename),model_tuning_plan=str(plan),
                utility_all_checkpoints=False,round_adaptive_curves=False,save_client_uploads=True,
                pretrained_control_root=str(Path(base['model_tuning_root'])/'pretrained_only'),
                experiment_id=f'model_tuning_{branch}_{stage}_{arm["arm_id"]}',
                output=str(directory/'runs'/f'{stage}_{arm["arm_id"]}_s{seed}'))
            if branch=='site_fedavg':config.pop('public_normalizer',None);config.pop('dp',None)
            immutable_json(filename,config)
            entries.append({'config':str(filename),'sha256':sha256(filename),'arm_id':arm['arm_id'],'seed':seed})
    immutable_json(plan,{'input_binding':binding(base,branch),'rounds':policy[stage+'_rounds'],
        'seeds':policy[stage+'_seeds'],'trials':entries,'cohort':'shadow','target_results_used':False})
    return entries


def require_trial(config):
    if config.get('cohort')!='shadow' or config.get('defense')!='none' or config.get('defense_kwargs'):
        raise ValueError('Model LR tuning must train undefended shadow donors only')
    branch=config['training_protocol'];policy=policy_for(config)
    if branch not in {'site_fedavg','donor_matched'} or config['local_training_unit']!=('site' if branch=='site_fedavg' else 'donor'):
        raise ValueError('Model tuning optimization protocol changed')
    plan=json.loads(Path(config['model_tuning_plan']).read_text());filename=Path(config['model_tuning_config_file'])
    matches=[r for r in plan['trials'] if r['config']==str(filename)]
    if (plan['input_binding']!=binding(config,branch) or len(matches)!=1
            or sha256(filename)!=matches[0]['sha256'] or json.loads(filename.read_text())!=config):
        raise ValueError('Model LR tuning trial differs from its frozen plan')
    stage=config['model_tuning_stage']
    arms={r['arm_id']:r for r in candidates(policy,config['model_search_reference_learning_rate'])}
    arm=arms.get(config['model_tuning_arm_id'])
    if (not arm or config['learning_rate']!=arm['learning_rate'] or config['seed'] not in policy[stage+'_seeds']
            or plan['seeds']!=policy[stage+'_seeds'] or config['rounds']!=policy[stage+'_rounds']
            or plan['rounds']!=config['rounds']):raise ValueError('Model LR tuning parameter, seed or budget changed')
    if (sha256(config['manifest'])!=sha256(config['native_source_manifest'])
            or sha256(config['query_manifest'])!=config['tuning_source_query_sha256']):
        raise ValueError('Model LR tuning must retain full frozen roles and queries')


def record_numerical_failure(config,message):
    require_trial(config)
    immutable_json(Path(config['output'])/'MODEL_NUMERICAL_FAILURE.json',{
        'status':'invalid_training_numerical_failure','exception_type':'FloatingPointError','message':message,
        'input_binding':binding(config,config['training_protocol']),'config_sha256':sha256(config['model_tuning_config_file']),
        'seed':config['seed'],'arm_id':config['model_tuning_arm_id'],'cohort':'shadow','successful_completion_claimed':False})


def numerical_failure(config):
    from .protocol import fingerprint
    run=Path(config['output']);marker=run/'MODEL_NUMERICAL_FAILURE.json'
    if not marker.exists():return None
    saved=json.loads(marker.read_text());actual=json.loads((run/'run_config.json').read_text())
    if ((run/'completion.json').exists() or saved['exception_type']!='FloatingPointError'
            or saved['input_binding']!=binding(config,config['training_protocol'])
            or saved['config_sha256']!=sha256(config['model_tuning_config_file'])
            or actual.get('cohort')!='shadow' or fingerprint(actual)!=fingerprint(config)):
        raise ValueError('Invalid or stale model-tuning numerical-failure record')
    return {**saved,'failure_marker':str(marker),'failure_sha256':sha256(marker)}


def run_trial(entry,policy):
    from .protocol import fingerprint
    from .utility import export_embeddings,evaluate_embeddings,bootstrap_embeddings
    from .dp_tuning import verify_hashes
    filename=Path(entry['config']);config=json.loads(filename.read_text());run=Path(config['output'])
    if sha256(filename)!=entry['sha256']:raise ValueError('Frozen model LR config changed')
    require_trial(config);failure=numerical_failure(config)
    if failure:return failure
    if not (run/'completion.json').is_file():
        env={**os.environ,'PYTHONPATH':str(Path(__file__).resolve().parents[2])+
             (os.pathsep+os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')}
        try:subprocess.run([sys.executable,'-m','fedgfm_privacy.core.cli','train',
                            '--config',str(filename),'--cohort','shadow'],check=True,env=env)
        except subprocess.CalledProcessError:
            failure=numerical_failure(config)
            if failure is None:raise
            return failure
    actual=json.loads((run/'run_config.json').read_text())
    if (actual.get('cohort')!='shadow' or fingerprint(actual)!=fingerprint(config)
            or json.loads((run/'completion.json').read_text()).get('status')!='complete'):
        raise ValueError('Completed model-tuning run mismatch')
    scores=read_records(run/'attack_scores.csv')
    members={r['donor_id']:int(r['observed_member']) for r in read_records(run/'actual_donor_membership.csv')}
    if not scores or any(r['cohort']!='shadow' or r['split'] not in {'shadow_train','shadow_holdout'}
                         or int(r['member'])!=members.get(r['donor_id']) for r in scores):
        raise ValueError('Model tuning has target scores or inconsistent actual exposures')
    checkpoint=run/f'checkpoint_{config["rounds"]:04d}.pt';assessment=run/'model_tuning_assessment'
    family='GSFM' if config['adapter']=='gsfm' else 'GEFM'
    inputs={'config_sha256':sha256(run/'run_config.json'),'checkpoint_sha256':sha256(checkpoint),
        'scores_sha256':sha256(run/'attack_scores.csv'),'policy_sha256':config['expected_model_search_policy_sha256'],
        'utility_sha256':config['expected_utility_manifest_sha256'][family]}
    marker=assessment/'RESULT.json'
    if marker.exists():
        result=json.loads(marker.read_text())
        if result['inputs']!=inputs:raise ValueError('Cached model LR assessment has different inputs')
        verify_hashes(result['artifact_sha256']);return result
    exported=export_embeddings(config,checkpoint,read_records(config['utility_manifests'][family]),
        assessment/'validation_utility',split='validation')
    metrics=evaluate_embeddings(exported);draws=assessment/'validation_utility_draws.json'
    write_json(draws,bootstrap_embeddings(exported,repeats=policy[config['model_tuning_stage']+'_bootstrap_repeats'],seed=policy['bootstrap_seed']))
    metrics['utility_draws_path']=str(draws.resolve());write_json(assessment/'validation_utility_metrics.json',metrics)
    result={'inputs':inputs,'arm_id':config['model_tuning_arm_id'],'seed':config['seed'],'cohort':'shadow',
        'utility':metrics,'target_results_test_utility_or_attack_metrics_used':False,
        'artifact_sha256':{str(p):sha256(p) for p in [draws,assessment/'validation_utility_metrics.json',
            assessment/'validation_utility/utility_config.json']}}
    write_json(marker,result);return result


def search(paths,model_configs,*,branches=None):
    from .ordered_gates import require_utility
    from .native_preflight import require_native_preflight
    from .review_workflow import export_pretrained
    from .dp_tuning import summarize,rank
    rows=[]
    for filename in model_configs:
        base=json.loads(Path(filename).read_text());policy=policy_for(base)
        require_utility(base);require_native_preflight(base)
        if policy['refit_rounds']!=paths['rounds'] or policy['refit_rounds']<50:
            raise ValueError('Model LR refit must match final production rounds')
        seeds=policy['screen_seeds']+policy['refit_seeds'];other=list(paths['seeds'])
        for key in ('defense_search_policy_file','dp_search_policy_file'):
            if base.get(key):
                saved=json.loads(Path(base[key]).read_text());other+=saved['screen_seeds']+saved['refit_seeds']
        if len(set(seeds))!=len(seeds) or set(seeds)&set(other):raise ValueError('Model tuning needs separate auxiliary seeds')
        root=Path(base['model_tuning_root'])
        originals=original_entries([base],seeds,root/'pretrained_configs',cohort='shadow')
        export_pretrained(originals,root/'pretrained_only',repeats=policy['screen_bootstrap_repeats'],cohort='shadow')
        selected_branches=(['site_fedavg']+(['donor_matched'] if paths['review_models']==['all'] or base['backbone'] in paths['review_models'] else [])) if branches is None else list(branches)
        if not selected_branches or len(set(selected_branches))!=len(selected_branches) or set(selected_branches)-{'site_fedavg','donor_matched'}:
            raise ValueError('Choose distinct site_fedavg/donor_matched LR branches')
        for branch in selected_branches:
            directory=selection_path(base,branch).parent
            if not selection_path(base,branch).is_file():
                immutable_json(directory/'INPUTS.json',{'input_binding':binding(base,branch),
                    'auxiliary_donors':{r['donor_id']:r['split'] for r in read_records(base['manifest'])
                        if r['split'] in {'shadow_train','shadow_holdout'}},'target_results_or_test_used':False})
                arms=candidates(policy,base['model_search_reference_learning_rate'])
                entries=write_stage_plan(base,branch,arms,policy,directory,'screen')
                screen=summarize(entries,arms,policy,directory,'screen',trial_runner=run_trial,assessment_name='model_tuning_assessment')
                selected={r['arm_id'] for r in rank(screen)[:policy['finalist_count']]}
                finalists=[r for r in arms if r['arm_id'] in selected]
                entries=write_stage_plan(base,branch,finalists,policy,directory,'refit')
                refit=summarize(entries,finalists,policy,directory,'refit',trial_runner=run_trial,assessment_name='model_tuning_assessment')
                winner=rank(refit)[0];settings=next(r for r in arms if r['arm_id']==winner['arm_id'])
                files=[directory/name for name in ('INPUTS.json','screen_PLAN.json','screen_SUMMARY.json','refit_PLAN.json','refit_SUMMARY.json')]
                immutable_json(selection_path(base,branch),{'status':'selected_on_shadow_validation_only',
                    'input_binding':binding(base,branch),'settings':settings,'winner':winner,
                    'evidence_sha256':{str(p):sha256(p) for p in files},'target_results_or_test_used':False,
                    'global_optimality_claimed':False})
            selected=require_selection(base,branch)
            rows.append({'backbone':base['backbone'],'training_protocol':branch,**selected['settings'],
                'mean_validation_utility':selected['winner']['mean_validation_utility'],
                'selection_file':str(selection_path(base,branch)),'selection_sha256':sha256(selection_path(base,branch))})
    write_records(Path(paths['work_root'])/'model_tuning/SELECTED_MODEL_PARAMETERS.csv',rows)
    return rows
