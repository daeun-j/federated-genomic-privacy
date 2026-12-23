"""Auxiliary-only defense search, locked before target training or test utility."""
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from ..defenses import targeted_defense_defaults
from .io import read_records,write_records,write_json,sha256
from .statistics import donor_scores,resample_clusters,_point,membership_metrics


def stable(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def immutable_json(path,value):
    path=Path(path)
    if path.exists() and json.loads(path.read_text())!=value:
        raise ValueError('Frozen tuning inputs changed; use a new work root: '+str(path))
    write_json(path,value)


def candidate_settings(policy):
    from scipy.stats import qmc
    supported_order=['worst_TPR5_ci_high','worst_AUROC_ci_high','negative_mean_validation_utility','arm_id']
    if (policy.get('schema')!='auxiliary-defense-search-v1' or policy.get('selection_order')!=supported_order
            or policy.get('privacy_data')!='shadow_train_and_shadow_holdout_only'
            or policy.get('utility_data')!='independent_utility_fit_and_validation_only'
            or policy.get('target_labels_or_scores_used') is not False or policy.get('test_utility_used') is not False):
        raise ValueError('Unsupported or leakage-prone defense search policy')
    if policy.get('utility_constraint')!='paired_validation_utility_delta_95pct_lower_bound_ge_minus_limit':
        raise ValueError('Unsupported utility constraint')
    space=policy['leakage_filter_space'];names=sorted(space)
    defaults=targeted_defense_defaults('leakage_filter')
    if set(space)-set(defaults):raise ValueError('Unknown LeakageFilter search parameter')
    values=[defaults];seen={stable(defaults)}
    sampler=qmc.LatinHypercube(d=len(names),seed=policy['design_seed'])
    for point in sampler.random(policy['leakage_filter_candidates']-1):
        setting={**defaults,**{name:space[name][min(int(x*len(space[name])),len(space[name])-1)]
                              for name,x in zip(names,point)}}
        if stable(setting) in seen:raise ValueError('Duplicate discrete search candidate; revise design before target access')
        seen.add(stable(setting));values.append(setting)
    result=[{'arm_id':'none','defense':'none','parameters':{}}]
    result.extend({'arm_id':f'lf_{i:02d}','defense':'leakage_filter','parameters':v} for i,v in enumerate(values))
    result.extend({'arm_id':f'as_{i:02d}','defense':'advsmooth','parameters':{'kappa':v}}
                  for i,v in enumerate(policy['advsmooth_kappa']))
    return result


def design_report(paths,policy):
    arms=candidate_settings(policy);n_models=len(paths['models'])
    representatives=n_models if paths['review_models']==['all'] else len(paths['review_models'])
    protocols=n_models+representatives
    screen=len(arms)*len(policy['screen_seeds'])*protocols
    finalists=1+sum(min(policy['finalist_count_per_defense'],sum(r['defense']==method for r in arms))
                    for method in ('leakage_filter','advsmooth'))
    refit=finalists*len(policy['refit_seeds'])*protocols
    final_runs=(2*n_models*len(paths['main_defenses'])*len(paths['seeds'])
        +2*representatives*len(paths['main_defenses'])*len(paths['size_fractions'])*len(paths['seeds'])
        +2*representatives*(len(paths['main_defenses'])+len(paths['accounted_dp_defenses'])*len(paths['epsilons']))*len(paths['seeds']))
    return {'status':'search_design_only_no_models_executed','candidates':arms,
        'backbone_protocol_combinations':protocols,'screen_runs':screen,'maximum_refit_runs':refit,
        'maximum_tuning_runs':screen+refit,'final_target_shadow_runs':final_runs,
        'maximum_all_training_runs':screen+refit+final_runs,
        'target_or_test_used_for_selection':False,'no_feasible_candidate_blocks_target_training':True}


def tuning_binding(config,branch):
    if config.get('model_search_required'):
        from .model_tuning import selected_base
        config=selected_base(config,branch)
    from .native_preflight import native_binding
    family='GSFM' if config['adapter']=='gsfm' else 'GEFM'
    return stable({'native_binding':native_binding(config),'branch':branch,
        'native_preflight_sha256':sha256(config['native_preflight_file']),
        'source_sha256':sha256(config.get('native_source_manifest',config['manifest'])),
        'full_query_sha256':config['tuning_source_query_sha256'],
        'utility_sha256':config['expected_utility_manifest_sha256'][family],
        'parameter_ledger_sha256':config['expected_defense_parameter_ledger_sha256'],
        'policy_sha256':config['expected_defense_search_policy_sha256'],
        'learning_rate':config.get('learning_rate',1e-4),'weight_decay':config.get('weight_decay',.01),
        'local_epochs':config.get('local_epochs',1),'batch_size':config.get('batch_size',1),
        'query_seed':config.get('query_seed',1729),'rounds':config['planned_training_rounds'],
        'public_normalizer':config.get('public_normalizer') if branch=='donor_matched' else None,
        'model_selection_sha256':config.get('expected_model_selection_sha256')})


def selection_path(config,branch):
    return Path(config['defense_tuning_root'])/config['backbone']/branch/'SELECTION.json'


def require_selection(config,branch):
    path=selection_path(config,branch)
    if not path.is_file():raise ValueError('Complete auxiliary defense tuning before target experiments: '+str(path))
    result=json.loads(path.read_text())
    if result.get('status')!='selected_on_auxiliary_only' or result.get('input_binding')!=tuning_binding(config,branch):
        raise ValueError('Defense tuning selection is failed, stale or bound to different data/model/protocol')
    for name,digest in result['evidence_sha256'].items():
        if sha256(name)!=digest:raise ValueError('Tuning evidence changed after selection: '+name)
    if not {'leakage_filter','advsmooth'}<=set(result['settings']):raise ValueError('Both targeted defenses need a feasible selection')
    policy=json.loads(Path(config['defense_search_policy_file']).read_text())
    if (sha256(config['defense_search_policy_file'])!=config['expected_defense_search_policy_sha256']
            or result['policy_sha256']!=config['expected_defense_search_policy_sha256']):
        raise ValueError('Defense tuning policy changed after selection')
    refit=json.loads((path.parent/'refit_SUMMARY.json').read_text())['candidates']
    family='GSFM' if config['adapter']=='gsfm' else 'GEFM'
    winners={m:rank_candidates(refit,m,policy['max_validation_utility_drop'][family])[0]
             for m in ('leakage_filter','advsmooth')}
    if result['winners']!=winners or result['settings']!={m:r['parameters'] for m,r in winners.items()}:
        raise ValueError('Selected parameters do not match the frozen auxiliary ranking')
    return result


def apply_selection(config,method,branch):
    result=require_selection(config,branch);path=selection_path(config,branch)
    config.update(defense_selection_file=str(path),expected_defense_selection_sha256=sha256(path))
    return copy.deepcopy(result['settings'].get(method,{}))


def require_trial(config):
    if config.get('cohort')!='shadow':raise ValueError('Tuning runs must never optimize target donors')
    plan=Path(config['defense_tuning_plan']);saved=json.loads(plan.read_text())
    if saved['input_binding']!=tuning_binding(config,config['training_protocol']):raise ValueError('Tuning trial input mismatch')
    filename=Path(config['tuning_config_file'])
    match=[r for r in saved['trials'] if r['config']==str(filename)]
    if len(match)!=1 or sha256(filename)!=match[0]['sha256'] or json.loads(filename.read_text())!=config:
        raise ValueError('Tuning trial differs from its frozen auxiliary plan')
    if config['seed'] not in saved['seeds'] or config['rounds']!=saved['rounds']:
        raise ValueError('Tuning seed or budget changed')
    policy=json.loads(Path(config['defense_search_policy_file']).read_text())
    stage=config['tuning_stage']
    if saved['rounds']!=policy[stage+'_rounds'] or saved['seeds']!=policy[stage+'_seeds']:
        raise ValueError('Tuning plan changed the predeclared search budget')
    arms={r['arm_id']:r for r in candidate_settings(policy)}
    arm=arms.get(config['tuning_arm_id'])
    if not arm or config['defense']!=arm['defense'] or config['defense_kwargs']!=arm['parameters']:
        raise ValueError('Tuning trial is outside the predeclared candidate set')
    if (sha256(config['manifest'])!=sha256(config['native_source_manifest'])
            or sha256(config['query_manifest'])!=config['tuning_source_query_sha256']):
        raise ValueError('Tuning must use the full frozen source roles and query budget')


def crossfit_scores(rows,*,folds=5,seed=1729):
    """Fit attacker preprocessing on other donors/pools, never the predicted fold."""
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    if not rows or any(r.get('cohort')!='shadow' or r.get('split') not in {'shadow_train','shadow_holdout'} for r in rows):
        raise ValueError('Tuning privacy may use only actual shadow donors, never target records')
    endpoint=max(int(r['round']) for r in rows)
    selected=donor_scores([r for r in rows if int(r['round'])==endpoint and r['attack'] in {'GA','GD','RA'}])
    by_seed=defaultdict(lambda:defaultdict(dict))
    for row in selected:
        key=str(row['seed']);person=row['donor_id']
        if row['attack'] in by_seed[key][person]:raise ValueError('Repeated tuning donor/channel')
        by_seed[key][person][row['attack']]=row
    predictions=[];audit=[]
    for model_seed,people in sorted(by_seed.items()):
        donors=sorted(people);meta=[next(iter(people[d].values())) for d in donors]
        if any(set(people[d])!={'GA','GD','RA'} for d in donors):raise ValueError('Missing tuning channel; do not impute')
        labels=np.asarray([int(r['member']) for r in meta]);groups=np.asarray([
            r.get('physical_batch_id') or r['donor_id'] for r in meta])
        if len(set(groups))<folds:raise ValueError('Too few independent auxiliary donor/pool groups for cross-fitting')
        splits=list(StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=seed).split(donors,labels,groups))
        for fold,(fit,test) in enumerate(splits):
            if set(groups[fit])&set(groups[test]) or set(labels[fit])!={0,1} or set(labels[test])!={0,1}:
                raise ValueError('Auxiliary cross-fit fold lacks membership classes or leaks a shared pool')
            audit.append({'seed':model_seed,'fold':fold,'fit_donors':[donors[i] for i in fit],
                'evaluation_donors':[donors[i] for i in test],
                'fit_groups':sorted(set(groups[fit])),'evaluation_groups':sorted(set(groups[test])),
                'target_labels_used':False})
        for channels in [('GA',),('GD',),('RA',),('GA','GD','RA')]:
            x=np.asarray([[float(people[d][a]['score']) for a in channels] for d in donors])
            probabilities=np.empty(len(donors))
            for fit,test in splits:
                model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',
                    max_iter=2000,random_state=seed))
                model.fit(x[fit],labels[fit]);probabilities[test]=model.predict_proba(x[test])[:,1]
            predictions.extend({**r,'candidate_id':'donor:'+donor,'score':float(value),
                'attack':'tuning_OOF_server_LR_'+'_'.join(channels),
                'interpretation':'auxiliary_OOF_selection_score_not_target_evidence'}
                for r,donor,value in zip(meta,donors,probabilities))
    return predictions,audit


def privacy_summary(rows,*,repeats,seed=1729):
    def worst(sample):
        groups=defaultdict(list)
        for row in sample:groups[row['attack']].append(row)
        values=[_point(v) for v in groups.values()]
        return {name:max(v[name] for v in values) for name in ('auroc','tpr_at_5pct_fpr','tpr_at_1pct_fpr')}
    point=worst(rows);rng=np.random.default_rng(seed)
    draws=[worst(resample_clusters(rows,rng)) for _ in range(repeats)]
    return {**point,**{f'{name}_ci_high':float(np.quantile([r[name] for r in draws],.975)) for name in point},
        'n_auxiliary_members':len({r['donor_id'] for r in rows if int(r['member'])}),
        'n_auxiliary_nonmembers':len({r['donor_id'] for r in rows if not int(r['member'])}),
        'selection_CI_is_not_unbiased_target_performance':True}


def utility_delta(trials,baseline,*,repeats,seed=1729):
    if set(trials)!=set(baseline):raise ValueError('Tuning baseline and candidate seed coverage differs')
    pairs=[]
    for key in sorted(trials):
        a,b=baseline[key],trials[key]
        if a['utility_input_sha256']!=b['utility_input_sha256']:raise ValueError('Tuning utility cohort changed')
        pairs.append((float(a['utility']),float(b['utility']),
            np.asarray(json.loads(Path(a['utility_draws_path']).read_text())),
            np.asarray(json.loads(Path(b['utility_draws_path']).read_text()))))
    n={len(x) for _,_,a,b in pairs for x in (a,b)}
    if len(n)!=1 or next(iter(n))<repeats:raise ValueError('Missing synchronized validation utility draws')
    rng=np.random.default_rng(seed);draws=[]
    for _ in range(repeats):
        index=int(rng.integers(0,next(iter(n))));chosen=rng.integers(0,len(pairs),len(pairs))
        draws.append(float(np.mean([pairs[i][3][index]-pairs[i][2][index] for i in chosen])))
    return {'mean_validation_utility':float(np.mean([v[1] for v in pairs])),
        'validation_utility_delta':float(np.mean([b-a for a,b,_,_ in pairs])),
        'validation_utility_delta_ci_low':float(np.quantile(draws,.025)),
        'validation_utility_delta_ci_high':float(np.quantile(draws,.975))}


def rank_candidates(summaries,method,limit):
    eligible=[r for r in summaries if r['defense']==method
              and r['validation_utility_delta_ci_low']>=-limit]
    if not eligible:raise ValueError('No feasible '+method+' in the auxiliary search; no default fallback or target-based rescue')
    return sorted(eligible,key=lambda r:(r['tpr_at_5pct_fpr_ci_high'],r['auroc_ci_high'],
                                         -r['mean_validation_utility'],r['arm_id']))


def original_entries(configs,seeds,output,*,cohort='target'):
    """Original controls do not depend on a defense winner or a target run plan."""
    result=[];output=Path(output)
    for base in configs:
        for seed in seeds:
            config={**base,'seed':int(seed),'defense':'none','defense_kwargs':{},'cohort':cohort,
                'query_seed':base.get('query_seed',1729),
                'experiment_id':'original_pretrained_control','rounds':base['planned_training_rounds']}
            filename=output/base['backbone']/f'seed_{seed}.json'
            immutable_json(filename,config);result.append({'config':str(filename)})
    return result


def write_stage_plan(base,branch,arms,policy,directory,stage):
    directory=Path(directory);plan=directory/(stage+'_PLAN.json')
    budget=policy[stage+'_rounds'];seeds=policy[stage+'_seeds'];entries=[]
    for arm in arms:
        for seed in seeds:
            filename=directory/'configs'/f'{stage}_{arm["arm_id"]}_s{seed}.json'
            config=copy.deepcopy(base)
            config.update(defense=arm['defense'],defense_kwargs=arm['parameters'],seed=int(seed),
                rounds=budget,evaluate_rounds=[budget],cohort='shadow',local_epochs=1,
                learning_rate=base.get('learning_rate',1e-4),weight_decay=base.get('weight_decay',.01),
                batch_size=base.get('batch_size',1),query_seed=base.get('query_seed',1729),
                local_training_unit='site' if branch=='site_fedavg' else 'donor',training_protocol=branch,
                training_donor_fraction=1.,save_client_uploads=True,defense_tuning_trial=True,
                tuning_arm_id=arm['arm_id'],tuning_stage=stage,tuning_config_file=str(filename),
                defense_tuning_plan=str(plan),utility_all_checkpoints=False,round_adaptive_curves=False,
                experiment_id=f'tuning_{stage}_{branch}_{arm["arm_id"]}',
                pretrained_control_root=str(Path(base['defense_tuning_root'])/'pretrained_only'),
                output=str(directory/'runs'/f'{stage}_{arm["arm_id"]}_s{seed}'))
            if branch=='site_fedavg':config.pop('public_normalizer',None);config.pop('dp',None)
            immutable_json(filename,config)
            entries.append({'config':str(filename),'sha256':sha256(filename),'arm_id':arm['arm_id'],
                            'defense':arm['defense'],'seed':seed})
    immutable_json(plan,{'stage':stage,'input_binding':tuning_binding(base,branch),
        'rounds':budget,'seeds':seeds,'trials':entries,'cohort':'shadow','target_results_used':False})
    return entries


def run_trial(entry,policy):
    import os
    import subprocess
    import sys
    from .protocol import fingerprint
    from .utility import export_embeddings,evaluate_embeddings,bootstrap_embeddings
    filename=Path(entry['config']);config=json.loads(filename.read_text());run=Path(config['output'])
    if sha256(filename)!=entry['sha256']:raise ValueError('Frozen tuning config changed')
    require_trial(config)
    if not (run/'completion.json').is_file():
        env={**os.environ,'PYTHONPATH':str(Path(__file__).resolve().parents[2])+
             (os.pathsep+os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')}
        subprocess.run([sys.executable,'-m','fedgfm_privacy.core.cli','train',
            '--config',str(filename),'--cohort','shadow'],check=True,env=env)
    saved=json.loads((run/'run_config.json').read_text())
    if fingerprint(saved)!=fingerprint(config) or saved.get('cohort')!='shadow':raise ValueError('Completed tuning run mismatch')
    completion=json.loads((run/'completion.json').read_text())
    if completion.get('status')!='complete':raise ValueError('Tuning run did not complete')
    scores=read_records(run/'attack_scores.csv')
    actual={r['donor_id']:int(r['observed_member']) for r in read_records(run/'actual_donor_membership.csv')}
    if any(actual.get(r['donor_id'])!=int(r['member']) for r in scores):raise ValueError('Tuning scores disagree with actual donor exposures')
    repeats=policy[config['tuning_stage']+'_bootstrap_repeats']
    family='GSFM' if config['adapter']=='gsfm' else 'GEFM'
    checkpoint=run/f'checkpoint_{config["rounds"]:04d}.pt';analysis=run/'tuning_assessment'
    inputs={'run_config_sha256':sha256(run/'run_config.json'),'score_sha256':sha256(run/'attack_scores.csv'),
        'checkpoint_sha256':sha256(checkpoint),'policy_sha256':config['expected_defense_search_policy_sha256'],
        'utility_manifest_sha256':config['expected_utility_manifest_sha256'][family]}
    result_file=analysis/'RESULT.json'
    if result_file.exists():
        result=json.loads(result_file.read_text())
        if result['inputs']!=inputs or any(sha256(p)!=v for p,v in result['artifact_sha256'].items()):
            raise ValueError('Cached auxiliary assessment changed; do not reuse stale tuning metrics')
        return result
    oof,folds=crossfit_scores(scores,folds=policy['crossfit_folds'],seed=policy['crossfit_seed'])
    write_records(analysis/'OOF_scores.csv',oof);write_json(analysis/'OOF_folds.json',folds)
    operating=defaultdict(list)
    for row in oof:operating[str(row['seed']),row['attack']].append(row)
    write_records(analysis/'OOF_operating_points.csv',[
        {'seed':key[0],'attack':key[1],**membership_metrics([int(r['member']) for r in group],
            [float(r['score']) for r in group],fpr=.05)} for key,group in sorted(operating.items())])
    from .analysis import roc_source
    write_records(analysis/'OOF_ROC.csv',roc_source([{**r,'site':'ALL_auxiliary_mixture'} for r in oof]))
    exported=export_embeddings(config,checkpoint,read_records(config['utility_manifests'][family]),
        analysis/'validation_utility',split='validation')
    metrics=evaluate_embeddings(exported)
    draws_path=analysis/'validation_utility_draws.json'
    write_json(draws_path,bootstrap_embeddings(exported,repeats=repeats,seed=policy['design_seed']))
    metrics['utility_draws_path']=str(draws_path.resolve())
    write_json(analysis/'validation_utility_metrics.json',metrics)
    result={'inputs':inputs,'cohort':'shadow','rounds':config['rounds'],'seed':config['seed'],
        'arm_id':config['tuning_arm_id'],'defense':config['defense'],'parameters':config['defense_kwargs'],
        'OOF_scores_path':str(analysis/'OOF_scores.csv'),'utility':metrics,
        'target_results_or_test_utility_used':False,
        'artifact_sha256':{str(p):sha256(p) for p in [analysis/'OOF_scores.csv',analysis/'OOF_folds.json',
            analysis/'OOF_operating_points.csv',analysis/'OOF_ROC.csv',
            draws_path,analysis/'validation_utility_metrics.json',analysis/'validation_utility/utility_config.json']}}
    write_json(result_file,result)
    return result


def summarize(entries,policy,directory,stage):
    by_arm=defaultdict(list);markers={}
    for entry in entries:
        result=run_trial(entry,policy);by_arm[result['arm_id']].append(result)
        config=json.loads(Path(entry['config']).read_text())
        marker=Path(config['output'])/'tuning_assessment/RESULT.json'
        markers[str(marker)]=sha256(marker)
    baseline={str(r['seed']):r['utility'] for r in by_arm['none']}
    summaries=[];repeats=policy[stage+'_bootstrap_repeats']
    for arm,results in sorted(by_arm.items()):
        if {r['seed'] for r in results}!=set(policy[stage+'_seeds']):raise ValueError('Incomplete auxiliary seed coverage')
        scores=[row for r in results for row in read_records(r['OOF_scores_path'])]
        summary={'arm_id':arm,'defense':results[0]['defense'],'parameters':results[0]['parameters'],
            **privacy_summary(scores,repeats=repeats),
            **utility_delta({str(r['seed']):r['utility'] for r in results},baseline,repeats=repeats)}
        summaries.append(summary)
    path=Path(directory)/(stage+'_SUMMARY.json')
    immutable_json(path,{'stage':stage,'candidates':summaries,'assessment_sha256':markers,
        'test_utility_or_target_results_used':False})
    write_records(path.with_suffix('.csv'),[{**{k:v for k,v in r.items() if k!='parameters'},
        'parameters_json':json.dumps(r['parameters'],sort_keys=True)} for r in summaries])
    return summaries


def freeze_selection(base,branch,screen,refit,policy,directory):
    directory=Path(directory);family='GSFM' if base['adapter']=='gsfm' else 'GEFM'
    limit=policy['max_validation_utility_drop'][family]
    winners={method:rank_candidates(refit,method,limit)[0] for method in ('leakage_filter','advsmooth')}
    paths=[directory/name for name in ('INPUTS.json','screen_PLAN.json','screen_SUMMARY.json','refit_PLAN.json','refit_SUMMARY.json')]
    result={'status':'selected_on_auxiliary_only','input_binding':tuning_binding(base,branch),
        'backbone':base['backbone'],'family':family,'training_protocol':branch,
        'settings':{method:r['parameters'] for method,r in winners.items()},'winners':winners,
        'policy_sha256':base['expected_defense_search_policy_sha256'],
        'evidence_sha256':{str(p):sha256(p) for p in paths},
        'screen_candidates':len(screen),'refit_candidates':len(refit),
        'selection_data':'actual shadow donors plus independent utility fit/validation; no target/test scoring',
        'final_target_seed_count_not_used_for_selection':True,'global_optimality_claimed':False,
        'small_shadow_negative_tail_must_be_reported':True}
    immutable_json(directory/'SELECTION.json',result)
    rows=[]
    for method,winner in winners.items():
        for name,value in winner['parameters'].items():
            rows.append({'backbone':base['backbone'],'training_protocol':branch,'defense':method,
                'parameter':name,'selected_value_json':json.dumps(value),'selected_arm_id':winner['arm_id'],
                'origin':'auxiliary_search' if name in (policy['leakage_filter_space'] if method=='leakage_filter' else {'kappa'})
                    else 'fixed_numerical_setting_not_searched',
                'target_data_used':False,'test_utility_used':False,'selection_manifest_sha256':sha256(directory/'SELECTION.json')})
    write_records(directory/'selected_parameters.csv',rows)
    return result


def search(paths,model_configs):
    from .ordered_gates import require_utility
    from .native_preflight import require_native_preflight
    from .review_workflow import export_pretrained
    policy_file=Path(paths['work_root'])/'provenance/defense_search_policy.json'
    policy=json.loads(policy_file.read_text())
    if policy['refit_rounds']!=paths['rounds'] or policy['refit_rounds']<200:
        raise ValueError('Full-budget tuning must match the final production training budget')
    auxiliary_seeds=policy['screen_seeds']+policy['refit_seeds']
    if set(auxiliary_seeds)&set(paths['seeds']) or len(auxiliary_seeds)!=len(set(auxiliary_seeds)):
        raise ValueError('Use distinct tuning seeds, separate from final evaluation seeds')
    arms=candidate_settings(policy);root=Path(paths['work_root'])/'tuning'
    for filename in model_configs:
        base=json.loads(Path(filename).read_text());require_utility(base);require_native_preflight(base)
        if sha256(policy_file)!=base['expected_defense_search_policy_sha256']:raise ValueError('Tuning policy changed')
        entries=original_entries([base],auxiliary_seeds,root/'pretrained_configs',cohort='shadow')
        export_pretrained(entries,root/'pretrained_only',repeats=policy['screen_bootstrap_repeats'],cohort='shadow')
        branches=['site_fedavg']+(['donor_matched'] if base['backbone'] in paths['review_models'] or paths['review_models']==['all'] else [])
        for branch in branches:
            branch_base=base
            if base.get('model_search_required'):
                from .model_tuning import selected_base
                branch_base=selected_base(base,branch)
            directory=root/base['backbone']/branch
            if (directory/'SELECTION.json').is_file():require_selection(branch_base,branch);continue
            family='GSFM' if base['adapter']=='gsfm' else 'GEFM'
            source=read_records(base['manifest']);aux={r['donor_id']:r['split'] for r in source
                if r['split'] in {'shadow_train','shadow_holdout'}}
            immutable_json(directory/'INPUTS.json',{'input_binding':tuning_binding(base,branch),
                'policy_sha256':sha256(policy_file),'auxiliary_donor_roles':aux,
                'privacy_donors_are_target_disjoint':True,'utility_split':'validation_only',
                'tuning_scope':'finite_search_not_global_optimality'})
            screen_entries=write_stage_plan(branch_base,branch,arms,policy,directory,'screen')
            screen=summarize(screen_entries,policy,directory,'screen')
            try:
                chosen=[next(r for r in arms if r['arm_id']=='none')]
                for method in ('leakage_filter','advsmooth'):
                    shortlist=rank_candidates(screen,method,policy['max_validation_utility_drop'][family])[:policy['finalist_count_per_defense']]
                    chosen.extend(next(r for r in arms if r['arm_id']==v['arm_id']) for v in shortlist)
                refit_entries=write_stage_plan(branch_base,branch,chosen,policy,directory,'refit')
                refit=summarize(refit_entries,policy,directory,'refit')
                freeze_selection(branch_base,branch,screen,refit,policy,directory)
            except ValueError as exc:
                write_json(directory/'NO_SELECTION.json',{'status':'no_selection_target_training_blocked','reason':str(exc),
                    'automatic_default_fallback':False});raise
    selected=[r for file in sorted(root.glob('*/*/selected_parameters.csv')) for r in read_records(file)]
    write_records(root/'SELECTED_PARAMETERS.csv',selected)
    return selected
