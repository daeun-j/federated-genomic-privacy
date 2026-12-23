"""Donor-level v4 source tables; missing evidence never becomes a success row."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

from .io import read_records,write_records,write_json,sha256
from .statistics import donor_scores,evaluate_groups,membership_metrics,frontier_bootstrap
from .analysis import roc_source,paired_metrics
from .adaptive_attacks import pretrained_delta,adaptive_attack,mixture_rows,round_endpoint_attacks


def evidence(plan_root,output,*,repeats=2000,protected_observations_only=False,external_endpoint_only=False):
    import joblib
    root,output=Path(plan_root),Path(output)
    if output.exists():
        raise FileExistsError('Freeze evidence in a fresh output folder')
    output.mkdir(parents=True)
    registry=[];groups=defaultdict(lambda:defaultdict(list));external_groups=defaultdict(lambda:defaultdict(list));target=[]
    round_curves=set();training_records=[];privacy_records=[]
    for entry in read_records(root/'all_plan.csv'):
        config=json.loads(Path(entry['config']).read_text());run=Path(config['output'])
        if not (run/'completion.json').is_file():
            registry.append({**entry,'evidence_status':'missing_completed_run'})
            continue
        from .protocol import fingerprint
        saved=json.loads((run/'run_config.json').read_text())
        completion=json.loads((run/'completion.json').read_text())
        if (saved.get('study_profile')!='donor_membership_v4' or saved.get('adapter') not in {'gsfm','gefm'}
                or completion.get('status')!='complete'):
            raise ValueError('Synthetic or non-v4 runs cannot be promoted to biological v4 evidence')
        if fingerprint(config)!=saved.get('protocol_fingerprint'):
            raise ValueError('Completed run differs from the frozen v4 plan')
        config=saved
        if config.get('round_adaptive_curves'):round_curves.add(config['protocol_fingerprint'])
        for filename,destination in [('round_metrics.csv',training_records),('privacy_ledger.json',privacy_records)]:
            path=run/filename
            if path.is_file():destination.extend({**entry,'experiment_id':config['experiment_id'],**r}
                for r in (json.loads(path.read_text()) if path.suffix=='.json' else read_records(path)))
        if not (run/'actual_donor_membership.csv').is_file():
            raise ValueError('Completed v4 run lacks its actual donor exposure audit')
        actual={r['donor_id']:int(r['observed_member']) for r in read_records(run/'actual_donor_membership.csv')}
        values=read_records(run/'attack_scores.csv')
        if not values or any(actual.get(r['donor_id'])!=int(r['member']) for r in values):
            raise ValueError('Score labels disagree with actual FL exposure')
        if any(r.get('protocol_fingerprint')!=config['protocol_fingerprint'] or r.get('cohort')!=entry['cohort']
               or str(r['seed'])!=str(config['seed']) for r in values):
            raise ValueError('Score seed/cohort/protocol differs from its actual completed run')
        values=[r for r in values if r.get('control','original')=='original']
        if protected_observations_only and config['defense']=='donor_cdp':
            # Central DP does not protect raw client uploads from the aggregator.
            # Do not label its internal GA channel as protected-observer evidence.
            values=[r for r in values if r['attack']!='GA']
        if (run/'external_observer/protocol.json').is_file():
            from .external_observer import join_evaluation
            external=join_evaluation(run/'external_observer',values,public_bundle=run/'public_release')
            external.extend(pretrained_delta(external))
            external_groups[config['protocol_fingerprint']][entry['cohort']].extend(external)
        values.extend(pretrained_delta(values))
        # Raw roundwise curves and multi-round attackers are distinct endpoints.
        groups[config['protocol_fingerprint']][entry['cohort']].extend(values)
        if entry['cohort']=='target':
            target.extend(values)
        registry.append({**entry,'evidence_status':'actual_exposure_verified',
            'score_sha256':sha256(run/'attack_scores.csv')})
    adaptive=[];round_adaptive=[];attack_registry=[]
    for identity,cohorts in sorted(groups.items()):
        if not cohorts.get('target') or not cohorts.get('shadow'):
            attack_registry.append({'protocol_fingerprint':identity,'status':'missing_matched_target_or_shadow'})
            continue
        for scope,channels in [('external',{'GD','RA'}),('server',{'GA','GD','RA'})]:
            if protected_observations_only and scope=='server' and cohorts['target'][0]['defense']=='donor_cdp':
                continue
            observed=external_groups.get(identity,{}) if scope=='external' else cohorts
            if not observed.get('target') or not observed.get('shadow'):
                attack_registry.append({'protocol_fingerprint':identity,'scope':scope,
                    'status':'missing_independent_public_release_scores_not_replaced_by_server_scores'})
                continue
            if identity in round_curves:
                for number,values,details,models in round_endpoint_attacks(observed['shadow'],observed['target'],
                        observation=scope,channels=channels):
                    round_adaptive.extend(values);round_adaptive.extend(mixture_rows(values))
                    path=output/'round_attackers'/f'{identity[:16]}_{scope}_r{number:04d}.joblib'
                    path.parent.mkdir(parents=True,exist_ok=True);joblib.dump(models,path)
                    write_json(str(path)+'.json',{'fits':details,'model_file_sha256':sha256(path),
                        'no_future_round_features':True,'fit_protocol_fingerprint':identity})
            for estimator in ('logistic','random_forest'):
                for endpoint_only in ((True,) if scope=='external' and external_endpoint_only else (True,False)):
                    for chosen in [{channel} for channel in sorted(channels)]+[channels]:
                        values,details,models=adaptive_attack(observed['shadow'],observed['target'],
                            observation=scope,estimator=estimator,attacks=chosen,endpoint_only=endpoint_only)
                        adaptive.extend(values)
                        adaptive.extend(mixture_rows(values))
                        name=f'{identity[:16]}_{scope}_{estimator}_{endpoint_only}_'+ '_'.join(sorted(chosen))
                        model_file=output/'attackers'/(name+'.joblib')
                        model_file.parent.mkdir(parents=True,exist_ok=True)
                        joblib.dump(models,model_file)
                        write_json(output/'attackers'/(name+'.json'),{'fits':details,
                            'model_file_sha256':sha256(model_file),'fit_protocol_fingerprint':identity})
                        attack_registry.append({'protocol_fingerprint':identity,'status':'fitted_shadow_only',
                            'scope':scope,'estimator':estimator,'endpoint_only':endpoint_only,
                            'channels':'_'.join(sorted(chosen))})
    write_records(output/'run_evidence_registry.csv',registry)
    write_records(output/'adaptive_registry.csv',attack_registry)
    write_records(output/'raw_target_scores.csv',target)
    write_records(output/'adaptive_scores.csv',adaptive)
    write_records(output/'round_adaptive_scores.csv',round_adaptive)
    write_records(output/'training_rounds.csv',training_records)
    write_records(output/'DP_accounting_rounds.csv',privacy_records)
    channel_contrasts=[];contrast_groups=defaultdict(list)
    contrast_keys=('family','backbone','defense','experiment_id','training_protocol','observation')
    for row in adaptive:
        if row['site']=='ALL_predeclared_mixture':
            contrast_groups[tuple(str(row.get(k,'')) for k in contrast_keys)].append(row)
    for key,records in sorted(contrast_groups.items()):
        channels=('GD','RA') if key[-1]=='external' else ('GA','GD','RA')
        suffix='_'+'_'.join(channels);names={r['attack'] for r in records}
        for combined in sorted(name for name in names if name.endswith(suffix)):
            prefix=combined[:-len(suffix)]
            for channel in channels:
                single=prefix+'_'+channel
                if single not in names:continue
                channel_contrasts.extend({**dict(zip(contrast_keys,key)),
                    'single_channel_attack':single,'combined_attack':combined,
                    'difference_direction':'combined_minus_single','selection_on_target_results':False,**result}
                    for result in paired_metrics(records,{'attack':single},{'attack':combined},repeats=repeats))
    write_records(output/'single_vs_combined_paired_CI.csv',channel_contrasts)
    all_scores=target+adaptive
    if not all_scores:
        write_json(output/'STATUS.json',{'status':'no_completed_biological_runs_no_results_fabricated'})
        return
    write_records(output/'donor_scores.csv',donor_scores(all_scores))
    write_records(output/'donor_AUROC_TPR5_TPR1_CI.csv',evaluate_groups(all_scores,repeats=repeats))
    write_records(output/'roc_source.csv',roc_source(all_scores))
    write_records(output/'round_privacy_raw_CI.csv',evaluate_groups(target,repeats=repeats))
    if round_adaptive:
        write_records(output/'round_privacy_adaptive_endpoint_CI.csv',evaluate_groups(round_adaptive,repeats=repeats))
        write_records(output/'round_privacy_adaptive_ROC.csv',roc_source(round_adaptive))
    op_groups=defaultdict(list)
    keys=('family','backbone','defense','experiment_id','training_protocol','seed','round','attack','site','endpoint_round')
    for row in donor_scores(all_scores):op_groups[tuple(str(row.get(k,'')) for k in keys)].append(row)
    ops=[]
    for key,group in sorted(op_groups.items()):
        value=membership_metrics([int(r['member']) for r in group],[float(r['score']) for r in group],fpr=.05)
        ops.append({**dict(zip(keys,key)),**value,'primary_endpoint':'tpr_at_5pct_fpr',
            'secondary_endpoint':'tpr_at_1pct_fpr','cutoffs_are_retrospective_not_deployment_calibration':True})
    write_records(output/'operating_points_FP_N_achieved_FPR.csv',ops)
    # Paired original-checkpoint contrast is a diagnostic, not proof that the
    # post-finetuning difference is entirely caused by FL or genetic variants.
    paired=[]
    group_by=defaultdict(list)
    for row in target:
        if row['attack']=='RA':
            key=tuple(str(row.get(k,'')) for k in ('family','backbone','defense','experiment_id','training_protocol','site'))
            group_by[key].append(row)
    for key,rows in sorted(group_by.items()):
        endpoint=max(int(r['round']) for r in rows)
        paired.extend({**dict(zip(('family','backbone','defense','experiment_id','training_protocol','site'),key)),**r}
            for r in paired_metrics(rows,{'round':0},{'round':endpoint},repeats=repeats))
    write_records(output/'pretrained_vs_finetuned_paired_CI.csv',paired)
    frontier=[r for r in adaptive if r['site']=='ALL_predeclared_mixture'
        and r['observation']=='external' and '_trajectory_' in r['attack']
        and str(r['experiment_id']).startswith('main_')]
    if frontier:
        for percent in (5,1):
            write_records(output/f'worst_case_TPR{percent}_frontier_CI.csv',
                frontier_bootstrap(frontier,repeats=repeats,fpr=percent/100))
    write_json(output/'STATUS.json',{'status':'actual_completed_subset_analyzed',
        'missing_runs':sum(r['evidence_status']!='actual_exposure_verified' for r in registry),
        'primary_fpr':.05,'secondary_fprs':[.01],'bootstrap_repeats':repeats,
        'external_endpoint_only':external_endpoint_only,
        'frontier_scope':'maximum over observed common external trajectory attackers and backbones, reselected in every bootstrap draw; not an exhaustive adversarial bound',
        'final_scores_do_not_choose_defense_or_attacker_hyperparameters':True,
        'uncertainty_conditioning':'fixed split, source selection, queries and fitted attackers; crossed training seeds/donors, shared pools when observed',
        'pretraining_overlap_absence_or_genetic_causation_proved':False,
        'small_1pct_tail_and_auxiliary_negative_pool_limitations_must_be_reported':True})
