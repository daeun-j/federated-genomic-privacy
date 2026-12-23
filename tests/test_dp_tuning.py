"""DP auxiliary search tests use synthetic fixtures, not manuscript evidence."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from fedgfm_privacy.core import dp_tuning as dp, defense_tuning as lf
from fedgfm_privacy.core.io import write_json, write_records, read_records, sha256

REPO=Path(__file__).resolve().parents[1]


def policies():
    return [json.loads((REPO/'configs'/name).read_text()) for name in ('defense_search.json','dp_search.json')]


def base_config(tmp_path,dp_policy=None,freeze=True):
    from fedgfm_privacy.core.parameter_provenance import export
    lf_policy,default=policies();spec=dp_policy or default
    source=tmp_path/'raw.jsonl';write_records(source,[{'synthetic_fixture_only':True,'donor_id':'aux','split':'shadow_train'}])
    preflight=tmp_path/'preflight.json';write_json(preflight,{'synthetic_fixture_only':True})
    export(tmp_path/'provenance',search_policy=lf_policy,dp_search_policy=spec)
    root=tmp_path/'provenance';ledger=root/'defense_parameter_provenance.json'
    config=dict(adapter='gsfm',backbone='fixture',manifest=str(source),query_manifest=str(source),
        native_source_manifest=str(source),native_preflight_file=str(preflight),checkpoint_path='/not-a-real-model',
        planned_training_rounds=200,rounds=200,seed=42,defense='none',device='cpu',learning_rate=1e-4,batch_size=1,
        expected_utility_manifest_sha256={'GSFM':'synthetic-utility'},defense_search_required=True,
        defense_search_policy_file=str(root/'defense_search_policy.json'),
        expected_defense_search_policy_sha256=sha256(root/'defense_search_policy.json'),
        defense_tuning_root=str(tmp_path/'tuning'),tuning_source_query_sha256=sha256(source),
        ordered_stages_required=True,defense_parameter_ledger=str(ledger),
        expected_defense_parameter_ledger_sha256=sha256(ledger),public_normalizer=64,
        dp={'epsilon':2.,'clip_norm':1.,'delta':1e-5,'adjacency':'add_remove','public_normalizer':64},
        dp_search_required=True,dp_tuning_root=str(tmp_path/'dp_tuning'),
        dp_search_policy_file=str(root/'dp_search_policy.json'),expected_dp_search_policy_sha256=sha256(root/'dp_search_policy.json'),
        dp_search_base_learning_rate=1e-4,dp_search_coarse_epsilons=[1.,4.,16.],dp_search_utility_tolerance=.01)
    if freeze:freeze_lf(config)
    return config


def freeze_lf(config):
    policy=policies()[0];arms=lf.candidate_settings(policy)
    selected=[arms[0],arms[1],next(r for r in arms if r['defense']=='advsmooth')]
    values=[{**r,'mean_validation_utility':.55 if r['defense']=='leakage_filter' else .72,
        'validation_utility_delta_ci_low':-.01,'tpr_at_5pct_fpr_ci_high':.2,'auroc_ci_high':.6} for r in selected]
    for branch in ('site_fedavg','donor_matched'):
        directory=Path(config['defense_tuning_root'])/config['backbone']/branch
        for name in ('INPUTS.json','screen_PLAN.json','refit_PLAN.json'):write_json(directory/name,{'synthetic_fixture_only':True})
        for name in ('screen_SUMMARY.json','refit_SUMMARY.json'):write_json(directory/name,{'candidates':values})
        lf.freeze_selection(config,branch,values,values,policy,directory)


def fake_evaluate(base,mode,epsilon,policy,root):
    directory=Path(root)/mode/('eps_'+dp.epsilon_key(epsilon))
    arms=dp.candidates(policy,base['dp_search_base_learning_rate'])
    summaries=[{**r,'mean_validation_utility':epsilon/(epsilon+4)-.001*i,
        'validation_utility_ci_low':.1,'validation_utility_ci_high':.9} for i,r in enumerate(arms)]
    for stage in ('screen','refit'):
        write_json(directory/(stage+'_PLAN.json'),{'synthetic_fixture_only':True})
        write_json(directory/(stage+'_SUMMARY.json'),{'candidates':summaries,'assessment_sha256':{}})
    marker=directory/'EPSILON_SELECTION.json'
    files=[directory/(stage+'_'+kind+'.json') for stage in ('screen','refit') for kind in ('PLAN','SUMMARY')]
    winner=dp.rank(summaries)[0]
    write_json(marker,{'input_binding':dp.binding(base),'mode':mode,'epsilon':epsilon,
        'settings':arms[0],'winner':winner,'evidence_sha256':{str(p):sha256(p) for p in files}})
    return dict(epsilon=epsilon,settings=arms[0],mean_validation_utility=winner['mean_validation_utility'],
        selection_file=str(marker),selection_sha256=sha256(marker))


def frozen_catalog(tmp_path,monkeypatch):
    from fedgfm_privacy.core import ordered_gates,native_preflight,review_workflow
    config=base_config(tmp_path);filename=tmp_path/'base.json';write_json(filename,config)
    paths=dict(work_root=str(tmp_path),review_models=['fixture'],rounds=200,seeds=[42,123,2024,3407,2025])
    monkeypatch.setattr(ordered_gates,'require_utility',lambda c:None)
    monkeypatch.setattr(native_preflight,'require_native_preflight',lambda c:None)
    monkeypatch.setattr(review_workflow,'export_pretrained',lambda *a,**k:None)
    calls=[]
    def evaluate(*args):calls.append((args[1],args[2]));return fake_evaluate(*args)
    monkeypatch.setattr(dp,'evaluate_epsilon',evaluate)
    rows=dp.search(paths,[filename]);return config,paths,rows,calls


def test_candidate_grid_and_budget_are_finite_and_no_target_metrics_are_accepted():
    policy=policies()[1];arms=dp.candidates(policy,1e-4)
    assert len(arms)==6 and {r['clip_norm'] for r in arms}=={.01,.1,1.,10.}
    assert sorted({r['learning_rate'] for r in arms})==pytest.approx([.3e-4,1e-4,3e-4])
    with pytest.raises(ValueError,match='leakage-prone'):dp.candidates({**policy,'test_utility_used':True},1e-4)
    paths=json.loads((REPO/'configs/paths_template.json').read_text())
    report=dp.design_report(paths,policy)
    assert report['maximum_auxiliary_DP_training_runs']==224
    assert report['maximum_added_final_target_shadow_runs']==32


def test_refinement_uses_observed_bracket_and_never_extrapolates_or_interpolates_results():
    points=[dict(epsilon=4.,mean_validation_utility=.6),dict(epsilon=8.,mean_validation_utility=.8)]
    result=dp.refinement_decision(points,.7,.01)
    assert result['epsilon']==pytest.approx(np.sqrt(32)) and result['status']=='evaluate_new_epsilon'
    assert dp.refinement_decision(points,.95,.01)['epsilon'] is None
    assert dp.refinement_decision(points,.8,.01)['status']=='observed_validation_match'
    # A noisy/nonmonotone curve is bracketed locally rather than made monotone.
    assert dp.refinement_decision([dict(epsilon=1.,mean_validation_utility=.8),points[0]],.7,.01)['epsilon']==2.


def test_DP_ranking_uses_utility_not_membership_attack_results():
    values=[dict(arm_id='a',mean_validation_utility=.9,attack_AUROC=.9),
            dict(arm_id='b',mean_validation_utility=.8,attack_AUROC=.5)]
    assert dp.rank(values)[0]['arm_id']=='a'
    with pytest.raises(ValueError,match='No valid'):dp.rank([dict(arm_id='a',mean_validation_utility=float('nan'))])


def test_trial_rejects_target_donors_altered_parameters_and_unapproved_epsilon(tmp_path):
    base=base_config(tmp_path);policy=policies()[1];arms=dp.candidates(policy,1e-4)[:1]
    entries=dp.write_stage_plan(base,'donor_cdp',1.,arms,policy,tmp_path/'trials','screen')
    config=json.loads(Path(entries[0]['config']).read_text());dp.require_trial(config)
    with pytest.raises(ValueError,match='never target'):dp.require_trial({**config,'cohort':'target'})
    wrong=deepcopy(config);wrong['dp']['clip_norm']=99
    with pytest.raises(ValueError,match='differs from'):dp.require_trial(wrong)
    with pytest.raises(ValueError,match='neither coarse nor authorized'):
        dp.write_stage_plan(base,'donor_cdp',3.,arms,policy,tmp_path/'unapproved','screen')


def test_explicit_numerical_failure_is_preserved_but_other_subprocess_errors_propagate(tmp_path,monkeypatch):
    import subprocess
    base=base_config(tmp_path);policy=policies()[1];arms=dp.candidates(policy,1e-4)[:1]
    entries=dp.write_stage_plan(base,'donor_cdp',1.,arms,policy,tmp_path/'trials','screen')
    config=json.loads(Path(entries[0]['config']).read_text())
    def fail(*a,**k):raise subprocess.CalledProcessError(1,['synthetic-failed-subprocess'])
    monkeypatch.setattr(dp.subprocess,'run',fail)
    with pytest.raises(subprocess.CalledProcessError):dp.run_trial(entries[0],policy)
    write_json(Path(config['output'])/'run_config.json',config)
    dp.record_numerical_failure(config,'synthetic non-finite training loss')
    result=dp.run_trial(entries[0],policy)
    assert result['status']=='invalid_training_numerical_failure' and not result['successful_completion_claimed']


def test_any_failed_seed_excludes_whole_arm_instead_of_averaging_successful_subset(tmp_path,monkeypatch):
    policy={**policies()[1],'screen_bootstrap_repeats':20,'screen_seeds':[8101,8102]}
    arms=dp.candidates(policy,1e-4)[:2];entries=[];results={}
    for arm in arms:
        for seed in policy['screen_seeds']:
            output=tmp_path/arm['arm_id']/str(seed);filename=output/'config.json'
            write_json(filename,{'output':str(output)})
            entries.append({'config':str(filename)});result={'arm_id':arm['arm_id'],'seed':seed}
            if arm==arms[0] and seed==policy['screen_seeds'][-1]:
                marker=output/'NUMERICAL_FAILURE.json';write_json(marker,{'synthetic_fixture_only':True})
                result.update(status='invalid_training_numerical_failure',failure_marker=str(marker),failure_sha256=sha256(marker))
            else:
                value=.95 if arm==arms[0] else .8;draws=output/'draws.json';write_json(draws,[value]*20)
                result['utility']={'utility':value,'utility_input_sha256':'fixed-synthetic-cohort','utility_draws_path':str(draws)}
                write_json(output/'dp_tuning_assessment/RESULT.json',{'synthetic_fixture_only':True})
            results[str(filename)]=result
    monkeypatch.setattr(dp,'run_trial',lambda entry,p:results[entry['config']])
    summary=dp.summarize(entries,arms,policy,tmp_path/'summary','screen')
    assert [r['arm_id'] for r in summary]==[arms[1]['arm_id']]
    report=json.loads((tmp_path/'summary/screen_SUMMARY.json').read_text())
    assert report['invalid_candidates'][0]['failed_seeds']==[8102]


def test_target_plan_is_blocked_before_DP_catalog_exists(tmp_path):
    from fedgfm_privacy.core.model_configuration import make_plan
    config=base_config(tmp_path);filename=tmp_path/'base.json';write_json(filename,config)
    paths=dict(rounds=200,seeds=[1,2,3,4,5],review_models=['fixture'])
    with pytest.raises(ValueError,match='Complete auxiliary DP tuning'):
        make_plan(paths,tmp_path/'plan',[filename])


def test_search_freezes_refinements_before_any_target_plan_and_is_idempotent(tmp_path,monkeypatch):
    base,paths,rows,calls=frozen_catalog(tmp_path,monkeypatch)
    result=dp.require_selection(base)
    assert set(result['modes'])==set(dp.MODES)
    assert len(calls)>6 and any(r['origin']=='actual_refinement' for r in rows)
    assert all(1<=len(v)-3<=4 for v in result['modes'].values())
    assert len(read_records(dp.selection_path(base).parent/'MATCHING_STATUS.csv'))==4
    count=len(calls);filename=tmp_path/'base.json'
    assert dp.search(paths,[filename])==rows and len(calls)==count


def test_selected_C_LR_are_locked_and_final_DP_overrides_are_rejected(tmp_path,monkeypatch):
    base,_,_,_=frozen_catalog(tmp_path,monkeypatch)
    config={**base,'defense':'donor_cdp','training_protocol':'donor_matched','local_training_unit':'donor','cohort':'target'}
    lf.apply_selection(config,'donor_cdp','donor_matched');dp.apply_selection(config,'donor_cdp',4.)
    assert config['learning_rate']==pytest.approx(3e-5) and config['dp']['clip_norm']==.01
    dp.require_final_config(config)
    from fedgfm_privacy.core import ordered_gates
    monkeypatch.setattr(ordered_gates,'require_pretrained',lambda c:None)
    ordered_gates.require_training_inputs(config)
    for name,value in [('learning_rate',.1),('dp_selected_arm_id','bogus')]:
        wrong=deepcopy(config);wrong[name]=value
        with pytest.raises(ValueError,match='overrides'):dp.require_final_config(wrong)
    wrong=deepcopy(config);wrong['dp']['clip_norm']=99
    with pytest.raises(ValueError,match='clipping'):dp.require_final_config(wrong)


def test_catalog_and_refinement_tampering_is_rejected(tmp_path,monkeypatch):
    base,_,_,_=frozen_catalog(tmp_path,monkeypatch)
    path=dp.selection_path(base);value=json.loads(path.read_text())
    value['modes']['donor_cdp'][0]['settings']['clip_norm']=99;write_json(path,value)
    with pytest.raises(ValueError,match='ranking'):dp.require_selection(base)


def test_refined_epsilon_must_be_the_observed_bracket_midpoint(tmp_path,monkeypatch):
    base,_,_,_=frozen_catalog(tmp_path,monkeypatch)
    path=next(p for p in (dp.selection_path(base).parent/'refinement').glob('*.json')
              if json.loads(p.read_text())['epsilon'] is not None)
    value=json.loads(path.read_text());value['epsilon']+=.1;write_json(path,value)
    with pytest.raises(ValueError,match='not the predeclared midpoint'):dp.validate_decision(base,value['mode'],path)




@pytest.mark.parametrize('mode',dp.MODES)
def test_real_tiny_DP_trial_trains_shadow_only_and_evaluates_validation_not_test(tmp_path,mode):
    from fedgfm_privacy.core.data import assign_donor_splits
    small={**policies()[1],'screen_rounds':2,'screen_seeds':[8101],
           'screen_bootstrap_repeats':20,'clip_bounds':[.1],'learning_rate_multipliers':[1.],
           'joint_candidates':[{'clip_norm':.1,'learning_rate_multiplier':1.}]}
    config=base_config(tmp_path,small,freeze=False)
    rows=assign_donor_splits([dict(candidate_id=f'd{i}:u{j}',donor_id=f'd{i}',site='s',family='GEFM',
        features=[i/50,j/10,(i+j)%2],label=(i+j)%2,n_cells=1) for i in range(50) for j in range(4)])
    write_records(config['manifest'],rows)
    roster=tmp_path/'public_roster.jsonl'
    write_records(roster,list({r['donor_id']:{'site':r['site'],'donor_id':r['donor_id']} for r in rows}.values()))
    config['dp']['public_roster']=str(roster)
    utility=tmp_path/'utility.jsonl';write_records(utility,[dict(family='GEFM',candidate_id=f'utility{i}',
        group_id=f'utility{i}',task='synthetic_cell_types',label=i%2,features=[i/48,i%2,0],
        evaluation_split='train' if i<16 else 'validation' if i<32 else 'test') for i in range(48)])
    config.update(adapter='tiny',ordered_stages_required=False,study_profile='synthetic_software_fixture_only',
        utility_manifests={'GEFM':str(utility)},expected_utility_manifest_sha256={'GEFM':sha256(utility)},
        tuning_source_query_sha256=sha256(config['manifest']))
    freeze_lf(config)
    entries=dp.write_stage_plan(config,mode,1.,dp.candidates(small,1e-4),small,tmp_path/'trial','screen')
    result=dp.run_trial(entries[0],small)
    assert result['cohort']=='shadow' and result['utility']['split']=='validation'
    assert result['utility']['clip_norm']==.1 and result['utility']['learning_rate']==1e-4
    assert not result['attack_scores_used_for_ranking']
    assert result['verified_final_DP_accounting']['releases']==2
    assert result['verified_final_DP_accounting']['composed_epsilon']==pytest.approx(1.)
    assert dp.run_trial(entries[0],small)==result
    actual=json.loads(Path(entries[0]['config']).read_text())
    with pytest.raises(ValueError,match='accounting differs'):
        dp.check_accounting({**actual,'dp':{**actual['dp'],'clip_norm':99}},actual['output'])
