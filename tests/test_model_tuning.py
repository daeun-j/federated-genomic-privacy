"""Model/protocol-specific LR selection uses synthetic software fixtures only."""
import json
from pathlib import Path

import pytest

from fedgfm_privacy.core import model_tuning as model,dp_tuning as dp,defense_tuning as lf
from fedgfm_privacy.core.io import write_json,write_records,sha256

REPO=Path(__file__).resolve().parents[1]


def policy():return json.loads((REPO/'configs/learning_rate_search.json').read_text())


def base_config(tmp_path,spec=None):
    from fedgfm_privacy.core.parameter_provenance import export
    source=tmp_path/'raw.jsonl';write_records(source,[{'donor_id':'aux','split':'shadow_train','synthetic_fixture_only':True}])
    preflight=tmp_path/'preflight.json';write_json(preflight,{'synthetic_fixture_only':True})
    policies=[json.loads((REPO/'configs'/name).read_text()) for name in ('defense_search.json','dp_search.json')]
    root=tmp_path/'provenance';export(root,search_policy=policies[0],dp_search_policy=policies[1],model_search_policy=spec or policy())
    ledger=root/'defense_parameter_provenance.json'
    return dict(adapter='gsfm',backbone='fixture',manifest=str(source),query_manifest=str(source),
        native_source_manifest=str(source),native_preflight_file=str(preflight),checkpoint_path='/not-a-real-model',
        planned_training_rounds=50,rounds=200,seed=42,defense='none',device='cpu',learning_rate=1e-4,
        batch_size=1,public_normalizer=64,dp={'epsilon':1.,'delta':1e-5,'clip_norm':1.,'adjacency':'add_remove','public_normalizer':64},
        expected_utility_manifest_sha256={'GSFM':'synthetic-utility'},ordered_stages_required=True,
        defense_search_required=True,dp_search_required=True,
        defense_tuning_root=str(tmp_path/'tuning'),dp_tuning_root=str(tmp_path/'dp_tuning'),
        defense_search_policy_file=str(root/'defense_search_policy.json'),expected_defense_search_policy_sha256=sha256(root/'defense_search_policy.json'),
        dp_search_policy_file=str(root/'dp_search_policy.json'),expected_dp_search_policy_sha256=sha256(root/'dp_search_policy.json'),
        dp_search_base_learning_rate=1e-4,dp_search_coarse_epsilons=[1.,4.],dp_search_utility_tolerance=.01,
        defense_parameter_ledger=str(ledger),expected_defense_parameter_ledger_sha256=sha256(ledger),
        tuning_source_query_sha256=sha256(source),model_search_required=True,model_tuning_root=str(tmp_path/'model_tuning'),
        model_search_policy_file=str(root/'model_search_policy.json'),expected_model_search_policy_sha256=sha256(root/'model_search_policy.json'),
        model_search_reference_learning_rate=1e-4)


def freeze(base,branch,arm_index):
    arms=model.candidates(policy(),base['model_search_reference_learning_rate'])
    summaries=[{**arm,'mean_validation_utility':.9 if i==arm_index else .7} for i,arm in enumerate(arms)]
    directory=model.selection_path(base,branch).parent
    for stage in ('screen','refit'):
        write_json(directory/(stage+'_PLAN.json'),{'synthetic_fixture_only':True})
        write_json(directory/(stage+'_SUMMARY.json'),{'candidates':summaries,'assessment_sha256':{}})
    files=[directory/(stage+'_'+kind+'.json') for stage in ('screen','refit') for kind in ('PLAN','SUMMARY')]
    write_json(model.selection_path(base,branch),{'status':'selected_on_shadow_validation_only',
        'input_binding':model.binding(base,branch),'settings':arms[arm_index],'winner':dp.rank(summaries)[0],
        'evidence_sha256':{str(p):sha256(p) for p in files}})


def test_candidate_grid_and_twenty_run_representative_budget():
    paths=json.loads((REPO/'configs/paths_template.json').read_text())
    paths['models']={name:value for name,value in paths['models'].items() if name in ('gsfm_hyenadna_small','gefm_geneformer_v1')}
    assert model.design_report(paths,policy())['maximum_model_tuning_runs']==8
    assert len(model.candidates(policy(),1e-4))==3
    with pytest.raises(ValueError,match='leakage-prone'):model.candidates({**policy(),'test_utility_used':True},1e-4)


def test_model_and_protocol_selections_do_not_share_learning_rates(tmp_path):
    base=base_config(tmp_path);freeze(base,'site_fedavg',0);freeze(base,'donor_matched',2)
    site=model.selected_base(base,'site_fedavg');donor=model.selected_base(base,'donor_matched')
    assert site['learning_rate']==pytest.approx(3e-5) and donor['learning_rate']==pytest.approx(3e-4)
    assert donor['dp_search_base_learning_rate']==donor['learning_rate']
    assert lf.tuning_binding(base,'donor_matched')==lf.tuning_binding(donor,'donor_matched')
    with pytest.raises(ValueError,match='Complete model-specific'):
        model.require_selection({**base,'backbone':'another-model'},'site_fedavg')


def test_trial_blocks_target_and_modified_learning_rate(tmp_path):
    base=base_config(tmp_path)
    entries=model.write_stage_plan(base,'site_fedavg',model.candidates(policy(),1e-4),policy(),tmp_path/'trials','screen')
    trial=json.loads(Path(entries[0]['config']).read_text());model.require_trial(trial)
    with pytest.raises(ValueError,match='shadow donors only'):model.require_trial({**trial,'cohort':'target'})
    with pytest.raises(ValueError,match='differs from'):model.require_trial({**trial,'learning_rate':99})


def test_model_gate_blocks_unselected_or_overridden_non_DP_learning_rate(tmp_path):
    base=base_config(tmp_path)
    with pytest.raises(ValueError,match='Complete model-specific'):model.selected_base(base,'site_fedavg')
    freeze(base,'site_fedavg',0)
    selected=model.selected_base(base,'site_fedavg');selected['training_protocol']='site_fedavg'
    model.require_config(selected)
    with pytest.raises(ValueError,match='overrides'):model.require_config({**selected,'learning_rate':.1})


def test_ordered_model_trial_precedes_defense_selection(tmp_path,monkeypatch):
    from fedgfm_privacy.core import ordered_gates
    base=base_config(tmp_path)
    entries=model.write_stage_plan(base,'site_fedavg',model.candidates(policy(),1e-4),policy(),tmp_path/'trials','screen')
    trial=json.loads(Path(entries[0]['config']).read_text())
    monkeypatch.setattr(ordered_gates,'require_utility',lambda c:None)
    monkeypatch.setattr(ordered_gates,'require_pretrained',lambda c:None)
    ordered_gates.require_training_inputs(trial)
    assert not (Path(base['defense_tuning_root'])/'fixture/site_fedavg/SELECTION.json').exists()


def test_real_software_model_LR_trial_uses_shadow_and_validation_only(tmp_path):
    from fedgfm_privacy.core.data import assign_donor_splits
    small={**policy(),'screen_rounds':2,'screen_bootstrap_repeats':20,'learning_rate_multipliers':[1.]}
    base=base_config(tmp_path,small)
    rows=assign_donor_splits([dict(candidate_id=f'd{i}:u{j}',donor_id=f'd{i}',site='s',family='GEFM',
        features=[i/50,j/10,(i+j)%2],label=(i+j)%2,n_cells=1) for i in range(50) for j in range(4)])
    write_records(base['manifest'],rows)
    utility=tmp_path/'utility.jsonl';write_records(utility,[dict(family='GEFM',candidate_id=f'utility{i}',
        group_id=f'utility{i}',task='synthetic_types',label=i%2,features=[i/48,i%2,0],
        evaluation_split='train' if i<16 else 'validation' if i<32 else 'test') for i in range(48)])
    base.update(adapter='tiny',ordered_stages_required=False,study_profile='synthetic_software_fixture_only',
        utility_manifests={'GEFM':str(utility)},expected_utility_manifest_sha256={'GEFM':sha256(utility)},
        tuning_source_query_sha256=sha256(base['manifest']))
    entries=model.write_stage_plan(base,'site_fedavg',model.candidates(small,1e-4),small,tmp_path/'trial','screen')
    result=model.run_trial(entries[0],small)
    assert result['cohort']=='shadow' and result['utility']['split']=='validation'
    assert result['utility']['local_epochs']==1 and result['utility']['learning_rate']==1e-4
    assert result['utility']['checkpoint_sha256']
    assert 'selected_model_learning_rate' not in result['utility']
    assert model.run_trial(entries[0],small)==result


def test_model_search_builds_independent_protocol_winners_before_LF_and_DP(tmp_path,monkeypatch):
    from fedgfm_privacy.core import ordered_gates,native_preflight,review_workflow
    base=base_config(tmp_path);filename=tmp_path/'base.json';write_json(filename,base)
    paths=dict(work_root=str(tmp_path),review_models=['fixture'],rounds=50,seeds=[42])
    monkeypatch.setattr(ordered_gates,'require_utility',lambda c:None)
    monkeypatch.setattr(native_preflight,'require_native_preflight',lambda c:None)
    monkeypatch.setattr(review_workflow,'export_pretrained',lambda *a,**k:None)
    def trial(entry,p):
        config=json.loads(Path(entry['config']).read_text());model.require_trial(config)
        winner='lr_00' if config['training_protocol']=='site_fedavg' else 'lr_02'
        value=.9 if config['model_tuning_arm_id']==winner else .7
        root=Path(config['output'])/'model_tuning_assessment';draws=root/'draws.json'
        write_json(draws,[value]*p[config['model_tuning_stage']+'_bootstrap_repeats'])
        result={'arm_id':config['model_tuning_arm_id'],'seed':config['seed'],
            'utility':{'utility':value,'utility_input_sha256':'synthetic-fixed-source','utility_draws_path':str(draws)}}
        write_json(root/'RESULT.json',result);return result
    monkeypatch.setattr(model,'run_trial',trial)
    rows=model.search(paths,[filename]);assert len(rows)==2
    assert model.selected_base(base,'site_fedavg')['learning_rate']==pytest.approx(3e-5)
    assert model.selected_base(base,'donor_matched')['learning_rate']==pytest.approx(3e-4)
    assert model.search(paths,[filename])==rows


