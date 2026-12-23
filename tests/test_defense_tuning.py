"""Auxiliary tuning tests use synthetic fixtures, never biological evidence."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from fedgfm_privacy.defenses import targeted_defense_defaults,build_defense
from fedgfm_privacy.core import defense_tuning as tuning
from fedgfm_privacy.core.io import read_records,write_records,write_json,sha256

REPO=Path(__file__).resolve().parents[1]


def policy():return json.loads((REPO/'configs/defense_search.json').read_text())


def base_config(tmp_path,search_policy=None):
    from fedgfm_privacy.core.parameter_provenance import export
    data=tmp_path/'raw.jsonl';write_records(data,[{'synthetic_fixture_only':True}])
    preflight=tmp_path/'preflight.json';write_json(preflight,{'synthetic_fixture_only':True})
    export(tmp_path/'provenance',search_policy=search_policy or policy())
    ledger=tmp_path/'provenance/defense_parameter_provenance.json'
    spec=tmp_path/'provenance/defense_search_policy.json'
    return dict(adapter='gsfm',backbone='fixture',manifest=str(data),query_manifest=str(data),
        native_source_manifest=str(data),native_preflight_file=str(preflight),checkpoint_path='/not-a-real-model',
        planned_training_rounds=200,rounds=200,seed=42,defense='none',device='cpu',
        learning_rate=1e-4,batch_size=1,expected_utility_manifest_sha256={'GSFM':'synthetic-utility'},
        expected_defense_search_policy_sha256=sha256(spec),defense_search_policy_file=str(spec),
        defense_tuning_root=str(tmp_path/'tuning'),tuning_source_query_sha256=sha256(data),
        ordered_stages_required=True,defense_search_required=True,
        defense_parameter_ledger=str(ledger),expected_defense_parameter_ledger_sha256=sha256(ledger),
        public_normalizer=512,dp={'epsilon':2,'public_normalizer':512})


def summary(arm,*,tpr=.2,auroc=.65,lower=-.01,utility=.8):
    return {**arm,'tpr_at_5pct_fpr_ci_high':tpr,'auroc_ci_high':auroc,
        'mean_validation_utility':utility,'validation_utility_delta_ci_low':lower}


def frozen_selection(base,branch='site_fedavg'):
    directory=Path(base['defense_tuning_root'])/base['backbone']/branch
    arms=tuning.candidate_settings(policy())
    values=[summary(r) for r in [arms[0],arms[1],next(r for r in arms if r['defense']=='advsmooth')]]
    for name in ('INPUTS.json','screen_PLAN.json','refit_PLAN.json'):
        write_json(directory/name,{'synthetic_fixture_only':True})
    for name in ('screen_SUMMARY.json','refit_SUMMARY.json'):
        write_json(directory/name,{'candidates':values,'synthetic_fixture_only':True})
    return tuning.freeze_selection(base,branch,values,values,policy(),directory)


def auxiliary_scores():
    return [dict(family='GEFM',backbone='fixture',defense='advsmooth',seed=seed,round=200,
        attack=a,site='site'+str((i//2)%4),physical_batch_id='pool'+str(i//2),
        donor_id=f'd{i}',candidate_id=f'd{i}',cohort='shadow',
        split='shadow_train' if i%2 else 'shadow_holdout',member=i%2,
        score=(i%2)*.3+i/40,experiment_id='tuning',training_protocol='site_fedavg',
        protocol_fingerprint='fixed',training_donor_fraction=1)
        for seed in (6101,6102) for i in range(40) for a in ('GA','GD','RA')]


def test_candidate_design_is_repeatable_bounded_and_contains_manuscript_anchor():
    a=tuning.candidate_settings(policy());b=tuning.candidate_settings(policy())
    assert a==b and len(a)==10
    assert sum(r['defense']=='leakage_filter' for r in a)==6
    assert sum(r['defense']=='advsmooth' for r in a)==3
    assert a[1]['parameters']==targeted_defense_defaults('leakage_filter')
    assert len({tuning.stable(r['parameters']) for r in a})==10
    for arm in a:
        if arm['defense']!='none':build_defense(arm['defense'],**arm['parameters'])
    with pytest.raises(ValueError,match='leakage-prone'):
        tuning.candidate_settings({**policy(),'test_utility_used':True})


def test_search_ledger_marks_defaults_as_anchors_not_selected_values(tmp_path):
    config=base_config(tmp_path)
    report=json.loads(Path(config['defense_parameter_ledger']).read_text())
    assert report['search_required']
    assert all(not r['value_is_final_selected_setting'] for r in report['parameters'])
    assert report['historical_tuning_claim_verified'] is False


def test_crossfit_predictions_are_heldout_by_donor_and_shared_pool():
    rows,audit=tuning.crossfit_scores(auxiliary_scores(),folds=5)
    assert len(rows)==2*40*4
    assert len(audit)==10
    for fold in audit:
        assert not set(fold['fit_donors'])&set(fold['evaluation_donors'])
        assert not set(fold['fit_groups'])&set(fold['evaluation_groups'])
    result=tuning.privacy_summary(rows,repeats=20)
    assert result['n_auxiliary_nonmembers']==20 and result['n_auxiliary_members']==20
    assert 0<=result['tpr_at_5pct_fpr_ci_high']<=1


@pytest.mark.parametrize('change',[{'cohort':'target'},{'split':'train'},{'split':'holdout'}])
def test_tuning_rejects_target_records_even_if_other_fields_look_matched(change):
    rows=auxiliary_scores();rows[0].update(change)
    with pytest.raises(ValueError,match='only actual shadow'):tuning.crossfit_scores(rows)


def test_tuning_does_not_impute_missing_attack_channels():
    with pytest.raises(ValueError,match='Missing tuning channel'):
        tuning.crossfit_scores([r for r in auxiliary_scores() if not (r['donor_id']=='d0' and r['attack']=='GA')])


def test_selection_uses_utility_constraint_then_worst_privacy_not_utility_alone():
    arms=[r for r in tuning.candidate_settings(policy()) if r['defense']=='advsmooth']
    values=[summary(arms[0],tpr=.01,lower=-.1),summary(arms[1],tpr=.3,utility=.9),
        summary(arms[2],tpr=.2,utility=.8)]
    assert tuning.rank_candidates(values,'advsmooth',.02)[0]['arm_id']==arms[2]['arm_id']
    with pytest.raises(ValueError,match='No feasible'):
        tuning.rank_candidates(values[:1],'advsmooth',.02)


def test_trial_contract_prevents_target_execution_and_unplanned_parameters(tmp_path):
    base=base_config(tmp_path);arms=tuning.candidate_settings(policy())[:2]
    entries=tuning.write_stage_plan(base,'site_fedavg',arms,policy(),tmp_path/'trials','screen')
    config=json.loads(Path(entries[1]['config']).read_text());tuning.require_trial(config)
    with pytest.raises(ValueError,match='never optimize target'):
        tuning.require_trial({**config,'cohort':'target'})
    with pytest.raises(ValueError,match='differs from'):
        tuning.require_trial({**config,'defense_kwargs':{'kappa':99}})


def test_main_is_blocked_until_selected_and_parameters_are_ranking_bound(tmp_path):
    base=base_config(tmp_path)
    with pytest.raises(ValueError,match='Complete auxiliary'):tuning.require_selection(base,'site_fedavg')
    frozen_selection(base)
    result=tuning.require_selection(base,'site_fedavg')
    config=deepcopy(base);kwargs=tuning.apply_selection(config,'leakage_filter','site_fedavg')
    assert kwargs==result['settings']['leakage_filter']
    filename=tuning.selection_path(base,'site_fedavg')
    bad=json.loads(filename.read_text());bad['settings']['advsmooth']['kappa']=99;write_json(filename,bad)
    with pytest.raises(ValueError,match='frozen auxiliary ranking'):tuning.require_selection(base,'site_fedavg')


def test_ordered_training_gate_accepts_selected_setting_and_rejects_override(tmp_path,monkeypatch):
    from fedgfm_privacy.core import ordered_gates
    base=base_config(tmp_path);frozen_selection(base)
    monkeypatch.setattr(ordered_gates,'require_utility',lambda config:None)
    monkeypatch.setattr(ordered_gates,'require_pretrained',lambda config:None)
    config={**base,'training_protocol':'site_fedavg','cohort':'target','defense':'advsmooth'}
    config['defense_kwargs']=tuning.apply_selection(config,'advsmooth','site_fedavg')
    ordered_gates.require_training_inputs(config)
    config['defense_kwargs']={'kappa':99}
    with pytest.raises(ValueError,match='auxiliary-selected'):ordered_gates.require_training_inputs(config)


def test_binding_separates_optimization_protocols_but_reuses_full_donor_choice_for_size(tmp_path):
    base=base_config(tmp_path)
    assert tuning.tuning_binding(base,'site_fedavg')!=tuning.tuning_binding(base,'donor_matched')
    assert tuning.tuning_binding(base,'site_fedavg')==tuning.tuning_binding({**base,'training_donor_fraction':.25},'site_fedavg')


def test_search_does_not_encode_test_utility_records(tmp_path,monkeypatch):
    import torch
    from fedgfm_privacy.core import training
    from fedgfm_privacy.core import adapters
    from fedgfm_privacy.core.utility import export_embeddings
    manifest=tmp_path/'membership.jsonl';write_records(manifest,[{'donor_id':'private','split':'train'}])
    seen=[]
    class Adapter:
        def __init__(self,rows):
            assert not any(r['evaluation_split']=='test' for r in rows)
            self.model=torch.nn.Linear(1,1)
        def encode(self,row):seen.append(row['evaluation_split']);return torch.tensor([[float(row['label'])]])
        def metadata(self):return {'synthetic_fixture_only':True}
    monkeypatch.setattr(adapters,'build_adapter',lambda config,rows:Adapter(rows))
    config=dict(manifest=str(manifest),adapter='tiny',backbone='fixture',defense='none',seed=42,
        rounds=1,device='cpu',experiment_id='tuning',training_protocol='site_fedavg')
    checkpoint=tmp_path/'checkpoint.pt';torch.save({'trainable_parameters':{},'round':1,'config':config},checkpoint)
    rows=[dict(candidate_id=f'{split}{label}',task='binary',family='GSFM',label=label,
        evaluation_split=split,group_id=f'{split}{label}') for split in ('train','validation','test') for label in (0,1)]
    export_embeddings(config,checkpoint,rows,tmp_path/'utility',split='validation')
    assert set(seen)=={'train','validation'}


def test_real_software_trial_and_original_control_use_shadow_only(tmp_path):
    from fedgfm_privacy.core.data import assign_donor_splits
    from fedgfm_privacy.core.review_workflow import export_pretrained
    small={**policy(),'screen_rounds':2,'screen_seeds':[6101],
           'screen_bootstrap_repeats':20,'crossfit_folds':2}
    config=base_config(tmp_path,small)
    rows=assign_donor_splits([dict(candidate_id=f'd{i}:u{j}',donor_id=f'd{i}',site='s',
        family='GEFM',features=[i/50,j/10,(i+j)%2],label=(i+j)%2,n_cells=1)
        for i in range(50) for j in range(4)])
    write_records(config['manifest'],rows)
    utility=tmp_path/'utility.jsonl'
    write_records(utility,[dict(family='GEFM',candidate_id=f'utility{i}',group_id=f'utility{i}',
        task='synthetic_cell_types',label=i%2,features=[i/48,i%2,0],
        evaluation_split='train' if i<16 else 'validation' if i<32 else 'test') for i in range(48)])
    config.update(adapter='tiny',ordered_stages_required=False,study_profile='synthetic_software_fixture_only',
        utility_manifests={'GEFM':str(utility)},expected_utility_manifest_sha256={'GEFM':sha256(utility)},
        tuning_source_query_sha256=sha256(config['manifest']))
    entries=tuning.original_entries([config],[6101],tmp_path/'original_configs',cohort='shadow')
    original=export_pretrained(entries,tmp_path/'original_controls',repeats=20,cohort='shadow')
    assert {r['cohort'] for r in original}=={'shadow'}
    assert {r['split'] for r in original}=={'shadow_train','shadow_holdout'}
    arm=tuning.candidate_settings(small)[0]
    entries=tuning.write_stage_plan(config,'site_fedavg',[arm],small,tmp_path/'trial','screen')
    result=tuning.run_trial(entries[0],small)
    assert result['cohort']=='shadow' and result['utility']['split']=='validation'
    assert tuning.run_trial(entries[0],small)==result
    assert all(r['cohort']=='shadow' for r in read_records(result['OOF_scores_path']))


