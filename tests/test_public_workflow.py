"""Public behavior contracts: no target tuning, parameter subsets or CI shortcuts."""
from pathlib import Path
import json
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score,roc_curve
from fedgfm_privacy.public import setup,common,experiments
from fedgfm_privacy.public.metrics import summarize


def selected_workspace(root, model, methods):
    """Freeze a planning fixture without downloading or training a backbone."""
    settings=setup.initialize(root,[model],'cpu',defenses=methods)
    paths=common.load(root/'paths.json')
    base=dict(dp={},model_tuning_root=str(root/'study/model_tuning'),batch_size=4,lora=None)
    for branch in experiments.BRANCHES:
        common.save(Path(paths['work_root'])/'branch_configs'/model/(branch+'.json'),base)
    common.save(root/'CONTRACT.json',dict(protocol=settings['protocol'],
        models={model:dict(branches={b:dict(lr=1e-4,selection_sha256='fixture')
                                   for b in experiments.BRANCHES})}))
    return settings,paths


@pytest.mark.parametrize('modality,model', [('GSFM','hyenadna-small'),('GEFM','geneformer-v1-10m')])
def test_cli_defense_selection_is_saved_and_visible_in_status(tmp_path,capsys,modality,model):
    from fedgfm_privacy.public import cli
    root=tmp_path/'workspace'
    cli.main(['init','--workspace',str(root),'--models',model,'--device','cpu',
              '--defenses','soteria','none','fedsel'],modality=modality)
    capsys.readouterr()
    cli.main(['status','--workspace',str(root)],modality=modality)
    status=json.loads(capsys.readouterr().out)
    assert status['defenses']==['none','fedsel','soteria']
    assert common.load(root/'experiment.json')['protocol']['primary_methods']==status['defenses']


@pytest.mark.parametrize('methods', [[],['none','none'],['unknown'],'advsmooth'])
def test_invalid_defense_selection_creates_no_settings(tmp_path,methods):
    with pytest.raises(ValueError):
        setup.initialize(tmp_path/'workspace',['hyenadna-small'],'cpu',defenses=methods)
    assert not (tmp_path/'workspace/experiment.json').exists()


def test_defense_selection_is_immutable_and_respects_custom_policy(tmp_path):
    root=tmp_path/'workspace'
    setup.initialize(root,['hyenadna-small'],'cpu',defenses=['fedsel','none'])
    original=common.digest(root/'experiment.json')
    setup.initialize(root,['hyenadna-small'],'cpu',defenses=['none','fedsel'])
    with pytest.raises(ValueError,match='Frozen artifact changed'):
        setup.initialize(root,['hyenadna-small'],'cpu',defenses=['none'])
    assert common.digest(root/'experiment.json')==original
    policy=common.load(common.REPOSITORY/'configs/protocol.json')
    policy['primary_methods']=['none','soteria']
    common.save(tmp_path/'policy.json',policy)
    limited=setup.initialize(tmp_path/'limited',['hyenadna-small'],'cpu',policy=tmp_path/'policy.json')
    assert limited['protocol']['primary_methods']==['none','soteria']
    with pytest.raises(ValueError,match='included in the selected policy'):
        setup.initialize(tmp_path/'outside',['hyenadna-small'],'cpu',policy=tmp_path/'policy.json',defenses=['fedsel'])


@pytest.mark.parametrize('defense', common.defense_methods())
def test_each_defense_can_be_the_only_final_condition(tmp_path,defense):
    settings,paths=selected_workspace(tmp_path,'hyenadna-small',[defense])
    plan=experiments.final_plan(tmp_path,settings,paths)
    configs=[common.load(row['config']) for row in plan]
    assert len(plan)==2 and {c['defense'] for c in configs}=={defense}
    assert {c['cohort'] for c in configs}=={'target','shadow'}
    assert all(c['seed']==42 and c['rounds']==50 and c['batch_size']==4 for c in configs)
    if defense in experiments.DP_MODES:
        assert all(c['dp']['epsilon']==4 for c in configs)
    before=common.digest(tmp_path/'FINAL_PLAN.json')
    assert experiments.final_plan(tmp_path,settings,paths)==plan
    assert common.digest(tmp_path/'FINAL_PLAN.json')==before


@pytest.mark.parametrize('model', ['hyenadna-small','geneformer-v1-10m'])
def test_training_runs_only_the_selected_final_pairs(tmp_path,monkeypatch,model):
    from fedgfm_privacy.public import cli
    methods=['none','leakage_filter','nbafl']
    settings,paths=selected_workspace(tmp_path,model,methods)
    trained=[]
    def train(job):
        config=common.load(job);marker=Path(config['output'])/'completion.json'
        if not marker.exists():
            trained.append((config['defense'],config['cohort']))
            common.save(marker,dict(status='complete'))
    monkeypatch.setattr(cli,'activate_model_runtime',lambda *args:None)
    monkeypatch.setattr(cli,'wait_for_memory',lambda *args:None)
    monkeypatch.setattr(experiments,'train_one',train)
    cli.main(['train','--workspace',str(tmp_path)])
    assert set(trained)=={(method,cohort) for method in methods for cohort in ('target','shadow')}
    assert len(trained)==6
    assert len(common.load(tmp_path/'FINAL_PLAN.json'))==6
    cli.main(['train','--workspace',str(tmp_path)])
    assert len(trained)==6


def test_plan_rejects_a_selection_that_differs_from_its_contract(tmp_path):
    settings,paths=selected_workspace(tmp_path,'hyenadna-small',['none'])
    settings['protocol']['primary_methods']=['none','advsmooth']
    with pytest.raises(ValueError,match='differs from the frozen contract'):
        experiments.final_plan(tmp_path,settings,paths)
    assert not (tmp_path/'jobs').exists()


@pytest.mark.parametrize('method', ['none','fedsel','leakage_filter','advsmooth','donor_ldp'])
def test_optional_development_trains_only_selected_methods_and_needed_reference(tmp_path,monkeypatch,method):
    settings,paths=selected_workspace(tmp_path,'hyenadna-small',[method])
    common.save(Path(paths['work_root'])/'model_tuning/pretrained_only/hyenadna-small/seed_5101/control.json',{})
    draws=tmp_path/'validation_draws.json';common.save(draws,[.8]*8)
    trained=[]
    def train(job):
        config=common.load(job);trained.append(config)
        assert config['cohort']=='shadow' and config['seed']==5101
    def assess(job,**kwargs):
        return dict(utility=.8,utility_draws_path=str(draws),tpr_at_5pct_fpr_ci_high=.1,auroc_ci_high=.6)
    monkeypatch.setattr(experiments,'train_one',train)
    monkeypatch.setattr(experiments,'assess',assess)
    experiments.development(tmp_path,settings,paths)
    expected=({'none',method} if method in experiments.DEFENSES[1:]
              else {method} if method in experiments.DP_MODES else set())
    assert {c['defense'] for c in trained}==expected
    if method=='donor_ldp':
        assert len(trained)==4 and {c['dp']['epsilon'] for c in trained}=={1,4,16}
    selection=common.load(tmp_path/'DEFENSE_SELECTION.json')
    assert selection['selected_defenses']==[method]
    assert len(experiments.final_plan(tmp_path,settings,paths))==2


def test_selected_report_finishes_without_unselected_conditions(tmp_path,monkeypatch):
    from fedgfm_privacy.public import report
    from fedgfm_privacy.core import evidence_export
    from fedgfm_privacy.core.io import read_records,write_records
    methods=['fedsel','soteria']
    settings,paths=selected_workspace(tmp_path,'hyenadna-small',methods)
    plan=experiments.final_plan(tmp_path,settings,paths)
    for entry in plan:
        config=common.load(entry['config']);run=Path(config['output'])
        common.save(run/'completion.json',dict(status='complete'))
        common.save(run/'public_release/public_index.json',dict(fixture=True))
        rows=[dict(family='GSFM',backbone=entry['backbone'],defense=entry['defense'],cohort=entry['cohort'],
            site='fixture',seed=42,round=50,attack='RA',training_protocol='donor_matched',
            experiment_id=config['experiment_id'],donor_id=f'd{i}',candidate_id=f'q{i}',member=int(i<4),score=i%3)
            for i in range(8)]
        write_records(run/'attack_scores.csv',rows)
        write_records(run/'external_observer/scores.csv',rows)
    def evidence(folder,destination,**kwargs):
        pairs=read_records(folder/'all_plan.csv')
        target=next(row for row in pairs if row['cohort']=='target')
        run=Path(common.load(target['config'])['output'])
        write_records(destination/'raw_target_scores.csv',read_records(run/'attack_scores.csv'))
        write_records(destination/'adaptive_scores.csv',[])
    monkeypatch.setattr(report,'train_one',lambda *args:None)
    monkeypatch.setattr(report,'independent_external',lambda *args:None)
    monkeypatch.setattr(report,'assess',lambda *args,**kwargs:dict(utility=.8,utility_ci_low=.7,
        utility_ci_high=.9,checkpoint_sha256='fixture'))
    monkeypatch.setattr(evidence_export,'evidence',evidence)
    report.report(tmp_path,settings,paths)
    complete=common.load(tmp_path/'results/COMPLETE.json')
    assert complete['selected_defenses']==methods and complete['planned_final_jobs']==4
    assert complete['status']=='all_selected_final_training_jobs_and_evaluations_complete'
    for name in ('attacker_metrics.csv','frontiers_by_observer.csv','utility.csv'):
        assert {r['defense'] for r in read_records(tmp_path/'results'/name)}==set(methods)
    assert len(read_records(tmp_path/'results/utility.csv'))==4


def test_modality_and_full_parameter_budget(tmp_path):
    catalog=common.load(common.REPOSITORY/'configs/models.json')
    assert len(catalog)==8
    for model,entry in catalog.items():
        root=tmp_path/model;setup.initialize(root,[model],'cpu')
        settings=common.load(root/'experiment.json');paths=common.load(root/'paths.json')
        assert settings['protocol']['rounds']==50
        assert settings['protocol']['final_seeds']==[42]
        assert settings['protocol']['batch_size']==4
        assert entry['lora'] is None and entry['finetuning_mode']=='full'
        override=paths['models'][entry['template']]
        assert override['finetuning_mode']=='full' and override['lora'] is None and override['trainable_regex'] is None
        assert set(paths['arms'])=={entry['family']}
        setup.initialize(root,[model],'cpu')
    with pytest.raises(ValueError):setup.initialize(tmp_path/'mixed',['hyenadna-small','scbert'],'cpu')


def test_final_plan_has_exactly_twenty_jobs_and_fixed_epsilon(tmp_path,monkeypatch):
    root=tmp_path;model='hyenadna-small'
    policy=common.load(common.REPOSITORY/'configs/protocol.json')
    common.save(root/'CONTRACT.json',{'ready':True,'protocol':policy})
    reference=common.load(common.REPOSITORY/'configs/reproduction.json')['models'][model]
    seen=[]
    def job(root,paths,m,branch,defense,seed,cohort,phase,**kwargs):
        seen.append((m,branch,defense,seed,cohort,phase,kwargs))
        return root/'jobs'/f'{defense}_{cohort}.json'
    monkeypatch.setattr(experiments,'job_config',job)
    plan=experiments.final_plan(root,{'models':[model],'protocol':policy},{})
    assert len(plan)==20 and {e['defense'] for e in plan}==set(policy['primary_methods'])
    assert all(e['seed']==42 and e['training_protocol']=='donor_matched' for e in plan)
    assert {x[-1]['epsilon'] for x in seen if x[2].startswith('donor_')}=={4}
    assert common.load(root/'DEFENSE_SELECTION.json')['origin'].startswith('reference_configuration_replay')


def test_bootstrap_reselects_attack_and_matches_independent_ROC():
    rows=[]
    for i in range(80):
        for a in ('GA','RA'):
            for q in range(4):
                rows.append(dict(donor_id=f'd{i:03}',candidate_id=f'd{i}:q{q}',site='client',family='GSFM',
                    backbone='fixture',defense='none',seed=42,cohort='target',round=50,
                    experiment_id='condition',training_protocol='donor_matched',member=int(i<40),attack=a,
                    score=float((i*17 if a=='GA' else i*13)%83)))
    metrics,frontier,arrays=summarize(rows,repeats=2000,seed=42)
    weights=arrays['donor_weights'];labels=np.array([i<40 for i in range(80)])
    assert weights.shape==(2001,80)
    assert np.all(weights[:,labels].sum(1)==40) and np.all(weights[:,~labels].sum(1)==40)
    for row in metrics:
        scores=np.array([(i*17 if row['attack']=='native_GA' else i*13)%83 for i in range(80)])
        assert row['auroc']==pytest.approx(roc_auc_score(labels,scores))
        assert row['signed_auroc_minus_chance']==pytest.approx(row['auroc']-.5)
    for row in frontier:
        cap=row['fpr_cap_percent'];k=0 if cap==1 else 1
        idx=list(range(2)) if row['observer_scope']=='all_available' else [0] if row['observer_scope']=='server_upload' else [1]
        maxima=arrays['tpr'][k,idx].max(0)*100
        assert row['maximum_tpr_percent']==pytest.approx(maxima[0])
        assert [row['ci_low'],row['ci_high']]==pytest.approx(np.quantile(maxima[1:],[.025,.975]))


def test_missing_attack_donors_are_rejected():
    rows=[dict(donor_id=f'd{i}',candidate_id=f'q{i}',site='s',family='GSFM',backbone='x',defense='none',
        seed=42,cohort='target',round=50,experiment_id='x',member=int(i<2),attack='RA',score=i) for i in range(4)]
    rows.append(dict(rows[0],attack='GA'))
    with pytest.raises(ValueError,match='panels differ'):summarize(rows)


def test_streaming_sums_preserve_order_and_normalizers():
    import torch
    from fedgfm_privacy.core.streaming import StreamingSum,StreamingSites
    from fedgfm_privacy.core.training import average
    updates=[{'p':torch.tensor([i/7.,i*i/13.],dtype=torch.float32)} for i in range(7)]
    grouping={(str(i%2),str(i)):[None]*(i+1) for i in range(7)}
    stream=StreamingSites(grouping,{'local_training_unit':'site'},{});total=StreamingSum()
    for i,u in enumerate(updates):stream.add(str(i%2),u,i+1);total.append(u)
    for site,u in stream.items():
        indices=[i for i in range(7) if str(i%2)==site]
        expected=average([updates[i] for i in indices],[i+1 for i in indices])
        assert torch.equal(u['p'],expected['p'])
    assert torch.equal(total.total['p'],sum(u['p'] for u in updates))


def test_report_refuses_to_start_missing_training(tmp_path,monkeypatch):
    from fedgfm_privacy.public import report
    config=tmp_path/'config.json';common.save(config,{'output':str(tmp_path/'missing_run')})
    monkeypatch.setattr(experiments,'final_plan',lambda *args:[{'config':str(config)}])
    with pytest.raises(ValueError,match='training is incomplete'):
        report.report(tmp_path,{}, {})


def test_run_all_does_not_activate_model_before_configuration(tmp_path,monkeypatch):
    from fedgfm_privacy.public import cli
    setup.initialize(tmp_path/'workspace',['hyenadna-small'],'cpu')
    def premature(_):raise AssertionError('A model runtime was activated before preparation')
    monkeypatch.setattr(cli,'activate_model_runtime',premature)
    stages=[]
    monkeypatch.setattr(cli,'execute',lambda stage,*args:stages.append(stage))
    cli.main(['run-all','--workspace',str(tmp_path/'workspace')])
    assert stages==['run-all']


def test_sequence_controls_use_current_model_without_legacy_representative(tmp_path, monkeypatch):
    from fedgfm_privacy.public import alleles
    from fedgfm_privacy.core import conditional_controls
    calls = []
    monkeypatch.setattr(conditional_controls, 'run_allele_controls',
                        lambda paths, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(alleles, '_verify_phase', lambda folder: None)
    settings = {'models': ['dnabert2'], 'protocol': {'representatives': [], 'final_seeds': [42]}}
    alleles.run(tmp_path, settings, {}, phase='pretrained')
    assert len(calls) == 1
    assert calls[0]['models'] == ['dnabert2'] and calls[0]['plan_root'] == tmp_path / 'plan'


@pytest.mark.parametrize('operation', ['validation', 'score', 'gradient'])
def test_nonfinite_native_evaluation_stops_instead_of_exporting_scores(operation):
    from fixture_native_adapter import FixtureAdapter
    from fedgfm_privacy.core import training
    config = dict(device='cpu', seed=42, backbone='fixture', defense='none')
    row = dict(candidate_id='q', donor_id='d', site='s', family='GSFM', member=1,
               split='train', features=[1, 2, 3], label=0)
    adapter = FixtureAdapter(config, [row])
    adapter.loss = lambda model, candidate: next(model.parameters()).sum() * float('nan')
    with pytest.raises(FloatingPointError, match='Non-finite'):
        if operation == 'validation':
            training.validation_loss(adapter, [row], config)
        elif operation == 'score':
            training.score_candidates(adapter, [row], config, round_num=50)
        else:
            training.gradients(adapter, row, config)


def test_hyperparameters_come_from_policy_files(tmp_path):
    policy=common.load(common.REPOSITORY/'configs/protocol.json')
    policy.update(rounds=7,checkpoints=[7],batch_size=2,local_epochs=3,weight_decay=.1,gradient_clip=1.,
                  final_seeds=[7],final_epsilon=16,model_batch_sizes={'hyenadna-small':1})
    policy_file=tmp_path/'policy.json';common.save(policy_file,policy)
    reference=common.load(common.REPOSITORY/'configs/reproduction.json')
    reference['models']['hyenadna-small']['learning_rate']=5e-5
    reference_file=tmp_path/'reference.json';common.save(reference_file,reference)
    root=tmp_path/'work'
    setup.initialize(root,['hyenadna-small'],'cpu',policy=policy_file,reproduction=reference_file)
    settings=common.load(root/'experiment.json');paths=common.load(root/'paths.json')
    assert settings['protocol']['rounds']==7 and paths['rounds']==7 and paths['checkpoints']==[7]
    assert paths['seeds']==[7] and paths['epsilons']==policy['epsilon_grid']
    assert common.load(root/'reproduction.json')['models']['hyenadna-small']['learning_rate']==5e-5
    assert experiments.reference_file(root)==root/'reproduction.json'
    assert setup.batch_size(settings['protocol'],'hyenadna-small')==1
    assert setup.batch_size(settings['protocol'],'hyenadna-medium')==2


@pytest.mark.parametrize('change',[
    {'rounds':0},{'batch_size':0},{'local_epochs':-1},{'weight_decay':-1},{'gradient_clip':0},
    {'checkpoints':[1]},{'final_seeds':[1,2]},{'final_epsilon':3},{'primary_methods':[]},
    {'target_data_used_for_selection':True},{'test_utility_used_for_selection':True},
    {'model_batch_sizes':{'not-a-model':4}}])
def test_invalid_policy_is_rejected(change):
    policy=common.load(common.REPOSITORY/'configs/protocol.json');policy.update(change)
    catalog=common.load(common.REPOSITORY/'configs/models.json')
    with pytest.raises(ValueError):setup.validate_policy(policy,catalog)


def test_default_policy_is_valid():
    catalog=common.load(common.REPOSITORY/'configs/models.json')
    setup.validate_policy(common.load(common.REPOSITORY/'configs/protocol.json'),catalog)


def test_full_mode_unfreezes_every_parameter_and_rejects_legacy_name():
    import torch
    from fedgfm_privacy.core.adapters import build_adapter,named_parameters
    rows=[dict(features=[1.,2.,3.],label=0)]
    config=dict(adapter='tiny',device='cpu',finetuning_mode='full',lora=None,trainable_regex=None)
    adapter=build_adapter(config,rows)
    assert all(p.requires_grad for _,p in named_parameters(adapter.model))
    assert adapter.metadata()['adapter']=='synthetic_tiny' and adapter.finetuning_mode=='full'
    with pytest.raises(ValueError,match='must be full'):build_adapter({**config,'finetuning_mode':'full_parameters'},rows)
    with pytest.raises(ValueError,match='LoRA'):build_adapter({**config,'trainable_regex':'bias'},rows)


def _contract_fixture(tmp_path,policy_change):
    policy=setup.validate_policy({**common.load(common.REPOSITORY/'configs/protocol.json'),**policy_change})
    root=tmp_path/'ws';work=root/'study';model='hyenadna-small'
    common.save(root/'paths.json',{'work_root':str(work)});common.save(root/'DEFENSE_SELECTION.json',{'defenses':{}})
    selection=tmp_path/'reference.json';common.save(selection,{'models':{model:{'learning_rate':3e-5}}})
    for branch in experiments.BRANCHES:
        common.save(work/'branch_configs'/model/(branch+'.json'),dict(backbone=model,adapter='gsfm',
            model_tuning_root=str(work/'tuning'),lora=None,trainable_regex=None,dp=dict(epsilon=4,clip_norm=1.)))
    branches={b:dict(lr=3e-5,selection_file=str(selection),selection_sha256=common.digest(selection)) for b in experiments.BRANCHES}
    common.save(root/'CONTRACT.json',dict(models={model:dict(branches=branches)},protocol=policy,
        paths_sha256=common.digest(root/'paths.json'),code_sha256=common.source_hashes()))
    return root,{'work_root':str(work)},model


def test_jobs_follow_policy_and_require_config_rejects_drift(tmp_path):
    change=dict(rounds=5,checkpoints=[5],batch_size=2,local_epochs=3,weight_decay=.05,gradient_clip=1.5,final_seeds=[7])
    root,paths,model=_contract_fixture(tmp_path,change)
    job=experiments.job_config(root,paths,model,'donor_matched','none',7,'target','matched')
    config=common.load(job)
    assert (config['rounds'],config['batch_size'],config['local_epochs'],config['weight_decay'],config['gradient_clip'],
            config['finetuning_mode'])==(5,2,3,.05,1.5,'full')
    experiments.require_config(config)
    for key,bad in (('rounds',50),('batch_size',4),('local_epochs',1),('weight_decay',.01),('gradient_clip',None),
                    ('finetuning_mode',None)):
        drifted=dict(config,**{key:bad})
        common.save(job,drifted)  # keep the immutable-job comparison satisfied
        with pytest.raises(ValueError):experiments.require_config(drifted)
        common.save(job,config)


def _utility_script():
    import importlib.util
    spec=importlib.util.spec_from_file_location('prepare_gsfm_utility',common.REPOSITORY/'scripts/prepare_gsfm_utility.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def _synthetic_task(task,suite,classes,per_class=1500,chromosomes=('2','3','4')):
    import random
    rng=random.Random(task);rows=[]
    for label in classes:
        for i in range(per_class):
            chrom=chromosomes[i%len(chromosomes)];start=1_000_000+i*5000+int(label)*10
            sequence=''.join(rng.choice('ACGT') for _ in range(60))
            rows.append(dict(task=task,label=label,sequence=sequence,chromosome='chr'+chrom,start=start,end=start+60,
                official_split='train' if i%5 else 'test',source_id=f'{task}:{label}:{i}',
                candidate_id=f'utility:{task}:{label}:{i}',suite=suite))
    return rows


def test_utility_freeze_handles_multiclass_pair_tasks_and_privacy_chromosome():
    module=_utility_script()
    records=(_synthetic_task('nt_binary','nucleotide_transformer',['0','1'])
             +_synthetic_task('nt_three_class','nucleotide_transformer',['0','1','2'])
             +_synthetic_task('clinvar','clinvar',['0','1'],chromosomes=('1','2','3')))
    for row in records:
        if row['task']=='clinvar':row['ref_sequence']=row['sequence'][::-1]
    selected,report=module.freeze_records(records,{'1'},train_cap=200,eval_cap=100)
    assert report['tasks']==['clinvar','nt_binary','nt_three_class']
    assert all(r['chromosome']!='1' for r in selected) and report['excluded']['privacy_chromosome']>0
    assert all('ref_sequence' in r for r in selected if r['task']=='clinvar')
    counts={(t,l,s):n for t,l,s,n in report['selected_counts']}
    assert {l for t,l,s in counts if t=='nt_three_class'}=={'0','1','2'}
    assert all(n==(200 if s=='train' else 100) for (t,l,s),n in counts.items())
    from fedgfm_privacy.core.utility_contract import validate_manifest
    validate_manifest(selected,[])
    groups={}
    for r in selected:
        assert groups.setdefault(r['group_id'],r['evaluation_split'])==r['evaluation_split']


def test_utility_freeze_names_a_task_that_is_too_small():
    module=_utility_script()
    records=_synthetic_task('tiny','nucleotide_transformer',['0','1'],per_class=40)
    with pytest.raises(ValueError,match='tiny'):module.freeze_records(records,set(),train_cap=200,eval_cap=100)


def test_variant_records_are_encoded_as_reference_plus_change():
    import torch
    from fedgfm_privacy.core.utility import encode_record
    class Adapter:
        def encode(self,row):return torch.tensor([[float(len(row['sequence'])),float(row['sequence'].count('A'))]])
    plain=encode_record(Adapter(),dict(sequence='AAAC'))
    assert plain.tolist()==[[4.,3.]]
    pair=encode_record(Adapter(),dict(sequence='AAAA',ref_sequence='AACC'))
    assert pair.tolist()==[[4.,2.,0.,2.]]


@pytest.mark.parametrize('change',[{'utility_suites':[]},{'utility_suites':['unknown']},{'utility_nt_tasks':['nope']},
                                   {'utility_train_cap':0}])
def test_invalid_utility_options_are_rejected(change):
    policy=common.load(common.REPOSITORY/'configs/protocol.json');policy.update(change)
    with pytest.raises(ValueError):setup.validate_policy(policy)


def test_nt_and_clinvar_suites_are_selectable():
    policy=common.load(common.REPOSITORY/'configs/protocol.json')
    policy.update(utility_suites=['genomic_benchmarks','nucleotide_transformer','clinvar'],utility_nt_tasks=['promoter_tata'])
    assert setup.validate_policy(policy)['utility_nt_tasks']==['promoter_tata']


def test_nt_collector_reads_pinned_parquet_and_coordinates(tmp_path,monkeypatch):
    pytest.importorskip('pyarrow');huggingface_hub=pytest.importorskip('huggingface_hub')
    import pandas as pd
    module=_utility_script();calls=[]
    def fake(repo,filename,*,repo_type,revision,local_dir):
        calls.append((repo,filename,revision))
        task,split=filename.split('/');path=Path(local_dir)/task/split;path.parent.mkdir(parents=True,exist_ok=True)
        pd.DataFrame({'sequence':['acgtn'*4],'name':['chr5:100-120|1'],'label':[1],'task':[task]}).to_parquet(path)
        return str(path)
    monkeypatch.setattr(huggingface_hub,'hf_hub_download',fake)
    records,info=module.collect_nucleotide_transformer(tmp_path,['promoter_tata'])
    assert [c[1] for c in calls]==['promoter_tata/train.parquet','promoter_tata/test.parquet']
    assert all(c[2]==module.NT_REVISION for c in calls)
    assert records[0]['chromosome']=='chr5' and (records[0]['start'],records[0]['end'])==(100,120)
    assert records[0]['sequence']=='ACGTN'*4 and records[0]['label']=='1' and records[0]['suite']=='nucleotide_transformer'
    with pytest.raises(ValueError,match='Unknown'):module.collect_nucleotide_transformer(tmp_path,['not_a_task'])


def test_clinvar_collector_builds_ref_alt_windows_from_reference(tmp_path,monkeypatch):
    pysam=pytest.importorskip('pysam');import gzip,random
    module=_utility_script();module.CLINVAR_WINDOW=16
    rng=random.Random(1);genome=''.join(rng.choice('ACGT') for _ in range(200))
    archive=tmp_path/'hg38'/'hg38.fa.gz';archive.parent.mkdir()
    with gzip.open(archive,'wt') as stream:stream.write('>chr2\n'+genome+'\n')
    archive.with_name(archive.name+'.origin.json').write_text('{"sha256":"abc"}')
    ref=genome[49];alt='A' if ref!='A' else 'C';wrong='A' if genome[99]!='A' else 'C'
    csv=tmp_path/'clinvar.csv'
    csv.write_text('CHROM,POS,REF,ALT,INT_LABEL,split\n'
                   f'chr2,50,{ref},{alt},1,train\nchr2,100,{wrong},{alt},0,test\nchr2,3,A,C,0,train\nchr2,60,AC,A,0,train\n')
    monkeypatch.setattr(module,'fetch',lambda url,path,maximum:csv if path.name.endswith('.csv') else archive)
    records,info=module.collect_clinvar(tmp_path)
    assert len(records)==1 and info['clinvar_skipped_before_freeze']=={'reference_allele_mismatch':1,'window_outside_chromosome':1,'not_a_single_nucleotide_variant':1}
    row=records[0];assert row['ref_sequence']==genome[41:57] and row['sequence'][8]==alt and row['ref_sequence'][8]==ref
    assert row['sequence'][:8]==row['ref_sequence'][:8] and row['label']=='1' and row['chromosome']=='chr2'
