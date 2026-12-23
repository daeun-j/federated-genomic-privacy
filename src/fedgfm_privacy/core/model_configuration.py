"""Configured-backbone plans with an untouched primary100-member GSFM ROC."""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import json
from pathlib import Path

from .io import read_records,write_records,write_json,sha256
from .native_preflight import validate_rows
from .data import nested_training_subset
from ..defenses import targeted_defense_defaults
from .defense_registry import validate_primary, ACCOUNTED_DP


def configure(paths, repository, selected=None):
    work=Path(paths['work_root']).resolve();repository=Path(repository)
    data_root=Path(paths['data_root']).resolve()
    result=[];issues=[]
    prefix=paths.get('source_path_prefix','')
    derived={}
    for family,relative in paths['arms'].items():
        source=data_root/relative
        binding=source/'run_binding.json'
        if not binding.is_file():
            issues.append({'family':family,'status':'missing_actual_raw_freeze','path':str(binding)})
            continue
        saved=json.loads(binding.read_text())
        if sha256(source/'candidates.jsonl.gz')!=saved['manifest_sha256']:
            raise ValueError('Frozen source manifest changed')
        rows=read_records(source/'candidates.jsonl.gz')
        validate_rows(rows)
        relocations={}
        for row in rows:
            if row.get('h5ad_path') and prefix and row['h5ad_path'].startswith(prefix+'/'):
                old=row['h5ad_path'];new=str(data_root/old[len(prefix)+1:])
                relocations[old]=new;row['h5ad_path']=new
        # A derived server manifest may change paths, never content, people,
        # labels or query budgets. Original freezes remain untouched.
        directory=work/'data'/family.lower()
        manifest=directory/'candidates.jsonl.gz'
        existing=directory/'relocation.json'
        request={'original_manifest_sha256':saved['manifest_sha256'],'relocations':relocations,
                 'source_run_binding_sha256':sha256(binding)}
        if existing.exists():
            previous=json.loads(existing.read_text())
            if any(previous.get(k)!=v for k,v in request.items()) or sha256(manifest)!=previous['derived_manifest_sha256']:
                raise ValueError('Server relocation changed; use a fresh work_root')
        else:
            write_records(manifest,rows)
            write_records(directory/'queries.jsonl.gz',rows)
            people={r['donor_id']:{'donor_id':r['donor_id'],'site':r['site']} for r in rows}
            write_records(directory/'public_roster.jsonl',list(people.values()))
            write_json(existing,{**request,'derived_manifest_sha256':sha256(manifest)})
        derived[family]=(directory,rows)
    bound_utilities=paths.get('utility_manifests',{})
    if paths.get('ordered_stages_required'):
        from .utility_paths import bind_utility
        bound_utilities={family:bind_utility(paths,work,family) for family in paths['utility_manifests']}
    for name,override in paths['models'].items():
        base=json.loads((repository/'configs/backbones'/(name+'.json')).read_text())
        if selected and base['backbone'] not in selected:
            continue
        family='GSFM' if base['adapter']=='gsfm' else 'GEFM'
        if family not in derived:
            result.append({'backbone':base['backbone'],'family':family,'status':'blocked_raw_freeze_missing'})
            continue
        directory,rows=derived[family]
        base.update(override,study_profile='donor_membership_v4',protocol_version=paths.get('protocol_version','2026-10-27-gfv1-scbert'),
            evaluation_mode='retrospective_frozen_attacker_ROC',primary_fpr=.05,secondary_fprs=[.01],
            native_assets_root=paths['native_assets_root'],device=paths['device'],
            manifest=str(directory/'candidates.jsonl.gz'),query_manifest=str(directory/'queries.jsonl.gz'),
            native_source_manifest=str(directory/'candidates.jsonl.gz'),query_seed=1729,
            expected_role_counts=dict(Counter({r['donor_id']:r['split'] for r in rows}.values())),
            batch_size=1,score_policy='fixed_content_queries_no_ROC_interpolation',
            native_preflight_file=str(work/'preflight'/(base['backbone']+'.json')))
        base['utility_all_checkpoints']=bool(paths.get('utility_all_checkpoints',False))
        base['round_adaptive_curves']=bool(paths.get('round_adaptive_curves',False))
        base['planned_training_rounds']=paths['rounds']
        if paths.get('model_search_required'):
            policy=work/'provenance/model_search_policy.json'
            base.update(model_search_required=True,model_tuning_root=str(work/'model_tuning'),
                model_search_policy_file=str(policy),
                expected_model_search_policy_sha256=sha256(policy) if policy.is_file() else None,
                model_search_reference_learning_rate=base.get('learning_rate',1e-4))
        if paths.get('defense_search_required'):
            policy=work/'provenance/defense_search_policy.json'
            base.update(defense_search_required=True,defense_tuning_root=str(work/'tuning'),
                defense_search_policy_file=str(policy),
                tuning_source_query_sha256=sha256(base['query_manifest']),
                expected_defense_search_policy_sha256=sha256(policy) if policy.is_file() else None)
        if paths.get('dp_search_required'):
            policy=work/'provenance/dp_search_policy.json'
            base.update(dp_search_required=True,dp_tuning_root=str(work/'dp_tuning'),
                dp_search_policy_file=str(policy),
                expected_dp_search_policy_sha256=sha256(policy) if policy.is_file() else None,
                dp_search_base_learning_rate=base.get('learning_rate',1e-4),
                dp_search_coarse_epsilons=list(paths['epsilons']),
                dp_search_utility_tolerance=paths['utility_tolerance'][family])
        if paths.get('ordered_stages_required'):
            base.update(ordered_stages_required=True,utility_manifests=bound_utilities,
                pretrained_control_root=str(work/'pretrained_only'))
            base['expected_utility_manifest_sha256']={family:sha256(filename) if Path(filename).is_file() else None
                for family,filename in bound_utilities.items()}
            base['defense_parameter_ledger']=str(work/'provenance/defense_parameter_provenance.json')
            base['expected_defense_parameter_ledger_sha256']=(sha256(base['defense_parameter_ledger'])
                if Path(base['defense_parameter_ledger']).is_file() else None)
        base['expected_manifest_sha256']=sha256(base['manifest'])
        base['expected_query_manifest_sha256']=sha256(base['query_manifest'])
        base['public_normalizer']=paths['public_normalizer'][family]
        base['dp'].update(public_normalizer=base['public_normalizer'],public_roster=str(directory/'public_roster.jsonl'),
                          delta=1e-5,adjacency='add_remove')
        if family=='GEFM':
            summary=(directory/'native_inputs'/base['backbone']/'native_input_summary.json'
                     if paths.get('per_model_native_inputs') else directory/'native_inputs/native_input_summary.json')
            base.update(frozen_native_summary=str(summary),
                cell_microbatch_size=override.get('cell_microbatch_size',1),
                expected_native_summary_sha256=sha256(summary) if summary.is_file() else None,
                gene_column='feature_name' if base['backbone'] in {'scgpt','scbert'} else 'feature_id')
        destination=work/'model_configs'/(base['backbone']+'.json')
        write_json(destination,base)
        result.append({'backbone':base['backbone'],'family':family,'config':str(destination),
                       'status':'configured_native_preflight_pending'})
    write_records(work/'configuration_registry.csv',result)
    write_json(work/'configuration_status.json',{'issues':issues,'models':result,'training_executed':False})
    return result


def make_plan(paths, output, model_configs):
    output=Path(output).resolve()
    if (output/'frozen_protocol.json').exists():
        raise FileExistsError('The v4 experiment plan is immutable; choose a new work root')
    if paths['rounds']<200 or len(set(paths['seeds']))<3 or len(paths['seeds'])!=len(set(paths['seeds'])):
        raise ValueError('Revised production plan requires200rounds and at least three distinct training seeds')
    plans=defaultdict(list);audits=[];hashes={};role_cache={}
    main_defenses=validate_primary(paths.get('main_defenses',('none','leakage_filter','advsmooth')))
    dp_defenses=tuple(paths.get('accounted_dp_defenses',ACCOUNTED_DP))
    if set(dp_defenses)!=set(ACCOUNTED_DP) or len(dp_defenses)!=2:
        raise ValueError('Include both accounted donor central and local DP comparisons')
    def frozen_hash(filename):
        if filename not in hashes:hashes[filename]=sha256(filename)
        return hashes[filename]
    for filename in model_configs:
        base=json.loads(Path(filename).read_text())
        if base.get('model_search_required'):
            from .model_tuning import require_selection as require_model
            require_model(base,'site_fedavg')
            if base['backbone'] in paths['review_models'] or paths['review_models']==['all']:require_model(base,'donor_matched')
        if base.get('defense_search_required'):
            from .defense_tuning import require_selection
            require_selection(base,'site_fedavg')
            if base['backbone'] in paths['review_models'] or paths['review_models']==['all']:
                require_selection(base,'donor_matched')
        if base.get('dp_search_required') and (base['backbone'] in paths['review_models'] or paths['review_models']==['all']):
            from .dp_tuning import require_selection as require_dp
            require_dp(base)
    for filename in model_configs:
        base=json.loads(Path(filename).read_text());rows=read_records(base['manifest'])
        if base.get('ordered_stages_required'):
            from .ordered_gates import require_utility
            from .native_preflight import require_native_preflight
            require_utility(base);require_native_preflight(base)
        validate_rows(rows,base)
        all_queries=read_records(base['query_manifest'])
        family=rows[0]['family']
        review=base['backbone'] in paths['review_models'] or paths['review_models']==['all']
        def add(phase,method,cohort,*,epsilon=None,fraction=1.,manifest=None,queries=None):
            branch='donor_matched' if phase.startswith('dp') else 'site_fedavg'
            for seed in paths['seeds']:
                config=copy.deepcopy(base)
                config.update(seed=int(seed),rounds=paths['rounds'],evaluate_rounds=paths['checkpoints'],
                    defense=method,local_training_unit='donor' if branch=='donor_matched' else 'site',
                    training_protocol=branch,training_donor_fraction=fraction,
                    save_client_uploads=True,learning_rate=base.get('learning_rate',1e-4),local_epochs=1,
                    weight_decay=base.get('weight_decay',.01),
                    defense_kwargs=targeted_defense_defaults(method),
                    manifest=manifest or base['manifest'],query_manifest=queries or base['query_manifest'])
                if config.get('model_search_required'):
                    from .model_tuning import selected_base
                    config=selected_base(config,branch)
                if branch=='site_fedavg':
                    config.pop('public_normalizer',None);config.pop('dp',None)
                elif epsilon is not None:
                    config['dp']['epsilon']=epsilon
                if config.get('defense_search_required'):
                    from .defense_tuning import apply_selection
                    config['defense_kwargs']=apply_selection(config,method,branch)
                if config.get('dp_search_required') and method in ACCOUNTED_DP:
                    from .dp_tuning import apply_selection as apply_dp
                    apply_dp(config,method,epsilon)
                if config['manifest'] not in role_cache:
                    role_by_donor={r['donor_id']:r['split'] for r in read_records(config['manifest'])}
                    role_cache[config['manifest']]=dict(Counter(role_by_donor.values()))
                config['expected_role_counts']=role_cache[config['manifest']]
                config['expected_manifest_sha256']=frozen_hash(config['manifest'])
                config['expected_query_manifest_sha256']=frozen_hash(config['query_manifest'])
                phase_id='exposure' if phase=='exposure' else 'size' if phase=='size' else 'dp' if phase.startswith('dp') else 'main'
                config['experiment_id']=f'{phase_id}_{branch}_{method}_eps{epsilon}_f{fraction:g}'
                tag=f"{phase}/{base['backbone']}/{method}_eps{epsilon}_f{fraction:g}_s{seed}_{cohort}"
                config['output']=str(output/'runs'/tag)
                destination=output/'configs'/(tag.replace('/','__')+'.json')
                if phase=='exposure':
                    from . import exposure_control
                    from .defense_tuning import stable
                    policy=paths['exposure_control'];exposure_control.validate_policy(policy)
                    config.update(rounds=policy['rounds'],local_epochs=policy['local_epochs'],
                        evaluate_rounds=[policy['rounds']],cohort=cohort,exposure_control_trial=True,
                        exposure_control_settings=policy,expected_exposure_control_sha256=stable(policy),
                        expected_exposure_implementation_sha256=sha256(exposure_control.__file__),
                        exposure_config_file=str(destination),exposure_plan_file=str(output/'exposure_plan.csv'))
                write_json(destination,config)
                plans[phase].append({'config':str(destination),'cohort':cohort,'backbone':base['backbone'],
                    'family':family,'defense':method,'seed':seed,'training_protocol':branch,
                    'fraction':fraction,'status':'planned_not_executed'})
                if phase=='exposure':plans[phase][-1]['sha256']=sha256(destination)
        for method in main_defenses:
            add('main',method,'target');add('shadow',method,'shadow')
        if not review:
            continue
        if paths.get('exposure_control'):
            for cohort in ('target','shadow'):add('exposure','none',cohort)
        fractions=paths['size_fractions']
        roles=('train','shadow_train')
        anchor=nested_training_subset(rows,min(fractions),roles=roles,validator=validate_rows)
        anchor_people={r['donor_id'] for r in anchor if r['split'] in roles}
        fixed=[r for r in all_queries if r['split'] not in roles or r['donor_id'] in anchor_people]
        query=output/'datasets'/(base['backbone']+'_size_fixed_queries.jsonl.gz')
        write_records(query,fixed)
        for fraction in fractions:
            subset=nested_training_subset(rows,fraction,roles=roles,validator=validate_rows)
            manifest=output/'datasets'/(base['backbone']+f'_size_f{fraction:g}.jsonl.gz')
            write_records(manifest,subset)
            counts=Counter({r['donor_id']:r['split'] for r in subset}.values())
            audits.append({'backbone':base['backbone'],'fraction':fraction,'actual_training_donors':counts['train'],
                'actual_shadow_training_donors':counts['shadow_train'],
                'fixed_evaluated_members':len({r['donor_id'] for r in fixed if r['split']=='train'}),
                'fixed_nonmembers':len({r['donor_id'] for r in fixed if r['split']=='holdout'}),
                'main100pct_uses_all100_GSFM_members_not_the_size_anchor':True})
            for method in main_defenses:
                for cohort in ('target','shadow'):
                    add('size',method,cohort,fraction=fraction,manifest=str(manifest),queries=str(query))
        for method in main_defenses:
            add('dp',method,'target');add('dp_shadow',method,'shadow')
        for method in dp_defenses:
            epsilons=paths['epsilons']
            if base.get('dp_search_required'):
                from .dp_tuning import require_selection as require_dp
                epsilons=[r['epsilon'] for r in require_dp(base)['modes'][method]]
            for epsilon in epsilons:
                add('dp',method,'target',epsilon=epsilon);add('dp_shadow',method,'shadow',epsilon=epsilon)
    if any(sha256(filename)!=digest for filename,digest in hashes.items()):
        raise ValueError('An input manifest changed while the v4 plan was being frozen')
    for phase,entries in plans.items():write_records(output/(phase+'_plan.csv'),entries)
    write_records(output/'all_plan.csv',[r for entries in plans.values() for r in entries])
    write_records(output/'dataset_size_audit.csv',audits)
    write_json(output/'frozen_protocol.json',{'paths_and_settings':paths,
        'primary_metric':'donor_TPR_at_empirical_FPR_le_5pct','secondary_metric':'donor_TPR_at_empirical_FPR_le_1pct',
        'original_direction_AUROC_and_CI_required':True,'count_precision_guarantee_claimed':False,
        'run_counts':{k:len(v) for k,v in plans.items()},'status':'planned_not_executed',
        'defense_hyperparameters':'auxiliary-selected per backbone/protocol, locked before target training'
            if paths.get('defense_search_required') else 'fixed manuscript defaults, not selected using target scores',
        'DP_selection':'validation downstream utility only; no_match is a result, not interpolated',
        'DP_C_LR_and_refined_epsilons':'shadow-only screen/full-budget refit, frozen before target training'
            if paths.get('dp_search_required') else 'legacy_fixed_C_LR_epsilon_sweep',
        'site_fedavg_and_donor_matched_branches_must_remain_separate':True})
    return plans
