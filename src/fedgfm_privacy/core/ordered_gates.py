"""Fail-closed prerequisites for the ordered experiment, not score thresholds."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from .io import read_records,sha256


def original_binding(config):
    fields=('adapter','backbone','checkpoint_path','max_tokens','lora','trainable_regex',
        'query_seed','expected_native_summary_sha256','gene_column','vocab_path','gene_median_path','model_args_path')
    value={key:config.get(key) for key in fields}
    if 'finetuning_mode' in config:
        value['finetuning_mode']=config['finetuning_mode']
    source=config.get('native_source_manifest',config['manifest'])
    value['original_source_manifest_sha256']=sha256(source)
    value['seed']=config['seed']
    preflight=Path(config.get('native_preflight_file',''))
    value['checkpoint_file_sha256']=(json.loads(preflight.read_text()).get('checkpoint_file_sha256')
        if preflight.is_file() else None)
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def require_pretrained(config):
    root=Path(config['pretrained_control_root'])/config['backbone']/('seed_'+str(config['seed']))
    marker=root/'control.json'
    if not marker.is_file():raise ValueError('Run the original pretrained control before FL: '+str(marker))
    saved=json.loads(marker.read_text())
    if (config.get('defense_tuning_trial') or config.get('dp_tuning_trial') or config.get('model_tuning_trial')) and saved.get('control_cohort')!='shadow':
        raise ValueError('Auxiliary tuning needs an auxiliary-only original checkpoint control')
    if (saved.get('optimizer_steps')!=0 or saved.get('original_input_binding')!=original_binding(config)
            or saved.get('score_sha256')!=sha256(root/'scores.csv')):
        raise ValueError('Original pretrained control is stale or bound to different native inputs')
    rows=read_records(root/'scores.csv')
    if not rows or any(r['attack']!='RA' or int(r['round'])!=0 for r in rows):
        raise ValueError('Original control must contain actual round-zero RA, never invented GA/GD')
    # Chance-level negative-control performance is not a completion gate; data and
    # seeds are never chosen to make a control look good.


def require_utility(config):
    from .utility_contract import validate_manifest
    family='GSFM' if config['adapter']=='gsfm' else 'GEFM'
    manifest=Path(config['utility_manifests'][family]);ready=manifest.parent/'READY.json'
    if not manifest.is_file() or not ready.is_file():
        raise ValueError('Actual labelled downstream raw data must be prepared first: '+str(manifest))
    status=json.loads(ready.read_text())
    if status.get('status')!='actual_labelled_raw_utility_ready' or status.get('manifest_sha256')!=sha256(manifest):
        raise ValueError('Utility readiness record is missing, stale, or metadata-only')
    expected=config.get('expected_utility_manifest_sha256',{}).get(family)
    if expected and sha256(manifest)!=expected:raise ValueError('Utility inputs changed after the plan was frozen')
    for path,digest in status.get('raw_sources_sha256',{}).items():
        if sha256(path)!=digest:raise ValueError('Utility raw source changed: '+path)
    source=read_records(config.get('native_source_manifest',config['manifest']))
    return validate_manifest(read_records(manifest),source)


def require_training_inputs(config):
    if config.get('ordered_stages_required'):
        require_utility(config);require_pretrained(config)
        ledger=config['defense_parameter_ledger']
        if sha256(ledger)!=config['expected_defense_parameter_ledger_sha256']:
            raise ValueError('Frozen defense parameter provenance changed')
        report=json.loads(Path(ledger).read_text())
        selection_config=config
        if config.get('exposure_control_trial'):
            from .exposure_control import require_trial as require_exposure,reference_config
            require_exposure(config);selection_config=reference_config(config)
        for filename,digest in report['implementation_sha256'].items():
            if sha256(Path(__file__).parents[1]/filename)!=digest:
                raise ValueError('Defense implementation changed after settings were frozen')
        if config.get('public_contract'):
            from ..public.experiments import require_config as require_public_config
            require_public_config(config)
            return
        if config.get('lean48_contract'):
            from .lean48_gate import require_lean_config
            require_lean_config(config)
            return
        if config.get('model_search_required'):
            if (sha256(config['model_search_policy_file'])!=config['expected_model_search_policy_sha256']
                    or report.get('model_search_policy_sha256')!=config['expected_model_search_policy_sha256']
                    or report.get('model_selection_implementation_sha256')!=sha256(Path(__file__).with_name('model_tuning.py'))):
                raise ValueError('Model LR search implementation/policy differs from its ledger')
            if config.get('model_tuning_trial'):
                from .model_tuning import require_trial as require_model_trial
                require_model_trial(config);return
            from .model_tuning import require_config
            require_config(selection_config)
        if config.get('dp_search_required'):
            if (sha256(config['dp_search_policy_file'])!=config['expected_dp_search_policy_sha256']
                    or report.get('dp_search_policy_sha256')!=config['expected_dp_search_policy_sha256']
                    or report.get('dp_selection_implementation_sha256')!=sha256(Path(__file__).with_name('dp_tuning.py'))):
                raise ValueError('DP search implementation/policy differs from its ledger')
        if config.get('defense_search_required'):
            from .defense_tuning import require_trial,require_selection
            if (sha256(config['defense_search_policy_file'])!=config['expected_defense_search_policy_sha256']
                    or report.get('search_policy_sha256')!=config['expected_defense_search_policy_sha256']
                    or report.get('selection_implementation_sha256')!=sha256(Path(__file__).with_name('defense_tuning.py'))):
                raise ValueError('Defense search implementation/policy differs from its ledger')
            if config.get('defense_tuning_trial'):
                require_trial(config)
            elif config.get('dp_tuning_trial'):
                from .dp_tuning import require_trial as require_dp_trial
                require_dp_trial(config)
            else:
                from .dp_tuning import selection_base
                selected_config=(selection_base(selection_config) if config.get('dp_search_required')
                    and config['defense'] in {'donor_cdp','donor_ldp'} else selection_config)
                result=require_selection(selected_config,config['training_protocol'])
                from .defense_tuning import selection_path
                if Path(config['defense_selection_file']).resolve()!=selection_path(config,config['training_protocol']).resolve():
                    raise ValueError('Defense selection file points outside the matched backbone/protocol')
                if sha256(config['defense_selection_file'])!=config['expected_defense_selection_sha256']:
                    raise ValueError('Frozen defense parameter selection changed')
                if config['defense'] in {'leakage_filter','advsmooth'} and config['defense_kwargs']!=result['settings'][config['defense']]:
                    raise ValueError('Target/shadow defense parameters differ from the auxiliary-selected setting')
                if config.get('dp_search_required'):
                    if config['defense'] in {'donor_cdp','donor_ldp'}:
                        from .dp_tuning import require_final_config
                        require_final_config(config)
                    elif config['training_protocol']=='donor_matched' and config.get('learning_rate')!=config['dp_search_base_learning_rate']:
                        raise ValueError('Non-DP run learning rate differs from the frozen LF/AS search protocol')
        elif config['defense'] in {'leakage_filter','advsmooth'}:
            from ..defenses import targeted_defense_defaults
            if config.get('defense_kwargs')!=targeted_defense_defaults(config['defense']):
                raise ValueError('Ordered fixed-choice defense differs from parameter ledger')
