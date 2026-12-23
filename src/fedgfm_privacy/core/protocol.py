"""Stable protocol identities shared by runs, controls and shadow attackers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .io import sha256


def fingerprint(config):
    fields = ('adapter', 'backbone', 'checkpoint_path', 'vocab_path', 'gene_median_path',
              'model_args_path', 'objective', 'max_tokens', 'lora', 'trainable_regex',
              'defense', 'defense_kwargs', 'rounds', 'evaluate_rounds', 'local_epochs',
              'learning_rate', 'weight_decay', 'gradient_clip', 'finetuning_mode', 'batch_size', 'local_training_unit', 'public_normalizer',
              'dp', 'training_protocol', 'query_seed', 'score_policy', 'study_profile', 'final_policy',
              'verified_donor_crosswalk_sha256', 'expected_model_provenance_sha256', 'final_auxiliary_sha256',
              'evaluation_mode', 'primary_fpr', 'secondary_fprs', 'native_source_manifest',
              'expected_native_summary_sha256', 'protocol_version','cell_microbatch_size',
              'ordered_stages_required','utility_manifests','pretrained_control_root',
              'expected_utility_manifest_sha256','expected_defense_parameter_ledger_sha256',
              'utility_all_checkpoints','round_adaptive_curves','defense_search_required',
              'expected_defense_search_policy_sha256','expected_defense_selection_sha256',
              'defense_tuning_trial','tuning_arm_id','tuning_stage',
              'dp_search_required','expected_dp_search_policy_sha256','dp_search_base_learning_rate',
              'dp_search_coarse_epsilons','dp_search_utility_tolerance','expected_dp_selection_sha256',
              'dp_selected_arm_id','dp_tuning_trial','dp_tuning_arm_id','dp_tuning_stage',
              'model_search_required','expected_model_search_policy_sha256','model_search_reference_learning_rate',
              'expected_model_selection_sha256','selected_model_learning_rate',
              'model_tuning_trial','model_tuning_arm_id','model_tuning_stage',
              'exposure_control_trial','expected_exposure_control_sha256','expected_exposure_implementation_sha256',
              'public_contract_sha256','public_selection_sha256','public_phase')
    value = {k: config.get(k) for k in fields}
    if 'finetuning_mode' in config:
        value['finetuning_mode'] = config['finetuning_mode']
    for key in ('manifest', 'query_manifest'):
        value[key + '_sha256'] = sha256(config[key]) if config.get(key) and Path(config[key]).is_file() else None
    roster = config.get('dp', {}).get('public_roster')
    value['public_roster_sha256'] = sha256(roster) if roster and Path(roster).is_file() else None
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def training_protocol(config):
    return config.get('training_protocol', 'site_fedavg' if config.get('local_training_unit') == 'site'
                      else 'donor_matched')


def verify_inputs(config):
    if config.get('expected_public_roster_sha256'):
        if sha256(config['dp']['public_roster']) != config['expected_public_roster_sha256']:
            raise ValueError('Frozen public donor roster changed after planning')
    for key in ('manifest', 'query_manifest'):
        expected = config.get('expected_' + key + '_sha256')
        if expected and sha256(config[key]) != expected:
            raise ValueError(f'Frozen {key} changed after planning; use a new protocol/run directory')
    if config.get('final_identity_file') and sha256(config['final_identity_file']) != config.get('verified_donor_crosswalk_sha256'):
        raise ValueError('Final donor identity evidence changed after planning')
    if config.get('model_provenance_file'):
        marker = Path(config['model_provenance_file'])
        if sha256(marker) != config.get('expected_model_provenance_sha256'):
            raise ValueError('Final pretrained model provenance changed')
        files = json.loads(marker.read_text())['files']
        pairs = files.items() if isinstance(files, dict) else [(r['name'], r['sha256']) for r in files]
        if any(sha256(marker.parent / name) != digest for name, digest in pairs):
            raise ValueError('Final pretrained model weights or source code changed')
        if any(sha256(path) != digest for path, digest in config.get('final_auxiliary_sha256', {}).items()):
            raise ValueError('Final native vocabulary or constructor arguments changed')
