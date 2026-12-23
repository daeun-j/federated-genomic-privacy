"""Checkpoint controls, DP grids, and utility-matched comparisons."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .io import read_records, write_json, write_records


def checkpoint_control(config, checkpoint, candidates, *, control_name='original'):
    """Score one checkpoint; GA/GD require an observed nonzero training transition."""
    import torch
    from .adapters import build_adapter
    from .training import load_parameters, score_candidates
    state = torch.load(checkpoint, map_location='cpu')
    config = {**config, **state.get('config', {}), 'device': config['device']}
    from .protocol import verify_inputs
    verify_inputs(config)
    torch.manual_seed(config['seed'])
    rows = read_records(config['manifest'])
    adapter = build_adapter(config, rows)
    load_parameters(adapter.model, state['trainable_parameters'])
    before = state.get('previous_parameters')
    return score_candidates(adapter, candidates, config, round_num=int(state['round']),
                            before=before, after=state['trainable_parameters'],
                            uploads=state.get('client_uploads'), control=control_name)


def write_sweep(base, output, *, epsilons=(0.5, 1, 2, 4, 8, 16, 20), seeds=(42, 123, 2024),
                rounds=None, include_local=True, selected_defenses=None):
    """Write runnable configurations, preserving one manifest across all settings."""
    from ..defenses import targeted_defense_defaults
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    planned = []
    endpoint_rounds = rounds or [base['rounds']]
    for round_count in endpoint_rounds:
        defenses = [('none', None), ('advsmooth', None), ('leakage_filter', None)]
        defenses += [(mode, float(eps)) for mode in ('donor_cdp', 'donor_ldp')
                     if mode != 'donor_ldp' or include_local for eps in epsilons]
        if selected_defenses is not None:
            allowed = {'none', 'advsmooth', 'leakage_filter', 'donor_cdp', 'donor_ldp'}
            if set(selected_defenses) - allowed:
                raise ValueError('Unsupported defense in sweep')
            defenses = [(method, eps) for method, eps in defenses if method in selected_defenses]
        for defense, epsilon in defenses:
            for seed in seeds:
                config = copy.deepcopy(base)
                config.update(defense=defense, seed=int(seed), rounds=int(round_count),
                              evaluate_rounds=[int(round_count)], local_training_unit='donor')
                if defense in {'none', 'donor_cdp', 'donor_ldp'}:
                    config.pop('defense_kwargs', None)
                elif defense == 'advsmooth':
                    config['defense_kwargs'] = {**targeted_defense_defaults(defense),
                                                **base.get('advsmooth_kwargs', {})}
                else:
                    config['defense_kwargs'] = {**targeted_defense_defaults(defense),
                                                **base.get('leakage_filter_kwargs', {})}
                tag = f'{defense}_eps{epsilon}_r{round_count}_s{seed}'
                config['experiment_id'] = f'{defense}_eps{epsilon}_r{round_count}'
                config['output'] = str((output / 'runs' / tag).resolve())
                if epsilon is not None:
                    config['dp'] = {**base['dp'], 'epsilon': epsilon,
                                    'public_normalizer': base['public_normalizer']}
                destination = output / 'configs' / (tag + '.json')
                write_json(destination, config)
                planned.append({'config': str(destination.resolve()), 'defense': defense,
                                'epsilon': epsilon, 'seed': seed, 'rounds': round_count,
                                'status': 'planned_not_executed'})
    write_records(output / 'plan.csv', planned)
    return planned


def utility_matched(rows, *, tolerance=0.01):
    """Select DP comparators by held-out utility only, without reading attack metrics.

    Input requires family, backbone, seed, defense, epsilon, utility, utility_metric,
    split=validation and config_id. Selection is repeated for each proposed method.
    utility is always higher-is-better in the declared original metric units.
    """
    if any(r.get('split') != 'validation' for r in rows):
        raise ValueError('Utility matching must use validation utility, never final test results')
    results = []
    for target in rows:
        if target['defense'] not in {'advsmooth', 'leakage_filter'}:
            continue
        same = lambda r: all(str(r[k]) == str(target[k]) for k in ('family', 'backbone', 'seed', 'utility_metric')) and all(
            str(r.get(k,''))==str(target.get(k,'')) for k in (
                'tasks','training_protocol','round','training_donor_fraction','utility_input_sha256','local_epochs'))
        candidates = [r for r in rows if same(r) and r['defense'] in {'donor_cdp', 'donor_ldp'}
                      and abs(float(r['utility']) - float(target['utility'])) <= tolerance]
        for mode in ('donor_cdp', 'donor_ldp'):
            valid = [r for r in candidates if r['defense'] == mode]
            selected = min(valid, key=lambda r: float(r['epsilon'])) if valid else None
            results.append({'target_config': target['config_id'], 'dp_mode': mode,
                            'matched_config': selected['config_id'] if selected else '',
                            'status': 'matched' if selected else 'no_match_within_tolerance',
                            'tolerance': tolerance, 'utility_metric': target['utility_metric'],
                            'family': target['family'], 'backbone': target['backbone'], 'seed': target['seed'],
                            'training_protocol': target.get('training_protocol', ''),
                            'round':target.get('round',''),
                            'training_donor_fraction':target.get('training_donor_fraction',1.),
                            'target_validation_utility': float(target['utility']),
                            'matched_validation_utility': float(selected['utility']) if selected else None,
                            'matched_epsilon': float(selected['epsilon']) if selected else None,
                            'matched_DP_clip_norm': selected.get('clip_norm') if selected else None,
                            'matched_DP_learning_rate': selected.get('learning_rate') if selected else None,
                            'matched_DP_selection_sha256': selected.get('DP_selection_sha256','') if selected else '',
                            'utility_difference': float(selected['utility']) - float(target['utility']) if selected else None})
    return results
