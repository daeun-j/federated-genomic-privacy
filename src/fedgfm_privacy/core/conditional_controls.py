"""Optional GSFM allele diagnostics on fixed original or fine-tuned checkpoints.

Transformed sequences have no newly asserted membership truth. Their score
changes are paired to the original candidate, whose planned/actual role is used
only for pairing and bootstrap stratification. This module never trains a model.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

from .io import read_records, write_records, write_json, sha256


KINDS = {'reference': {'reference'}, 'donor': {'donor_haplotype_swap'},
         'both': {'reference', 'donor_haplotype_swap'}}


def prepare_allele_queries(candidates, source, *, kind='both', seed=1729):
    """Use reference or independent, population-matched validation haplotypes."""
    from .data import sequence_controls
    if kind not in KINDS:
        raise ValueError('Allele kind must be reference, donor or both')
    if not candidates or any(r.get('family') != 'GSFM' for r in candidates):
        raise ValueError('Allele controls require a nonempty GSFM candidate cohort')
    if any(r.get('split') not in {'train', 'holdout'} for r in candidates):
        raise ValueError('Conditional allele queries use target candidates only')
    if len({r['candidate_id'] for r in candidates}) != len(candidates):
        raise ValueError('Repeated original candidate ID')
    if any(not r.get('reference_sequence') for r in candidates):
        raise ValueError('Matched reference FASTA sequence is required')
    pool = [r for r in source if r.get('family') == 'GSFM' and r.get('split') == 'validation'
            and str(r.get('population', '')).strip() not in {'', 'unknown', 'None'}]
    original_people = {r['donor_id'] for r in candidates}
    if original_people & {r['donor_id'] for r in pool}:
        raise ValueError('Replacement donor is not independent of target people')
    controls = sequence_controls(candidates, seed=seed, replacement_pool=pool, match_population=True)
    controls = [r for r in controls if r['control'] in KINDS[kind]]
    by_id = {r['candidate_id']: r for r in candidates}
    output = []
    for row in controls:
        original = by_id[row['paired_candidate_id']]
        if row['control'] == 'donor_haplotype_swap':
            replacements = [r for r in pool if r['donor_id'] == row['replacement_donor_id']
                            and str(r['chromosome']) == str(original['chromosome'])
                            and int(r['start']) == int(original['start'])
                            and int(r['end']) == int(original['end'])
                            and r.get('haplotype') == original.get('haplotype')
                            and r.get('population') == original.get('population')
                            and r['site'] == original['site'] and r['sequence'] == row['sequence']]
            if not replacements:
                raise ValueError('Replacement differs from frozen same-population validation pool')
        item = dict(row)
        for name in ('target_in_training', 'shadow_in_training', 'target_member', 'shadow_member',
                     'observed_member_at_round', 'actual_training_exposures',
                     'actual_donor_candidate_exposures_at_round', 'actual_candidate_exposures_at_round',
                     'package_fingerprint', 'protocol_fingerprint'):
            if name in item:
                item['source_' + name] = item[name]
                item[name] = None
        item.update(member=None, actual_control_membership_truth=None,
                    source_planned_member=int(original['member']),
                    source_planned_role=original['split'],
                    source_sequence_hash=original.get('sequence_hash'), sequence_length=len(row['sequence']),
                    interpretation='paired_score_change_not_new_membership_truth',
                    sequence_hash=hashlib.sha256(row['sequence'].encode()).hexdigest())
        output.append(item)
    available = {(r['paired_candidate_id'], r['control']) for r in output}
    unavailable = []
    for original in candidates:
        for control in sorted(KINDS[kind]):
            if (original['candidate_id'], control) not in available:
                unavailable.append({'candidate_id': original['candidate_id'],
                    'donor_id': original['donor_id'], 'site': original['site'],
                    'population': original.get('population'), 'control': control,
                    'reason': 'no_independent_same_population_locus_haplotype_validation_donor',
                    'cross_population_fallback_performed': False})
    return output, unavailable


def _configured_models(paths, models=None):
    work = Path(paths['work_root'])
    available = {json.loads(p.read_text())['backbone']: p
                 for p in sorted((work / 'model_configs').glob('*.json'))}
    if not available:
        raise ValueError('Configure and native-preflight the original models first')
    requested = list(models) if models else list(paths.get('review_models', available))
    if requested == ['all']:
        requested = list(available)
    unknown = set(requested) - set(available)
    if unknown:
        raise ValueError('Requested model has no configured native input: ' + ','.join(sorted(unknown)))
    result = []
    for name in requested:
        path = available[name]
        config = json.loads(path.read_text())
        if config.get('adapter') != 'gsfm':
            if models:
                raise ValueError('Allele substitution is a GSFM-only diagnostic: ' + name)
            continue
        result.append((path, config))
    if not result:
        raise ValueError('No configured GSFM model selected for allele diagnostics')
    return result


def _target_queries(config):
    from .protocol import verify_inputs
    verify_inputs(config)
    source = read_records(config.get('native_source_manifest', config['manifest']))
    lookup = {r['candidate_id']: r for r in source}
    if len(lookup) != len(source):
        raise ValueError('Source candidate IDs are not unique')
    queries = [r for r in read_records(config.get('query_manifest', config['manifest']))
               if r.get('split') in {'train', 'holdout'}]
    if not queries or len({r['candidate_id'] for r in queries}) != len(queries):
        raise ValueError('Fixed target queries are empty or repeated')
    for row in queries:
        original = lookup.get(row['candidate_id'])
        if original is None or any(row.get(k) != original.get(k) for k in (
                'donor_id', 'site', 'split', 'member', 'sequence', 'chromosome', 'start', 'end', 'haplotype')):
            raise ValueError('Conditional query differs from the frozen original source')
    return source, queries


def _validate_original_scores(scores, candidates, config, round_num):
    if not scores or len(scores) != len(candidates):
        raise ValueError('Original RA score coverage differs from the fixed queries')
    lookup = {r['candidate_id']: r for r in candidates}
    if {r['candidate_id'] for r in scores} != set(lookup):
        raise ValueError('Original RA candidate IDs differ from fixed queries')
    for row in scores:
        original = lookup[row['candidate_id']]
        if (row['attack'] != 'RA' or int(row['round']) != int(round_num)
                or int(row['seed']) != int(config['seed'])
                or row['donor_id'] != original['donor_id']
                or int(row['member']) != int(original['member'])):
            raise ValueError('Original RA metadata differs from its fixed source/seed/round')


def _score_ra(config, source, candidates, *, round_num, checkpoint=None):
    """No optimizer; restore full public buffers for a fine-tuned checkpoint."""
    import random
    import numpy as np
    import torch
    from .adapters import build_adapter, set_mode
    from .training import score_candidates, load_parameters, load_buffers
    from .protocol import fingerprint
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    config = {**config, 'protocol_fingerprint': fingerprint(config)}
    adapter = build_adapter(config, source)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location='cpu')
        if int(state['round']) != int(round_num):
            raise ValueError('Checkpoint round differs from requested conditional endpoint')
        load_parameters(adapter.model, state['trainable_parameters'])
        if state.get('public_buffers') is not None:
            load_buffers(adapter.model, state['public_buffers'])
    set_mode(adapter.model, False, config['device'])
    values = score_candidates(adapter, candidates, config, round_num=round_num, cohort='target')
    if any(r['attack'] != 'RA' for r in values):
        raise ValueError('Conditional allele entrypoint must emit RA only')
    del adapter
    if str(config['device']).startswith('cuda'):
        torch.cuda.empty_cache()
    return values


def _pretrained_entries(paths, selected, seeds):
    from .native_preflight import require_native_preflight
    from .ordered_gates import require_pretrained
    entries = []
    for config_path, base in selected:
        require_native_preflight(base)
        for seed in seeds:
            config = {**copy.deepcopy(base), 'seed': int(seed), 'defense': 'none'}
            require_pretrained(config)
            folder = Path(config['pretrained_control_root']) / config['backbone'] / f'seed_{seed}'
            marker = json.loads((folder / 'control.json').read_text())
            if marker.get('control_cohort') != 'target':
                raise ValueError('Conditional original target control cannot use auxiliary shadow labels')
            entries.append({'config': config, 'config_path': config_path, 'round': 0,
                'original_score_path': folder / 'scores.csv', 'checkpoint': None,
                'binding_files': [config_path, folder / 'control.json', folder / 'scores.csv'],
                'run_id': f"{config['backbone']}_s{seed}"})
    return entries


def _finetuned_entries(paths, selected, plan_root, seeds):
    from .protocol import fingerprint
    from .native_preflight import require_native_preflight
    from .ordered_gates import require_pretrained
    requested = {config['backbone'] for _, config in selected}
    plan = Path(plan_root or Path(paths['work_root']) / 'plans/representatives')
    plan_file = plan / 'all_plan.csv'
    if not plan_file.is_file():
        plan_file = plan / 'main_plan.csv'
    defenses = paths.get('main_defenses', ['none', 'leakage_filter', 'advsmooth'])
    entries = []
    for row in read_records(plan_file):
        if (row.get('cohort') != 'target' or row['backbone'] not in requested
                or int(row['seed']) not in seeds or row['defense'] not in defenses):
            continue
        config_path = Path(row['config']); planned = json.loads(config_path.read_text())
        run = Path(planned['output']); marker = run / 'completion.json'
        if not marker.is_file() or json.loads(marker.read_text()).get('status') != 'complete':
            raise ValueError('Conditional fine-tuned controls need a completed main target run: ' + str(run))
        config = json.loads((run / 'run_config.json').read_text())
        if fingerprint(planned) != config.get('protocol_fingerprint'):
            raise ValueError('Completed main run differs from its frozen plan')
        require_native_preflight(config)
        require_pretrained(config)
        endpoint = int(config['rounds']); checkpoint = run / f'checkpoint_{endpoint:04d}.pt'
        if not checkpoint.is_file():
            raise ValueError('Missing completed endpoint checkpoint')
        exposures = run / 'actual_donor_membership.csv'
        actual = {r['donor_id']: int(r['observed_member']) for r in read_records(exposures)}
        scores = [r for r in read_records(run / 'attack_scores.csv')
                  if r['attack'] == 'RA' and int(r['round']) == endpoint
                  and r.get('control', 'original') == 'original']
        if any(actual.get(r['donor_id']) != int(r['member']) for r in scores):
            raise ValueError('Original endpoint labels disagree with actual optimizer exposure')
        entries.append({'config': config, 'config_path': config_path, 'round': endpoint,
            'original_score_path': run / 'attack_scores.csv', 'original_scores': scores,
            'checkpoint': checkpoint,
            'binding_files': [config_path, run / 'run_config.json', marker, checkpoint, exposures,
                              run / 'attack_scores.csv'],
            'run_id': f"{config['backbone']}_{config['defense']}_s{config['seed']}_{sha256(config_path)[:10]}"})
    expected = {(name, int(seed), defense) for name in requested for seed in seeds for defense in defenses}
    observed = {(r['config']['backbone'], int(r['config']['seed']), r['config']['defense']) for r in entries}
    if observed != expected:
        raise ValueError('Main target plan does not cover all requested model/seed/defense conditions')
    return entries


def run_allele_controls(paths, *, phase, kind='both', models=None, plan_root=None,
                        output=None, seeds=None):
    """Run explicitly optional controls, independently of the required experiment stages."""
    if phase not in {'pretrained', 'finetuned'} or kind not in KINDS:
        raise ValueError('Declare pretrained/finetuned phase and reference/donor/both kind')
    seeds = [int(x) for x in (seeds if seeds is not None else paths['seeds'])]
    if not seeds or len(seeds) != len(set(seeds)) or not set(seeds) <= set(map(int, paths['seeds'])):
        raise ValueError('Use a unique subset of the declared evaluation seeds')
    destination = Path(output or Path(paths['work_root']) / 'conditional_controls' / f'{phase}_{kind}')
    if destination.exists():
        raise FileExistsError('Conditional output is immutable; use a fresh output: ' + str(destination))
    selected = _configured_models(paths, models)
    entries = (_pretrained_entries(paths, selected, seeds) if phase == 'pretrained'
               else _finetuned_entries(paths, selected, plan_root, seeds))
    if not entries:
        raise ValueError('No requested checkpoint controls are ready')
    binding_paths = {Path(p) for entry in entries for p in entry['binding_files']}
    for entry in entries:
        config = entry['config']
        binding_paths.update(Path(config[k]) for k in ('manifest', 'query_manifest', 'native_source_manifest') if config.get(k))
        report = Path(config['native_preflight_file'])
        binding_paths.add(report)
        binding_paths.update(Path(p) for p in json.loads(report.read_text())['checkpoint_file_sha256'])
    request = {'phase': phase, 'kind': kind, 'models': [c['backbone'] for _, c in selected],
        'seeds': seeds, 'bootstrap_repeats': int(paths['bootstrap_repeats']),
        'checkpoint_files': {str(p): sha256(p) for p in sorted(binding_paths)},
        'optimizer_steps_in_this_stage': 0, 'conditional_not_required_by_default': True,
        'score_channel': 'RA_only', 'control_membership_truth': None,
        'population_fallback_performed': False}
    write_json(destination / 'REQUEST.json', request)
    all_original, all_scores, all_unavailable, registry = [], [], [], []
    pooled = {}
    for entry in entries:
        config = entry['config']; source, candidates = _target_queries(config)
        original = entry.get('original_scores')
        if original is None:
            original = read_records(entry['original_score_path'])
        _validate_original_scores(original, candidates, config, entry['round'])
        queries, unavailable = prepare_allele_queries(candidates, source, kind=kind,
            seed=int(config.get('query_seed', 1729)))
        folder = destination / entry['run_id']
        write_records(folder / 'original_RA_scores.csv', original)
        write_records(folder / 'control_queries.jsonl.gz', queries)
        write_records(folder / 'unavailable_pairings.csv', unavailable)
        controls = (_score_ra(config, source, queries, round_num=entry['round'],
                    checkpoint=entry['checkpoint']) if queries else [])
        query_lookup = {r['candidate_id']: r for r in queries}
        if len(controls) != len(queries) or {r['candidate_id'] for r in controls} != set(query_lookup):
            raise ValueError('Conditional scorer dropped or repeated queries')
        for row in controls:
            query = query_lookup[row['candidate_id']]
            if (row.get('attack') != 'RA' or int(row.get('seed', -1)) != int(config['seed'])
                    or int(row.get('round', -1)) != entry['round']
                    or row.get('donor_id') != query['donor_id']
                    or row.get('paired_candidate_id') != query['paired_candidate_id']
                    or row.get('control') != query['control']):
                raise ValueError('Conditional RA output differs from its paired query/seed/checkpoint')
            row.update(member=None, actual_control_membership_truth=None,
                source_planned_member=query['source_planned_member'],
                source_planned_role=query['source_planned_role'],
                membership_label_semantics='original_source_role_for_pairing_only',
                optimizer_steps_in_this_stage=0)
        from .controls import paired_control_differences
        paired = paired_control_differences(original, controls, repeats=paths['bootstrap_repeats']) if controls else []
        write_records(folder / 'control_RA_scores.csv', controls)
        write_records(folder / 'paired_score_change_CI.csv', paired)
        marker = {'status': 'completed_with_unavailable_pairings' if unavailable else 'complete',
            'backbone': config['backbone'], 'defense': config['defense'], 'seed': config['seed'],
            'round': entry['round'], 'original_queries': len(candidates), 'scored_control_queries': len(controls),
            'original_donors': len({r['donor_id'] for r in candidates}),
            'controls_by_kind': dict(Counter(r['control'] for r in controls)),
            'unavailable_pairings': len(unavailable), 'checkpoint_phase': phase,
            'output_sha256': {str(p.relative_to(folder)): sha256(p) for p in folder.iterdir() if p.is_file()}}
        write_json(folder / 'STATUS.json', marker)
        registry.append({**{k: v for k, v in marker.items() if k != 'output_sha256'}, 'path': str(folder)})
        # Compare one backbone/defense at a time: different settings cannot share a paired score index.
        group = (config['backbone'], config['defense'], str(entry['round']))
        originals, changed = pooled.setdefault(group, ([], []))
        originals.extend(original); changed.extend(controls)
        all_original.extend(original); all_scores.extend(controls)
        all_unavailable.extend({**r, 'backbone': config['backbone'], 'seed': config['seed']} for r in unavailable)
    paired_all = []
    from .controls import paired_control_differences
    for (backbone, defense, _), (originals, changed) in sorted(pooled.items()):
        if changed:
            paired_all.extend({'backbone': backbone, 'defense': defense,
                'n_training_seeds': len({str(r['seed']) for r in originals}), **row}
                for row in paired_control_differences(originals, changed, repeats=paths['bootstrap_repeats']))
    write_records(destination / 'registry.csv', registry)
    write_records(destination / 'unavailable_pairings.csv', all_unavailable)
    write_records(destination / 'all_original_RA_scores.csv', all_original)
    write_records(destination / 'all_control_RA_scores.csv', all_scores)
    write_records(destination / 'paired_score_change_CI.csv', paired_all)
    if any(sha256(Path(p)) != digest for p, digest in request['checkpoint_files'].items()):
        raise ValueError('An input artifact changed while conditional controls were running')
    status = ('conditional_controls_unavailable' if not all_scores else
              'conditional_controls_completed_with_unavailable_pairings' if all_unavailable else
              'conditional_controls_completed')
    write_json(destination / 'STATUS.json', {'status': status,
        'phase': phase, 'kind': kind, 'settings': len(registry), 'scored_control_queries': len(all_scores),
        'unavailable_pairings': len(all_unavailable), 'original_checkpoint_control_required_first': True,
        'new_FL_training_performed': False, 'new_control_membership_truth_asserted': False,
        'not_a_genetic_causation_or_privacy_guarantee': True, 'request_sha256': sha256(destination / 'REQUEST.json')})
    return destination
