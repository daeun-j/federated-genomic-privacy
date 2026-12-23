"""Reuse completed checkpoints for controls, utilities and adaptive evidence."""
from __future__ import annotations

import json
import numpy as np
from pathlib import Path
from collections import defaultdict

from .io import read_records, write_records, write_json, sha256


def postprocess(root, output, *, utility_manifests=None, controls=False, representations=False,
                adaptive=False, repeats=1000, resume=False, adaptive_calibration='grouped_oof',
                calibration_fraction=.25, utility_tolerances=None):
    from .experiments import checkpoint_control, utility_matched
    from .data import sequence_controls
    from .controls import paired_control_differences
    from .utility import export_embeddings, evaluate_embeddings, bootstrap_embeddings
    from .representations import export_representations, diagnostics
    from .adaptive import shadow_attack
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    binding = {'utility_manifests': {k: sha256(v) for k, v in (utility_manifests or {}).items()},
               'analysis_schema':'review-rerun-v2-round-aware-utility',
               'adaptive_calibration': adaptive_calibration, 'calibration_fraction': calibration_fraction,
               'utility_tolerances': utility_tolerances, 'bootstrap_repeats': repeats,
               'controls': controls, 'representations': representations, 'adaptive': adaptive}
    marker = output / 'analysis_inputs.json'
    if marker.exists() and json.loads(marker.read_text()) != binding:
        raise ValueError('Postprocessing inputs or analysis policy changed; choose a new output')
    write_json(marker, binding)
    records, utilities, compatibility = [], [], defaultdict(lambda: defaultdict(list))
    task_results=[]
    for config_path in sorted(root.rglob('run_config.json')):
        run = config_path.parent
        if not (run / 'completion.json').exists():
            continue
        config = json.loads(config_path.read_text())
        scores = read_records(run / 'attack_scores.csv')
        if not scores:
            continue
        cohort = scores[0]['cohort']
        compatibility[config['protocol_fingerprint']][cohort].extend(scores)
        if cohort != 'target':
            continue
        family = scores[0]['family']
        dest = output / run.relative_to(root)
        dest.mkdir(parents=True, exist_ok=True)
        endpoint = run / f"checkpoint_{config['rounds']:04d}.pt"
        if not endpoint.exists():
            records.append({'run': str(run), 'analysis': 'endpoint', 'status': 'missing_checkpoint'})
            continue
        if controls and family == 'GSFM':
            try:
                path = dest / 'paired_controls.csv'
                if not (resume and path.exists()):
                    manifest = read_records(config['manifest'])
                    valid = {r['candidate_id'] for r in manifest}
                    queries = read_records(config.get('query_manifest', config['manifest']))
                    selected = [r for r in queries if r['candidate_id'] in valid and r['split'] in {'train', 'holdout'}]
                    pool = [r for r in manifest if r['split'] == 'validation']
                    if not pool:
                        raise ValueError('No independent validation replacement donors')
                    v4 = config.get('study_profile') == 'donor_membership_v4'
                    counter = sequence_controls(selected, replacement_pool=pool, match_population=v4)
                    if v4:
                        swaps={r['paired_candidate_id'] for r in counter if r['control']=='donor_haplotype_swap'}
                        write_records(dest/'unavailable_population_matched_swaps.csv',[
                            {'candidate_id':r['candidate_id'],'donor_id':r['donor_id'],'site':r['site'],
                             'population':r.get('population'),'reason':'no_same_population_validation_haplotype'}
                            for r in selected if r['candidate_id'] not in swaps])
                    frozen = checkpoint_control(config, endpoint, counter)
                    write_records(dest / 'control_scores.csv', frozen)
                    original = [r for r in scores if str(r['round']) == str(config['rounds'])]
                    write_records(path, paired_control_differences(original, frozen, repeats=repeats))
                records.append({'run': str(run), 'analysis': 'controls', 'status': 'available', 'path': str(path)})
            except (ValueError, FileNotFoundError) as exc:
                records.append({'run': str(run), 'analysis': 'controls', 'status': 'unavailable', 'reason': str(exc)})
        if representations:
            try:
                path = dest / 'representation_diagnostics.json'
                if not (resume and path.exists()):
                    rows = read_records(config.get('query_manifest', config['manifest']))
                    rows = [r for r in rows if r['split'] in {'train', 'holdout'}]
                    export_representations(config, endpoint, rows, dest / 'representations.npz')
                    write_json(path, diagnostics(dest / 'representations.npz'))
                records.append({'run': str(run), 'analysis': 'representations', 'status': 'available', 'path': str(path)})
            except (ValueError, FileNotFoundError) as exc:
                records.append({'run': str(run), 'analysis': 'representations', 'status': 'unavailable', 'reason': str(exc)})
        supplied = (utility_manifests or {}).get(family)
        if supplied:
            rounds=sorted({0,*map(int,config.get('evaluate_rounds',[config['rounds']]))}) if config.get('utility_all_checkpoints') else [config['rounds']]
            candidates=read_records(supplied)
            for number in rounds:
                checkpoint=run/f'checkpoint_{number:04d}.pt'
                if not checkpoint.is_file():
                    records.append({'run':str(run),'analysis':'utility','round':number,'status':'missing_checkpoint'});continue
                for split in ('validation', 'test'):
                    directory = dest / 'utility'
                    if config.get('utility_all_checkpoints'):directory=directory/f'round_{number:04d}'
                    directory=directory/split;path=directory/'metrics.csv';task_path=directory/'task_metrics.csv'
                    if not (resume and path.exists()):
                        value = export_embeddings(config, checkpoint, candidates, directory, split=split)
                        result = evaluate_embeddings(value);details=[]
                        if repeats:
                            draws_path = directory / 'utility_draws.json'
                            draws=bootstrap_embeddings(value,repeats=repeats)
                            write_json(draws_path,draws);result['utility_draws_path']=str(draws_path.resolve())
                            result.update(utility_ci_low=float(np.quantile(draws,.025)),utility_ci_high=float(np.quantile(draws,.975)))
                            if 'macro_f1' in result:
                                f1=bootstrap_embeddings(value,repeats=repeats,metric='macro_f1')
                                write_json(directory/'macro_f1_draws.json',f1)
                                result.update(macro_f1_ci_low=float(np.quantile(f1,.025)),macro_f1_ci_high=float(np.quantile(f1,.975)))
                        for index,entry in enumerate(json.loads(result['task_metrics_json'])):
                            row={**{k:v for k,v in result.items() if k!='task_metrics_json'},**entry}
                            row['utility_metric']=entry['metric']
                            if family=='GSFM' and repeats:
                                chosen={**value,'embeddings':[value['embeddings'][index]],'task_names':[entry['task']]}
                                task_draws=bootstrap_embeddings(chosen,repeats=repeats)
                                task_draws_path=directory/f'task_{index:03d}_draws.json'
                                write_json(task_draws_path,task_draws);row['utility_draws_path']=str(task_draws_path.resolve())
                                row.update(utility_ci_low=float(np.quantile(task_draws,.025)),utility_ci_high=float(np.quantile(task_draws,.975)))
                            details.append(row)
                        write_records(task_path,details);write_records(path,[result])
                    saved=read_records(path)
                    if any(float(r.get('training_donor_fraction',-1))!=float(config.get('training_donor_fraction',1.))
                           or int(r['round'])!=number for r in saved):
                        raise ValueError('Cached utility metrics lack the exact fraction/round identity; use a fresh analysis root')
                    utilities.extend(saved)
                    if task_path.is_file():task_results.extend(read_records(task_path))
                    records.append({'run':str(run),'analysis':'utility_'+split,'round':number,'status':'available','path':str(path)})
        else:
            records.append({'run': str(run), 'analysis': 'utility', 'status': 'missing_real_labelled_utility_manifest'})
    if adaptive:
        for index, (identity, cohorts) in enumerate(sorted(compatibility.items())):
            if not cohorts.get('target') or not cohorts.get('shadow'):
                records.append({'protocol_fingerprint': identity, 'analysis': 'adaptive', 'status': 'missing_matched_shadow_or_target'})
                continue
            for scope, channels in (('server', ['GA', 'GD', 'RA']), ('external', ['GD', 'RA'])):
                if scope == 'server' and cohorts['target'][0]['defense'] == 'donor_cdp':
                    # No raw-upload feature is in the central-DP release.
                    continue
                for attacks in [[channel] for channel in channels] + [channels]:
                    try:
                        name = f"adaptive_{identity[:16]}_{scope}_{'_'.join(attacks)}"
                        path = output / (name + '.csv')
                        if not (resume and path.exists()):
                            values, protocol = shadow_attack(cohorts['shadow'], cohorts['target'], observation=scope, attacks=attacks,
                                calibration=adaptive_calibration, calibration_fraction=calibration_fraction)
                            protocol['input_protocol_fingerprint'] = identity
                            write_records(path, values)
                            write_json(str(path) + '.protocol.json', protocol)
                        records.append({'protocol_fingerprint': identity, 'analysis': name, 'status': 'available', 'path': str(path)})
                    except ValueError as exc:
                        records.append({'protocol_fingerprint': identity, 'analysis': 'adaptive', 'status': 'unavailable', 'reason': str(exc)})
    write_records(output / 'utility_all.csv', utilities)
    write_records(output/'utility_task_metrics.csv',task_results)
    write_records(output/'round_utility_curves.csv',utilities)
    from .utility_contrasts import contrasts
    write_records(output/'full_defense_utility_delta_CI.csv',contrasts(utilities,repeats=repeats or 1000))
    for family, tolerance in (('GSFM', .01), ('GEFM', .02)):
        tolerance = (utility_tolerances or {}).get(family, tolerance)
        validation = [u for u in utilities if u['split'] == 'validation' and u['family'] == family
                      and u.get('training_protocol') == 'donor_matched'
                      and str(u['round'])==str(u.get('training_total_rounds',u['round']))]
        if validation:
            write_records(output / f'utility_matches_{family}.csv', utility_matched(validation, tolerance=tolerance))
    write_records(output / 'postprocessing_registry.csv', records)
    write_json(output / 'postprocessing_status.json', {'missing_or_failed': [r for r in records if r['status'] != 'available'],
        'test_metrics_must_not_select_matches_or_hyperparameters': True,
        'DP_utility_comparison_protocol': 'donor_matched_only_site_fedavg_not_a_comparator',
        'scientific_interpretation_requires_review': True})
    return records
