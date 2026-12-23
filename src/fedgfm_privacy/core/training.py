"""Federated training with fixed donor splits, per-unit exposures and score exports."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import random
import platform
import time
import secrets
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from ..defenses import AdvSmooth, build_defense, targeted_defense_defaults
from ..manuscript_defenses import MANUSCRIPT_SOURCE
from .adapters import build_adapter, named_parameters, named_buffers, set_mode
from .data import validate_splits
from .io import read_records, sha256, write_json, write_records
from .privacy import DonorGaussian
from .streaming import StreamingSum, StreamingSites
from .comparison_baselines import NAMES as Comparison_NAMES, BaselineRuntime as ComparisonRuntime
from .protocol import fingerprint, training_protocol, verify_inputs


@contextlib.contextmanager
def evaluation_rng(seed, row, device):
    """Reuse candidate masks across defenses/checkpoints without advancing training RNG."""
    candidate_id = row.get('paired_candidate_id', row['candidate_id'])
    digest = hashlib.sha256(f'{seed}:{candidate_id}'.encode()).hexdigest()
    local_seed = int(digest[:8], 16)
    py_state, np_state = random.getstate(), np.random.get_state()
    devices = [torch.device(device).index or 0] if str(device).startswith('cuda') else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(local_seed)
        random.seed(local_seed)
        np.random.seed(local_seed)
        try:
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


def parameters(model):
    return {n: p.detach().cpu().clone() for n, p in named_parameters(model) if p.requires_grad}


def buffer_snapshot(model):
    return {name: value.detach().cpu().clone() for name, value in named_buffers(model)}


@torch.no_grad()
def load_buffers(model, values):
    current = dict(named_buffers(model))
    for name, value in values.items():
        current[name].copy_(value.to(current[name].device, current[name].dtype))


@torch.no_grad()
def load_parameters(model, values):
    current = dict(named_parameters(model))
    if set(values) - set(current):
        raise ValueError('Checkpoint parameters do not match the model')
    for name, value in values.items():
        current[name].copy_(value.to(current[name].device, current[name].dtype))


def norm(update):
    return math.hypot(*(float(v.float().norm()) for v in update.values()))


def clip(update, bound):
    scale = min(1.0, bound / max(norm(update), 1e-30))
    return {k: v * scale for k, v in update.items()}


def average(updates, weights):
    if len(updates) != len(weights) or not updates or sum(weights) <= 0:
        raise ValueError('Cannot aggregate empty or invalid client updates')
    total = sum(weights)
    return {k: sum(u[k] * (w / total) for u, w in zip(updates, weights)) for k in updates[0]}


def alignment(gradient, update):
    dot, left, right = 0.0, 0.0, 0.0
    for name, grad in gradient.items():
        value = update[name].float()
        grad = grad.float()
        dot -= float((grad * value).sum())
        left += float((grad * grad).sum())
        right += float((value * value).sum())
    return None if left == 0 or right == 0 else dot / math.sqrt(left * right)


def gradients(adapter, row, config):
    selected = [(n, p) for n, p in named_parameters(adapter.model) if p.requires_grad]
    with evaluation_rng(config.get('query_seed', 1729), row, config['device']):
        total={name:torch.zeros_like(p,device='cpu') for name,p in selected}
        parts=adapter.loss_parts(adapter.model,row) if hasattr(adapter,'loss_parts') else [adapter.loss(adapter.model,row)]
        for loss in parts:
            values = torch.autograd.grad(loss, [p for _, p in selected], allow_unused=True)
            for (name,_),value in zip(selected,values):
                if value is not None:total[name].add_(value.detach().cpu())
    if any(not torch.isfinite(value).all() for value in total.values()):
        raise FloatingPointError('Non-finite native attack gradient; preserve the checkpoint')
    return total


def score_candidates(adapter, candidates, config, *, round_num, before=None, after=None,
                     uploads=None, cohort='target', control='original', independent_update=None):
    output = []
    model = adapter.model
    saved = parameters(model)
    for row in candidates:
        meta = {k: row[k] for k in ('candidate_id', 'donor_id', 'site', 'family', 'member', 'split')}
        meta.update(backbone=config['backbone'], defense=config['defense'], seed=config['seed'],
                    round=round_num, cohort=cohort, experiment_id=config.get('experiment_id', 'default'),
                    control=row.get('control', control), n_cells=row.get('n_cells', 0),
                    training_protocol=training_protocol(config),
                    training_donor_fraction=config.get('training_donor_fraction', 1.),
                    protocol_fingerprint=config.get('protocol_fingerprint', ''))
        meta.update({k: row[k] for k in ('chromosome', 'start', 'end', 'haplotype',
                    'paired_candidate_id', 'replacement_donor_id', 'replacement_split',
                    'replacement_member', 'replacement_policy', 'physical_batch_id') if k in row})
        load_parameters(model, saved)
        set_mode(model, False, config['device'])
        with torch.no_grad(), evaluation_rng(config.get('query_seed', 1729), row, config['device']):
            loss = float(adapter.loss(model, row).item())
        if not math.isfinite(loss):
            raise FloatingPointError('Non-finite candidate loss; do not export an invalid RA score')
        output.append({**meta, 'attack': 'RA', 'score': -loss,
                       'observation': 'global_model', 'negative_control': round_num == 0})
        if before is None and independent_update is None:
            continue
        load_parameters(model, before if before is not None else saved)
        gradient = gradients(adapter, row, config)
        signals = {}
        if uploads is not None and row['site'] in uploads:
            signals['GA'] = (uploads[row['site']], 'site_client_upload')
        if before is not None:
            signals['GD'] = ({k: after[k] - before[k] for k in before}, 'global_model_difference')
        if independent_update is not None:
            signals['random_update_alignment'] = (independent_update, 'independent_random_update_control')
        for attack, (signal, observation) in signals.items():
            score = alignment(gradient, signal)
            if score is not None:
                output.append({**meta, 'attack': attack, 'score': score,
                               'observation': observation, 'negative_control': independent_update is not None})
    load_parameters(model, saved)
    return output


def validation_loss(adapter, rows, config):
    if not rows:
        raise ValueError('A donor-disjoint validation set is required')
    set_mode(adapter.model, False, config['device'])
    values = []
    with torch.no_grad():
        for row in rows:
            with evaluation_rng(config.get('query_seed', 1729), row, config['device']):
                value = float(adapter.loss(adapter.model, row).item())
                if not math.isfinite(value):
                    raise FloatingPointError('Non-finite native validation loss')
                values.append(value)
    return float(np.mean(values))


def score_audit(scores, candidates, exposures, checkpoint, config):
    """Keep planned membership labels distinct from exposure at the scored round."""
    counts=Counter();budgets=Counter()
    for row in candidates:
        counts[row['donor_id']]+=exposures[row['candidate_id']];budgets[row['donor_id']]+=1
    digest=sha256(checkpoint)
    for row in scores:
        row.update(checkpoint_sha256=digest,query_seed=config.get('query_seed',1729),
            query_manifest_sha256=config.get('expected_query_manifest_sha256',''),
            defense_parameters_json=json.dumps(config.get('defense_kwargs',{}),sort_keys=True),
            epsilon=config.get('dp',{}).get('epsilon','') if config['defense'] in {'donor_cdp','donor_ldp'} else '',
            planned_role=row['split'],observed_member_at_round=int(counts[row['donor_id']]>0),
            actual_donor_candidate_exposures_at_round=counts[row['donor_id']],
            actual_candidate_exposures_at_round=exposures[row['candidate_id']],
            query_budget=budgets[row['donor_id']])
        row['local_epochs']=config.get('local_epochs',1)
    return scores


def run_training(config, *, cohort='target'):
    """Run a real backbone or an explicitly labelled synthetic smoke experiment.

    Each seed writes to a new directory. No resume or checkpoint reuse is implicit.
    Donor-level DP runs require donor-separated local optimization in every matched
    baseline; normalizers must be fixed public capacities, not private sample counts.
    """
    config = dict(config)
    verify_inputs(config)
    if cohort not in {'target', 'shadow'}:
        raise ValueError('cohort must be target or shadow')
    config['cohort'] = cohort
    from .ordered_gates import require_training_inputs
    require_training_inputs(config)
    for key in ('manifest', 'output', 'backbone', 'adapter', 'defense', 'seed'):
        if key not in config:
            raise ValueError(f'Missing training setting: {key}')
    config.setdefault('device', 'cpu')
    config.setdefault('local_epochs', 1)
    config.setdefault('learning_rate', 1e-4)
    config.setdefault('rounds', 20)
    config.setdefault('local_training_unit', 'donor')
    config.setdefault('batch_size', 1)
    config.setdefault('weight_decay', 0.01)
    config.setdefault('query_seed', 1729)
    config['training_protocol'] = training_protocol(config)
    if config['local_training_unit'] not in {'site', 'donor'}:
        raise ValueError('local_training_unit must be site or donor')
    supported = {'none', 'advsmooth', 'leakage_filter', 'donor_cdp', 'donor_ldp',
                 'cdp', 'ldp', 'ldp_fed', 'nbafl', 'soteria', 'fedsel', 'relax_loss'}
    if config['defense'] not in supported:
        raise ValueError(f"New donor driver supports {sorted(supported)}. Use the preserved research driver for other historical baselines.")
    if config['defense'] in {'leakage_filter', 'advsmooth'}:
        config['defense_kwargs'] = {**targeted_defense_defaults(config['defense']),
                                    **config.get('defense_kwargs', {})}
    if config['rounds'] < 1 or config['local_epochs'] < 1 or config['batch_size'] < 1:
        raise ValueError('rounds, local_epochs and batch_size must be positive')
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    rows = read_records(config['manifest'])
    from .native_preflight import validate_experiment_rows
    validate_experiment_rows(config, rows)
    if config.get('study_profile') == 'donor_membership_v4':
        from .defense_registry import MAIN, ACCOUNTED_DP
        if config['defense'] not in (*MAIN,*ACCOUNTED_DP,*Comparison_NAMES):
            raise ValueError('V4 excludes unvalidated historical defense proxies')
        from .native_preflight import require_native_preflight
        require_native_preflight(config)
    train_role, holdout_role = ('train', 'holdout') if cohort == 'target' else ('shadow_train', 'shadow_holdout')
    training = [r for r in rows if r['split'] == train_role]
    candidates = [r for r in rows if r['split'] in {train_role, holdout_role}]
    if config.get('query_manifest'):
        queries = read_records(config['query_manifest'])
        valid = {r['candidate_id']: r for r in rows}
        for row in queries:
            original = valid.get(row['candidate_id'])
            if original is not None and any(str(row[k]) != str(original[k]) for k in ('donor_id', 'site', 'split', 'member')):
                raise ValueError('Query metadata differs from the training manifest')
        query_ids = {r['candidate_id'] for r in queries}
        candidates = [r for r in candidates if r['candidate_id'] in query_ids]
    validation = [r for r in rows if r['split'] == 'validation']
    if config.get('ordered_stages_required') and config['adapter']=='gefm':
        monitor={r['donor_id'] for r in read_records(config['utility_manifests']['GEFM'])
                 if r['evaluation_split']=='validation'}
        validation=[r for r in validation if r['donor_id'] in monitor]
        if not validation:raise ValueError('No independently assigned FL monitoring donors')
    if not training or not any(r['split'] == holdout_role for r in candidates):
        raise ValueError('Training and nonmember candidates are required')
    if config.get('study_profile') == 'final_donor_protocol_v1':
        from .final_protocol import final_gate
        report = final_gate(config, rows=rows)
        if report['blocking_issues']:
            raise ValueError('Final-study input gate blocked training: ' + '; '.join(report['blocking_issues']))
    output = Path(config['output'])
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'run_config.json').exists():
        raise FileExistsError(f'Run directory already exists: {output}; choose a new output')
    config['protocol_fingerprint'] = fingerprint(config)
    write_json(output / 'run_config.json', config)
    adapter = build_adapter(config, rows)
    comparison = ComparisonRuntime(adapter, config)
    write_json(output / 'model_metadata.json', {**adapter.metadata(), 'manifest_sha256': sha256(config['manifest']),
               'cohort': cohort, 'score_direction': 'larger_is_member',
               'buffer_policy': 'reset_to_pretrained_buffers_between_local_optimizations',
               'round_zero_GA_GD': 'undefined_without_a_training_update'})
    write_json(output / 'runtime.json', {'python': platform.python_version(), 'pytorch': str(torch.__version__),
               'numpy': np.__version__, 'device': config['device'],
               'cuda_version': torch.version.cuda,
               'gpu': torch.cuda.get_device_name(config['device']) if str(config['device']).startswith('cuda') else None,
               'trainable_parameters': sum(p.numel() for _, p in named_parameters(adapter.model) if p.requires_grad),
               'training_driver_sha256': sha256(__file__)})
    initial = parameters(adapter.model)
    initial_buffers = buffer_snapshot(adapter.model)
    torch.save({'trainable_parameters': initial, 'public_buffers': initial_buffers,
                'round': 0, 'config': config}, output / 'checkpoint_0000.pt')
    scores = score_candidates(adapter, candidates, config, round_num=0, cohort=cohort)
    random_update = {k: torch.randn_like(v) for k, v in initial.items()}
    scores.extend(r for r in score_candidates(adapter, candidates, config, round_num=0, cohort=cohort,
                  independent_update=random_update) if r['attack'] == 'random_update_alignment')
    score_audit(scores,candidates,Counter(),output/'checkpoint_0000.pt',config)
    exposures, round_rows, privacy = Counter(), [], []
    exposure_history=[]
    payload_bytes=sum(value.numel()*value.element_size() for value in initial.values())
    del initial, random_update
    grouping = defaultdict(list)
    for row in training:
        key = (row['site'], row['donor_id']) if config['local_training_unit'] == 'donor' else (row['site'], '')
        grouping[key].append(row)
    public_normalizer = config.get('public_normalizer')
    if public_normalizer is not None and (config['local_training_unit'] != 'donor'
                                         or int(public_normalizer) < len(grouping)):
        raise ValueError('A fixed donor normalizer must cover all observed training donors')
    defense_name = config['defense']
    client_defenses = {}
    if defense_name not in {'none', 'advsmooth', 'donor_cdp', 'donor_ldp', 'fedsel', 'cdp', *Comparison_NAMES}:
        client_defenses = {site: build_defense(defense_name, **config.get('defense_kwargs', {}))
                           for site in sorted({r['site'] for r in training})}
    smoother = AdvSmooth(**config.get('defense_kwargs', {})) if defense_name == 'advsmooth' else None
    smoothing_rng = None
    if smoother:
        smoothing_rng = torch.Generator(device='cpu')
        smoothing_rng.manual_seed(secrets.randbits(63))
    server_defense = build_defense(defense_name, **config.get('defense_kwargs', {})) if defense_name in {'cdp'} else None
    protocol = {
        'defense': defense_name, 'settings': config.get('defense_kwargs', {}),
        'equation_version': 'submit-v3-equations-v1' if defense_name in {'leakage_filter', 'advsmooth'} else None,
        'manuscript_source': MANUSCRIPT_SOURCE if defense_name in {'leakage_filter', 'advsmooth'} else None,
        'location': ('client_before_upload_and_fedavg' if defense_name == 'leakage_filter'
                     else 'server_after_aggregation_before_global_update' if smoother else 'baseline'),
        'parameter_order': 'sorted_floating_parameter_names',
    }
    if defense_name == 'leakage_filter':
        protocol.update(history='previous_raw_client_updates_excluding_current',
                        startup='projection_after_full_history_window',
                        sensitivity_initialization='zero_per_coordinate',
                        quantile_ties='retain_all_coordinates_at_or_below_quantile',
                        rank_policy='retain_all_numerically_nonzero_thin_svd_directions',
                        manuscript_unspecified=['eta', 'eps', 'svd_rtol', 'startup_policy'])
    if smoother:
        protocol['noise_rng'] = 'independent_private_seed_not_exported'
    protocol.update(implementation='fixed_gfm_adaptation_20261204', source_equivalence=False, comparison_contract=config.get('public_contract'), location='local_training_and_or_site_before_upload')
    write_json(output / 'defense_protocol.json', protocol)
    defense_diagnostics = []
    central, local = None, {}
    if defense_name in {'donor_cdp', 'donor_ldp'}:
        if config['local_training_unit'] != 'donor':
            raise ValueError('Donor DP requires independent, clipped donor updates')
        donor_sites = defaultdict(set)
        for row in training:
            donor_sites[row['donor_id']].add(row['site'])
        if any(len(sites) > 1 for sites in donor_sites.values()):
            raise ValueError('Current donor DP requires one site per donor; select one site per donor or implement joint cross-site clipping')
        dp = config['dp']
        capacity = int(dp['public_normalizer'])
        if public_normalizer != capacity:
            raise ValueError('Use identical public_normalizer for DP and utility-matched baselines')
        if capacity < len(grouping):
            raise ValueError('Public normalizer capacity is smaller than the observed donor count')
        settings = {k: dp[k] for k in ('epsilon', 'delta', 'clip_norm')}
        settings.update(rounds=config['rounds'], adjacency=dp.get('adjacency', 'add_remove'))
        if defense_name == 'donor_cdp':
            central = DonorGaussian(**settings, normalizer=capacity)
        else:
            if not dp.get('public_roster'):
                raise ValueError('Local donor DP requires a fixed public_roster, including absent donor slots')
            roster = read_records(dp['public_roster'])
            public_keys = {(str(r['site']), str(r['donor_id'])) for r in roster}
            if not set(grouping).issubset(public_keys) or len(public_keys) > capacity:
                raise ValueError('Public roster must cover training donors and fit the public normalizer')
            local = {key: DonorGaussian(**settings, normalizer=1) for key in sorted(public_keys)}
    for round_num in range(1, config['rounds'] + 1):
        started = time.perf_counter()
        if str(config['device']).startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(config['device'])
        before = parameters(adapter.model)
        site_updates, site_weights = StreamingSites(grouping,config,local), defaultdict(list)
        clipped_donors = StreamingSum()
        optimization_steps = 0
        native_loss_sum=0.;native_loss_units=0
        for key, group in sorted(grouping.items()):
            comparison.begin_group(key[0], group, round_num, before)
            load_parameters(adapter.model, before)
            load_buffers(adapter.model, initial_buffers)
            set_mode(adapter.model, True, config['device'])
            optimizer = torch.optim.AdamW([p for _, p in named_parameters(adapter.model) if p.requires_grad],
                                         lr=config['learning_rate'], weight_decay=config.get('weight_decay', 0.0))
            for local_epoch in range(config['local_epochs']):
                order = np.random.permutation(len(group))
                for offset in range(0, len(order), config['batch_size']):
                    batch = order[offset:offset + config['batch_size']]
                    optimizer.zero_grad(set_to_none=True)
                    # Exact mean minibatch gradient with memory-bounded native
                    # microbatches; GEFM rows are already single-donor probes.
                    for idx in batch:
                        row = group[idx]
                        row_loss=0.
                        parts=comparison.losses(adapter.model,row,round_num,local_epoch)
                        for loss in parts:
                            if not torch.isfinite(loss):
                                raise FloatingPointError('Non-finite local training loss')
                            row_loss+=float(loss.detach().item())
                            (loss / len(batch)).backward()
                        native_loss_sum+=row_loss;native_loss_units+=1
                        exposures[row['candidate_id']] += 1
                    if config.get('gradient_clip'):
                        torch.nn.utils.clip_grad_norm_([p for _, p in named_parameters(adapter.model)
                                                       if p.requires_grad], config['gradient_clip'])
                    optimizer.step()
                    optimization_steps += 1
            after_local = parameters(adapter.model)
            update = {k: after_local[k] - before[k] for k in before}
            update = comparison.hooks.mask_update(update)
            if central is not None or local:
                update = clip(update, config['dp']['clip_norm'])
                if local:
                    update = local[key].release(update)
                clipped_donors.append(update)
            site_updates.add(key[0],update,1 if config['local_training_unit']=='donor' else len(group))
            site_weights[key[0]].append(1 if config['local_training_unit'] == 'donor' else len(group))
        if local:
            for key in sorted(set(local) - set(grouping)):
                # An absent donor still emits a noisy zero slot. Otherwise the
                # message count itself reveals membership despite noisy contents.
                padded = local[key].release({k: torch.zeros_like(v) for k, v in before.items()})
                clipped_donors.append(padded)
                site_updates.add(key[0],padded,1)
                site_weights[key[0]].append(1)
        uploads, weights = {}, []
        for site, updates in sorted(site_updates.items()):
            upload = updates
            if site in client_defenses:
                defense = client_defenses[site]
                if defense_name == 'leakage_filter':
                    upload = defense.apply_to_client_update(upload, client_id=site)
                    defense_diagnostics.append(dict(defense.last_stats))
                else:
                    upload = defense.apply([upload])[0]
            upload = comparison.upload(site, upload, round_num, sum(site_weights[site]))
            uploads[site] = upload
            weights.append(sum(site_weights[site]))
        aggregate = average(list(uploads.values()), weights)
        if public_normalizer is not None:
            fraction = sum(weights) / int(public_normalizer)
            aggregate = {k: v * fraction for k, v in aggregate.items()}
        aggregate = comparison.aggregate(uploads, aggregate, round_num)
        if server_defense is not None:
            aggregate = (server_defense.aggregate(list(uploads.values())) if defense_name == 'fedsel'
                         else server_defense.apply_to_aggregate(aggregate))
        if central is not None:
            summed = {k: clipped_donors.total[k] for k in before}
            aggregate = central.release(summed)
            privacy.append({'round': round_num, **central.report()})
        elif local:
            # Full donor transcript is composed over rounds, with parallel
            # composition across disjoint donors. Fixed capacity includes zeros.
            aggregate = {k: clipped_donors.total[k] / config['dp']['public_normalizer'] for k in before}
            privacy.append({'round': round_num, **next(iter(local.values())).report(),
                            'protected_release': 'donor_upload_and_global_trajectory',
                            'parallel_composition': 'disjoint_donors'})
        if smoother:
            aggregate = smoother.apply(aggregate, generator=smoothing_rng)
            defense_diagnostics.append({'round': round_num, **smoother.get_stats()})
        after = {k: before[k] + aggregate[k] for k in before}
        if not all(torch.isfinite(v).all() for v in after.values()):
            raise FloatingPointError('Non-finite aggregated global parameters')
        load_parameters(adapter.model, after)
        # Local running statistics must not carry private state into another
        # donor's optimization. Preserve pretrained buffers in this protocol.
        load_buffers(adapter.model, initial_buffers)
        training_seconds = time.perf_counter() - started
        training_memory = int(torch.cuda.max_memory_allocated(config['device'])) if str(config['device']).startswith('cuda') else 0
        evaluation_started = time.perf_counter()
        score_rounds = config.get('evaluate_rounds', [config['rounds']])
        attack_seconds=0.
        if round_num in score_rounds:
            attack_started=time.perf_counter()
            current_scores=score_candidates(adapter,candidates,config,round_num=round_num,
                before=before,after=after,uploads=uploads,cohort=cohort)
            attack_seconds=time.perf_counter()-attack_started
            torch.save({'trainable_parameters': after, 'previous_parameters': before,
                        'public_buffers': initial_buffers,
                        'client_uploads': uploads if config.get('save_client_uploads') and central is None else None,
                        'round': round_num, 'config': config}, output / f'checkpoint_{round_num:04d}.pt')
            scores.extend(score_audit(current_scores,candidates,exposures,output/f'checkpoint_{round_num:04d}.pt',config))
        donor_round=Counter()
        for row in rows:donor_round[row['site'],row['donor_id']]+=exposures[row['candidate_id']]
        exposure_history.extend({'round':round_num,'site':site,'donor_id':donor,'cohort':cohort,
            'actual_candidate_exposures':count,'observed_member':int(count>0)}
            for (site,donor),count in sorted(donor_round.items()))
        round_rows.append({'round': round_num, 'validation_loss': validation_loss(adapter, validation, config),
                           'native_train_loss':native_loss_sum/native_loss_units,
                           'native_train_loss_units':native_loss_units,
                           'actual_training_donors':len({r['donor_id'] for r in training}),
                           'attack_scoring_seconds':attack_seconds,
                           'site_upload_payload_bytes':payload_bytes*len(uploads),
                           'global_broadcast_payload_bytes':payload_bytes*len(uploads),
                           'donor_slot_payload_bytes':payload_bytes*len(local) if local else 0,
                           'communication_scope':'trainable_tensor_payload_only_excludes_transport_and_optimizer',
                           'utility_type': 'validation_loss_proxy',
                           'mean_member_exposures': float(np.mean(list(exposures.values()))),
                           'optimization_steps': optimization_steps,
                           'training_update_seconds': training_seconds,
                           'attack_validation_seconds': time.perf_counter() - evaluation_started,
                           'training_peak_cuda_memory_bytes': training_memory,
                           'wall_seconds': time.perf_counter() - started,
                           'cuda_peak_memory_bytes': int(torch.cuda.max_memory_allocated(config['device']))
                           if str(config['device']).startswith('cuda') else 0,
                           **(smoother.get_stats() if smoother else {})})
        write_records(output / 'round_metrics.csv', round_rows)
        write_records(output/'donor_exposure_history.csv',exposure_history)
        write_records(output / 'attack_scores.csv', scores)
        write_json(output / 'privacy_ledger.json', privacy + [d for d in comparison.diagnostics if 'composed_epsilon' in d])
        write_records(output / 'defense_diagnostics.jsonl', defense_diagnostics + comparison.diagnostics + comparison.hooks.diagnostics)
        print(f"round {round_num}/{config['rounds']}: validation_loss={round_rows[-1]['validation_loss']:.6g}", flush=True)
    write_records(output / 'exposures.csv', [{'candidate_id': row['candidate_id'], 'donor_id': row['donor_id'],
                  'site': row['site'], 'training_exposures': exposures[row['candidate_id']]} for row in rows])
    donor_exposures, donor_roles = Counter(), {}
    for row in rows:
        key = row['site'], row['donor_id']
        donor_exposures[key] += exposures[row['candidate_id']]
        donor_roles[key] = row['split']
    membership_audit = [{'site': site, 'donor_id': donor, 'cohort': cohort,
                         'planned_role': donor_roles[site, donor],
                         'observed_member': int(count > 0), 'actual_candidate_exposures': count}
                        for (site, donor), count in sorted(donor_exposures.items())]
    if any(bool(r['observed_member']) != (r['planned_role'] == train_role) for r in membership_audit):
        raise ValueError('Actual donor training exposure disagrees with the frozen membership assignment')
    write_records(output / 'actual_donor_membership.csv', membership_audit)
    write_json(output / 'completion.json', {'status': 'complete', 'rounds': config['rounds'],
               'score_rows': len(scores), 'n_training_donors': len({r['donor_id'] for r in training}),
               'ga_for_central_dp': 'privileged_server_access_outside_central_DP_global_release_guarantee',
               'local_training_unit': config['local_training_unit']})
    return output
