"""Utility evaluation from frozen embeddings with explicit validation/test roles."""
from __future__ import annotations

import numpy as np
import json
import hashlib


def evaluate_embeddings(config):
    """Evaluate the same held-out set across defenses; never use test for matching.

    GSFM NPZ: train_x, train_y, eval_x, eval_y, train_donors, eval_donors.
    GEFM NPZ: embeddings, labels, donors. Labels are only used to score ARI.
    All GSFM tasks receive equal weight, and their names must be identical across
    compared runs. Embedding extraction stays in the model-specific upstream adapter.
    """
    from ..downstream.gsfm import evaluate_linear_probe
    from ..downstream.gefm import cell_type_clustering_ari
    if config['split'] not in {'validation', 'test'}:
        raise ValueError('Utility split must be declared')
    if not config['embeddings'] or len(config.get('task_names', [])) != len(config['embeddings']):
        raise ValueError('Provide one task name for each embedding file')
    values = [];task_metrics=[]
    for task,path in zip(config['task_names'],config['embeddings']):
        data = np.load(path, allow_pickle=False)
        if config['family'] == 'GSFM':
            train_key = 'train_groups' if 'train_groups' in data else 'train_donors'
            eval_key = 'eval_groups' if 'eval_groups' in data else 'eval_donors'
            if set(data[train_key].astype(str)) & set(data[eval_key].astype(str)):
                raise ValueError('GSFM utility train/evaluation groups overlap')
            result = evaluate_linear_probe(data['train_x'], data['train_y'], data['eval_x'], data['eval_y'])
            values.append(float(result['accuracy']))
        elif config['family'] == 'GEFM':
            if config.get('utility_protocol')=='donor_linear_probe_v4':
                from .utility_contract import evaluate_probe
                probe_result=evaluate_probe(data);values.append(probe_result['utility'])
            else:
                values.append(float(cell_type_clustering_ari(data['embeddings'], data['labels'])))
        else:
            raise ValueError('Unknown utility family')
        task_metrics.append({'task':task,'utility':values[-1],
            'metric':'accuracy' if config['family']=='GSFM' else
                'donor_equal_balanced_accuracy' if config.get('utility_protocol')=='donor_linear_probe_v4' else 'cell_type_clustering_ari'})
    result = {**{k: config[k] for k in ('family', 'backbone', 'defense', 'seed', 'split', 'config_id')},
            'experiment_id': config.get('experiment_id', config['config_id']),
            'training_protocol': config.get('training_protocol', ''),
            'training_donor_fraction': config.get('training_donor_fraction',1.),
            'training_total_rounds':config.get('training_total_rounds',config.get('round','')),
            'run_config_id':config.get('run_config_id',config['config_id']),
            'round': config.get('round', ''),
            'epsilon': config.get('epsilon', ''), 'utility': float(np.mean(values)),
            'utility_metric': 'composite_accuracy' if config['family'] == 'GSFM' else 'cell_type_clustering_ari',
            'n_tasks': len(values), 'tasks': ','.join(config.get('task_names', []))}
    if config.get('utility_protocol')=='donor_linear_probe_v4':
        result.update(probe_result)
    result['task_metrics_json']=json.dumps(task_metrics,sort_keys=True)
    if config.get('utility_input_sha256'):result['utility_input_sha256']=config['utility_input_sha256']
    for name in ('checkpoint_sha256','local_epochs','learning_rate','clip_norm','dp_selected_arm_id',
                 'DP_selection_sha256','selected_model_learning_rate','model_selection_sha256'):
        if name in config:result[name]=config[name]
    return result


def encode_record(adapter, row):
    """One frozen representation per labelled record.

    Variant records (ClinVar) carry the reference window in `ref_sequence` and the
    alternative-allele window in `sequence`; they are represented as
    [ref, alt - ref] so a linear probe can see both context and the change.
    """
    value = adapter.encode(row)
    if row.get('ref_sequence'):
        import torch
        reference = adapter.encode({**row, 'sequence': row['ref_sequence']})
        value = torch.cat([reference, value - reference], dim=-1)
    return value


def export_embeddings(config, checkpoint, candidates, output, *, split='test'):
    """Export native frozen representations, not loss proxies.

    Utility candidates need task,label,evaluation_split,group_id. group_id is
    a real donor/locus/gene dependence identifier, never a fabricated donor.
    GEFM candidates must contain exactly one cell and its cell-type label.
    """
    from pathlib import Path
    from collections import defaultdict
    import torch
    from .adapters import build_adapter, set_mode
    from .training import load_parameters,load_buffers
    from .io import read_records, write_json, sha256
    if split not in {'validation', 'test'}:
        raise ValueError('split must be validation or test')
    for row in candidates:
        if not all(k in row for k in ('task', 'label', 'evaluation_split', 'group_id')):
            raise ValueError('Utility rows require task,label,evaluation_split,group_id')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'utility_config.json').exists():
        raise FileExistsError('Utility output already exists')
    state = torch.load(checkpoint, map_location='cpu')
    config = {**config, **state.get('config', {}), 'device': config['device']}
    from .protocol import verify_inputs
    verify_inputs(config)
    source = read_records(config['manifest'])
    protected = {r['donor_id'] for r in source if r['split'] in {'train', 'shadow_train'}}
    if config.get('study_profile') == 'donor_membership_v4':
        from .utility_contract import validate_manifest
        validate_manifest(candidates,source)
        if config.get('ordered_stages_required'):
            from .ordered_gates import require_utility
            require_utility(config)
        protected = {r['donor_id'] for r in source if r['split'] != 'validation'}
        if candidates[0]['family'] == 'GEFM':
            config['utility_native_input'] = True
    if any(r.get('donor_id') in protected for r in candidates):
        raise ValueError('Downstream utility donors overlap FL training donors')
    torch.manual_seed(config['seed'])
    selected_candidates=[r for r in candidates if r['evaluation_split'] in {'train',split}]
    adapter = build_adapter(config, selected_candidates)
    load_parameters(adapter.model, state['trainable_parameters'])
    if state.get('public_buffers') is not None:load_buffers(adapter.model,state['public_buffers'])
    set_mode(adapter.model, False, config['device'])
    tasks = defaultdict(list)
    with torch.no_grad():
        for row in selected_candidates:
            embedding = encode_record(adapter, row).detach().cpu().numpy()
            if embedding.ndim != 2 or len(embedding) != 1 or not np.isfinite(embedding).all():
                raise ValueError('One finite embedding per labelled utility record is required')
            tasks[row['task']].append((row, embedding[0]))
    family = candidates[0]['family']
    files, names = [], []
    for index, (task, records) in enumerate(sorted(tasks.items())):
        filename = output / f'task_{index:03d}.npz'
        if family == 'GSFM' or config.get('study_profile')=='donor_membership_v4':
            train = [(r, x) for r, x in records if r['evaluation_split'] == 'train']
            test = [(r, x) for r, x in records if r['evaluation_split'] == split]
            if not train or not test:
                raise ValueError('Each GSFM task needs labelled train and evaluation records')
            if {r['group_id'] for r, _ in train} & {r['group_id'] for r, _ in test}:
                raise ValueError('Utility dependence group crosses train/evaluation roles')
            extra=({'eval_pools':np.asarray([r['physical_batch_id'] for r,_ in test])}
                   if family=='GEFM' and all(r.get('physical_batch_id') for r,_ in test) else {})
            np.savez_compressed(filename, train_x=np.stack([x for _, x in train]),
                train_y=np.asarray([r['label'] for r, _ in train]),
                eval_x=np.stack([x for _, x in test]), eval_y=np.asarray([r['label'] for r, _ in test]),
                train_groups=np.asarray([r['group_id'] for r, _ in train]),
                eval_groups=np.asarray([r['group_id'] for r, _ in test]),**extra)
        else:
            test = [(r, x) for r, x in records if r['evaluation_split'] == split]
            if not test or any(len(r.get('cell_indices', [0])) != 1 for r, _ in test):
                raise ValueError('GEFM utility requires one individually labelled cell per record')
            if len({r['label'] for r, _ in test}) < 2:
                raise ValueError('GEFM ARI utility requires at least two actual cell-type labels; one-class ARI is not a useful match')
            np.savez_compressed(filename, embeddings=np.stack([x for _, x in test]),
                labels=np.asarray([r['label'] for r, _ in test]), donors=np.asarray([r['group_id'] for r, _ in test]))
        names.append(task)
        files.append(str(filename.resolve()))
    if not files:
        raise ValueError('No utility tasks selected')
    result = {k: config.get(k, '') for k in ('backbone', 'defense', 'seed', 'experiment_id', 'training_protocol')}
    result.update(family=family, split=split, round=int(state['round']), config_id=config.get('experiment_id', 'default'),
                  epsilon=config.get('dp', {}).get('epsilon', '') if config['defense'] in {'donor_cdp', 'donor_ldp'} else '', embeddings=files, task_names=names,
                  checkpoint_sha256=sha256(checkpoint), representation='native_unmasked_frozen_hidden_state',
                  group_unit='supplied_real_dependence_group', adapter_metadata=adapter.metadata())
    result['training_donor_fraction']=config.get('training_donor_fraction',1.)
    result['training_total_rounds']=config['rounds']
    result['local_epochs']=config.get('local_epochs',1)
    result['learning_rate']=config.get('learning_rate',1e-4)
    if config.get('expected_model_selection_sha256'):
        result.update(selected_model_learning_rate=config['selected_model_learning_rate'],
            model_selection_sha256=config['expected_model_selection_sha256'])
    if config['defense'] in {'donor_cdp','donor_ldp'}:
        result.update(learning_rate=config.get('learning_rate'),clip_norm=config['dp']['clip_norm'],
            dp_selected_arm_id=config.get('dp_selected_arm_id','legacy_fixed_setting'),
            DP_selection_sha256=config.get('expected_dp_selection_sha256',''))
    result['run_config_id'] = f"{result['config_id']}:{config['backbone']}:s{config['seed']}"
    result['config_id']=result['run_config_id']+(':'+f'r{state["round"]}' if config.get('utility_all_checkpoints') else '')
    result['utility_input_sha256']=hashlib.sha256(json.dumps({
        'declared_manifest_sha256':config.get('expected_utility_manifest_sha256',{}).get(family),
        'candidates':[{k:v for k,v in row.items() if k not in {'h5ad_path'}} for row in candidates]},sort_keys=True).encode()).hexdigest()
    if family=='GEFM' and config.get('study_profile')=='donor_membership_v4':
        result['utility_protocol']='donor_linear_probe_v4'
        result['probe_policy']='fixed_C1_train_donors_only; donor_type_equal_fit_weights; no_test_tuning'
    write_json(output / 'utility_config.json', result)
    return result


def bootstrap_embeddings(config, *, repeats=1000, seed=42, metric='utility'):
    """Resample real held-out groups; refit GEFM clustering within each draw.

    GSFM linear probe is fixed after fitting its independent train partition;
    uncertainty is conditional on that fitted probe and observed task list.
    """
    if config.get('utility_protocol')=='donor_linear_probe_v4':
        if len(config['embeddings'])!=1:raise ValueError('Declare a single fixed cell-type task')
        from .utility_contract import probe_draws
        return probe_draws(np.load(config['embeddings'][0],allow_pickle=False),repeats=repeats,seed=seed,metric=metric)
    if metric!='utility':raise ValueError('Secondary metric requires the donor cell-type probe')
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from ..downstream.gefm import cell_type_clustering_ari
    rng, tasks = np.random.default_rng(seed), []
    for path in config['embeddings']:
        data = np.load(path, allow_pickle=False)
        if config['family'] == 'GSFM':
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42, class_weight='balanced'))
            model.fit(data['train_x'], data['train_y'])
            groups = data['eval_groups'] if 'eval_groups' in data else data['eval_donors']
            tasks.append((groups.astype(str), (model.predict(data['eval_x']) == data['eval_y']).astype(float), None))
        else:
            tasks.append((data['donors'].astype(str), data['embeddings'], data['labels']))
    # Shared group multiplicities across tasks preserve repeated people/loci.
    from collections import defaultdict
    signatures = defaultdict(list)
    universe = sorted(set(g for groups, _, _ in tasks for g in groups))
    memberships = [set(groups) for groups, _, _ in tasks]
    for group in universe:
        signatures[tuple(i for i, members in enumerate(memberships) if group in members)].append(group)
    draws = []
    for _ in range(repeats):
        chosen = [g for _, stratum in sorted(signatures.items())
                  for g in rng.choice(stratum, len(stratum), replace=True)]
        values = []
        for groups, x, labels in tasks:
            indices = [i for g in chosen for i in np.flatnonzero(groups == g)]
            if not indices:
                raise ValueError('Bootstrap draw lacks an entire task; use appropriate task-specific dependence groups')
            if labels is None:
                values.append(float(x[indices].mean()))
            else:
                from sklearn.cluster import KMeans
                from sklearn.metrics import adjusted_rand_score
                k = len(np.unique(labels))
                if k < 2 or len(indices) < k:
                    raise ValueError('Too few held-out records for the prespecified clustering task')
                predicted = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(x[indices])
                values.append(float(adjusted_rand_score(labels[indices], predicted)))
        draws.append(float(np.mean(values)))
    return draws
