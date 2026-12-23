"""Portable data and model setup for a workspace outside the checkout."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil

from .common import REPOSITORY, defense_methods, digest, load, save, script
from fedgfm_privacy.downstream.gsfm import NT_TASKS, SUITES


def helper():
    """Reuse the source-download/identity checks used by the research pipeline."""
    filename = REPOSITORY / 'scripts/prepare_sources.py'
    spec = importlib.util.spec_from_file_location('public_data_source_helpers', filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_policy(policy, catalog=None):
    """Check that the protocol file is self-consistent; its numeric values are free to change.

    Rounds, batch size, local epochs, weight decay, learning rates, epsilon and the
    seed come from the protocol/reproduction files. Only the no-target-tuning rules
    and internal consistency are enforced here.
    """
    policy = dict(policy)
    for key, default in (('local_epochs', 1), ('weight_decay', 0.01), ('gradient_clip', None),
                         ('exposure_local_epochs', 4), ('model_search_reference_learning_rate', 1e-4),
                         ('model_batch_sizes', {}), ('utility_suites', ['genomic_benchmarks']),
                         ('utility_nt_tasks', list(NT_TASKS)), ('utility_train_cap', 2000), ('utility_eval_cap', 500)):
        policy.setdefault(key, default)
    def positive_int(name, value):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'protocol {name} must be a positive integer.')
    for name in ('rounds', 'batch_size', 'local_epochs'):
        positive_int(name, policy.get(name))
    if policy.get('target_data_used_for_selection') is not False or policy.get('test_utility_used_for_selection') is not False:
        raise ValueError('Target data and test utility cannot select settings.')
    if not isinstance(policy.get('weight_decay'), (int, float)) or policy['weight_decay'] < 0:
        raise ValueError('protocol weight_decay must be a non-negative number.')
    clip = policy.get('gradient_clip')
    if clip is not None and (not isinstance(clip, (int, float)) or clip <= 0):
        raise ValueError('protocol gradient_clip must be null or positive.')
    if list(policy.get('checkpoints', [])) != [policy['rounds']]:
        raise ValueError('The public workflow evaluates the final round only: checkpoints must equal [rounds].')
    seeds = policy.get('final_seeds')
    if not isinstance(seeds, list) or len(seeds) != 1:
        raise ValueError('The public report supports exactly one final seed; run another seed in a new workspace.')
    grid = policy.get('epsilon_grid')
    if not grid or policy.get('final_epsilon') not in grid:
        raise ValueError('final_epsilon must be one value of epsilon_grid.')
    if not policy.get('primary_methods'):
        raise ValueError('primary_methods cannot be empty.')
    if not policy['utility_suites'] or set(policy['utility_suites']) - set(SUITES):
        raise ValueError('utility_suites must be a non-empty subset of ' + ', '.join(SUITES))
    if not policy['utility_nt_tasks'] or set(policy['utility_nt_tasks']) - set(NT_TASKS):
        raise ValueError('utility_nt_tasks must be a non-empty subset of the supported Nucleotide Transformer tasks.')
    positive_int('utility_train_cap', policy['utility_train_cap'])
    positive_int('utility_eval_cap', policy['utility_eval_cap'])
    if not isinstance(policy.get('model_batch_sizes', {}), dict) or (
            catalog is not None and set(policy.get('model_batch_sizes', {})) - set(catalog)):
        raise ValueError('model_batch_sizes must map supported model names to batch sizes.')
    for name, size in policy.get('model_batch_sizes', {}).items():
        positive_int('model_batch_sizes.' + name, size)
    return policy


def batch_size(policy, model):
    """One declared batch size per protocol, with an explicit per-model override."""
    return policy.get('model_batch_sizes', {}).get(model, policy['batch_size'])


def initialize(workspace, models, device='cuda:0', *, policy=None, reproduction=None, defenses=None):
    """Create explicit absolute runtime paths from a relocatable checkout."""
    root = Path(workspace).resolve()
    if root == REPOSITORY or REPOSITORY in root.parents:
        raise ValueError('Choose a workspace outside the GitHub checkout.')
    catalog = load(REPOSITORY / 'configs/models.json')
    if len(models) != 1 or set(models) - set(catalog):
        raise ValueError('Choose one supported model per workspace from configs/models.json.')
    public_policy = load(policy or REPOSITORY / 'configs/protocol.json')
    declared = defense_methods(public_policy['primary_methods'])
    selected = declared if defenses is None else defense_methods(defenses)
    if not set(selected).issubset(declared):
        raise ValueError('--defenses must be included in the selected policy primary_methods.')
    public_policy['primary_methods'] = selected
    public_policy = validate_policy(public_policy, catalog)
    reference_source = Path(reproduction or REPOSITORY / 'configs/reproduction.json')
    reference = load(reference_source)
    if set(models) - set(reference['models']):
        raise ValueError('The reproduction file has no entry for ' + ', '.join(sorted(set(models) - set(reference['models']))))
    root.mkdir(parents=True, exist_ok=True)
    save(root / 'reproduction.json', reference, frozen=True)
    families = sorted({catalog[name]['family'] for name in models})
    settings = dict(schema='fedgfm-public-workspace-v1', workspace=str(root), models=list(models),
                    device=device, protocol=public_policy,
                    model_catalog_sha256=digest(REPOSITORY / 'configs/models.json'),
                    reproduction_sha256=digest(root / 'reproduction.json'))
    paths = load(REPOSITORY / 'configs/paths_template.json')
    paths.update(data_root=str(root / 'data'), native_assets_root=str(root / 'assets'),
                 work_root=str(root / 'study'), device=device,
                 source_path_prefix=str(root / 'data'),
                 arms={family: paths['arms'][family] for family in families},
                 # LR search is native; LF/AS and DP use the bounded public controller.
                 model_search_required=True, defense_search_required=True,
                 dp_search_required=False, review_models=list(models),
                 rounds=public_policy['rounds'], seeds=public_policy['final_seeds'],
                 checkpoints=public_policy['checkpoints'], epsilons=public_policy['epsilon_grid'],
                 utility_manifests={family: str(root / 'data/utility_v1' /
                     ('gsfm_grouped' if family == 'GSFM' else 'gefm') / 'utility.jsonl.gz')
                     for family in families}, models={})
    for name in models:
        entry = catalog[name]
        override = dict(checkpoint_path=str(root / 'models' / entry['folder']),
                        max_tokens=(16907 if name == 'scbert' else entry['max_tokens']), cell_microbatch_size=entry.get('cell_microbatch_size',1), lora=None, trainable_regex=None)
        # Every backbone, including its embeddings and prediction head, is fully fine-tuned.
        override.update(lora=None, trainable_regex=None, finetuning_mode='full')
        if name.startswith('geneformer'):
            override.update(vocab_path=str(root / 'assets/geneformer/v1/token_dictionary_gc30M.pkl'),
                            gene_median_path=str(root / 'assets/geneformer/v1/gene_median_dictionary_gc30M.pkl'))
        elif name == 'scbert':
            override['model_args_path'] = str(root / 'assets/scbert/args.json')
        paths['models'][entry['template']] = override
    save(root / 'experiment.json', settings, frozen=True)
    save(root / 'paths.json', paths, frozen=True)
    return settings


def prepare_data(paths, families):
    """Download raw sources, reconstruct queries and freeze source-only donor roles."""
    source = helper()
    for family in families:
        if family not in paths['arms']:
            raise ValueError(f'{family} is not enabled in this workspace.')
        if family == 'GSFM':
            source.prepare_gsfm(paths)
        else:
            source.prepare_gefm(paths)
    # The downloader and split are deliberately one immutable source transaction:
    # no new target-score-dependent split is chosen on a repeated invocation.
    return {family: source.check_counts(Path(paths['data_root']) / paths['arms'][family],
              source.GSFM_COUNTS if family == 'GSFM' else source.GEFM_COUNTS)
            for family in families}


def prepare_utility(paths, protocol=None):
    """Construct raw, labelled, donor/group-disjoint downstream benchmarks."""
    source = helper()
    root = Path(paths['data_root'])
    if 'GSFM' in paths['arms']:
        manifest = Path(paths['utility_manifests']['GSFM'])
        if not (manifest.parent / 'READY.json').exists():
            protocol = validate_policy(protocol) if protocol else validate_policy(load(REPOSITORY / 'configs/protocol.json'))
            script('prepare_gsfm_utility.py', '--output', manifest.parent,
                   '--privacy-manifest', root / paths['arms']['GSFM'] / 'candidates.jsonl.gz',
                   '--source-revision', source.BENCHMARK_REVISION,
                   '--suites', *protocol['utility_suites'], '--nt-tasks', *protocol['utility_nt_tasks'],
                   '--train-cap', protocol['utility_train_cap'], '--eval-cap', protocol['utility_eval_cap'])
    if 'GEFM' in paths['arms']:
        manifest = Path(paths['utility_manifests']['GEFM'])
        if not (manifest.parent / 'selection.json').exists():
            script('prepare_onek1k_utility.py', 'prepare', '--metadata', root / 'gefm/OneK1K_author_pools',
                   '--assignments', root / paths['arms']['GEFM'] / 'donor_assignments.csv',
                   '--output', manifest.parent)
        if not (manifest.parent / 'READY.json').exists():
            script('prepare_onek1k_utility.py', 'download', '--output', manifest.parent)
    return source.check_utility(paths)


def snapshot_model(repository, target, *, revision=None):
    """Resolve and save the exact HF revision before downloading large files."""
    from huggingface_hub import HfApi, snapshot_download
    target = Path(target)
    request = target.parent / (target.name + '.download_request.json')
    marker = target.parent / (target.name + '.download_complete.json')
    if marker.exists():
        previous = load(marker)
        for filename, expected in previous['files'].items():
            if digest(target / filename) != expected:
                raise ValueError(f'Downloaded weights/code changed: {target / filename}')
        return
    if request.exists():
        fixed = load(request)
        if fixed['repository'] != repository or (revision and fixed['revision'] != revision):
            raise ValueError('Requested model revision differs from the frozen download request.')
    else:
        fixed = {'repository': repository, 'revision': revision or HfApi().model_info(repository).sha}
        save(request, fixed, frozen=True)
    snapshot_download(repository, revision=fixed['revision'], local_dir=str(target))
    files = {str(p.relative_to(target)): digest(p) for p in sorted(target.rglob('*'))
             if p.is_file() and '.cache' not in p.parts}
    if 'config.json' not in files or not any(name.endswith(('.bin', '.safetensors')) for name in files):
        raise ValueError('A configuration and original model weights are required; no random fallback.')
    save(marker, {**fixed, 'files': files}, frozen=True)


def download_models(root, settings, paths):
    """Download supported public checkpoints and preserve third-party provenance."""
    catalog = load(REPOSITORY / 'configs/models.json')
    for name in settings['models']:
        entry = catalog[name]
        target = Path(paths['models'][entry['template']]['checkpoint_path'])
        if name.startswith('geneformer'):
            script('download_geneformer_v1.py', '--output', root / 'models', '--models', name)
            script('prepare_donor_native_inputs.py', 'assets', '--assets', paths['native_assets_root'],
                   '--models', name)
            if load(target / 'download_provenance.json')['revision'] != entry['revision']:
                raise ValueError('Geneformer revision differs from the public catalog.')
        elif name == 'dnabert2':
            # The official tensors/tokenizer are combined with a source-hash-checked
            # no-FlashAttention implementation, exactly as documented in MODELS.md.
            from .dnabert_download import download
            source = download(root / 'downloads/dnabert2')
            marker = target / 'download_provenance.json'
            provenance = load(root / 'downloads/dnabert2/MODEL_DOWNLOAD.json')
            if marker.exists():
                if load(marker) != provenance:
                    raise ValueError('DNABERT-2 provenance changed.')
                for filename, expected in provenance['files'].items():
                    if digest(target / filename) != expected:
                        raise ValueError('DNABERT-2 weights or compatibility code changed.')
            else:
                if target.exists():
                    raise FileExistsError(f'Untracked target model folder: {target}')
                shutil.copytree(source, target)
                save(marker, provenance, frozen=True)
        elif name == 'scbert':
            from .scbert_download import download
            download(root,paths['native_assets_root'])
        else:
            snapshot_model(entry['repository'], target, revision=entry.get('revision'))
        for filename, expected in entry.get('expected_weight_sha256', {}).items():
            if not ((target if target.is_file() else target / filename)).is_file() or digest(target if target.is_file() else target / filename) != expected:
                raise ValueError('Downloaded model weights differ from the recorded reference: ' + name)


def configure(paths, models, protocol):
    """Bind prepared sources, utility and policy hashes to native model configs."""
    from fedgfm_privacy.core.parameter_provenance import export
    from fedgfm_privacy.core.model_configuration import configure as core_configure
    work = Path(paths['work_root'])
    export(work / 'provenance',
           search_policy=load(REPOSITORY / 'configs/defense_search.json'),
           dp_search_policy=load(REPOSITORY / 'configs/dp_search.json'),
           model_search_policy=load(REPOSITORY / 'configs/learning_rate_search.json'))
    registry = core_configure(paths, REPOSITORY, models)
    if any(row['status'] != 'configured_native_preflight_pending' for row in registry):
        raise ValueError('Raw source preparation is incomplete; inspect configuration_status.json.')
    for row in registry:
        primary = Path(row['config'])
        value = load(primary)
        # Fix one optimizer batch size per protocol before LR search. A memory
        # workaround must not silently change the selected optimization branch.
        value['batch_size'] = batch_size(protocol, row['backbone'])
        value['local_epochs'] = protocol['local_epochs']
        value['weight_decay'] = protocol['weight_decay']
        value['gradient_clip'] = protocol['gradient_clip']
        value['model_search_reference_learning_rate'] = protocol['model_search_reference_learning_rate']
        value['lora'] = None
        value['trainable_regex'] = None
        value['finetuning_mode'] = 'full'
        value['model_tuning_root'] = str(work / 'model_tuning/site_fedavg')
        save(primary, value)
        for branch in ('site_fedavg', 'donor_matched'):
            save(work / 'branch_configs' / row['backbone'] / (branch + '.json'),
                 {**value, 'batch_size': batch_size(protocol, row['backbone']),
                  'model_tuning_root': str(work / 'model_tuning' / branch)})
    if models == ['scbert']:
        summary=Path(paths['data_root'])/paths['arms']['GEFM']/'native_inputs/scbert/native_input_summary.json'
        if summary.exists():
            from .scbert_profile import configure_profile
            configure_profile(paths)
    return registry
