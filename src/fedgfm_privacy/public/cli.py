"""One readable command per reproducibility stage; run --help before downloading data."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .common import REPOSITORY, checked_call, configured, defense_methods, digest, load, lock, save, script

GPU_STAGES = {'preflight', 'pretrained', 'lr-search', 'develop', 'train', 'report', 'alleles'}
STAGES = ['data', 'split', 'utility-data', 'models', 'configure', 'native-export', 'audit',
          'preflight', 'pretrained', 'lr-search', 'freeze', 'develop', 'plan', 'train',
          'report', 'alleles', 'status', 'run-all', 'export', 'prune-lr', 'recover']


def parser(modality=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--traceback', action='store_true', help='Keep a full Python traceback on failure.')
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('init', help='Create a portable experiment workspace outside this checkout.')
    q.add_argument('--workspace', type=Path, required=True)
    q.add_argument('--models', nargs='+', choices=sorted(load(REPOSITORY / 'configs/models.json')),
                   default=['geneformer-v1-10m'] if modality=='GEFM' else ['hyenadna-small'])
    q.add_argument('--device', default='cuda:0')
    q.add_argument('--policy', type=Path, help='Protocol JSON (rounds, batch_size, local_epochs, weight_decay, seed, epsilon...); default configs/protocol.json.')
    q.add_argument('--defenses', nargs='+', choices=defense_methods(),
                   help='Choose defenses for this workspace; omitted: all methods in the policy. '
                        'Each selected defense runs a target/shadow pair. Use a new workspace to change this choice.')
    q.add_argument('--reproduction', type=Path, help='Per-model learning rates and defense parameters; default configs/reproduction.json.')
    q = sub.add_parser('smoke', help='Offline CPU fixture on synthetic data; not biological evidence.')
    q.add_argument('--output', type=Path, required=True)
    sub.add_parser('doctor', help='Report installed versions without downloading data or allocating a model.')
    for name in STAGES:
        q = sub.add_parser(name)
        q.add_argument('--workspace', type=Path, required=True)
        if name == 'data':
            q.add_argument('--family', choices=['GSFM', 'GEFM'])
        if name in GPU_STAGES or name == 'run-all':
            q.add_argument('--min-free-gib', type=float, default=10., help='Launch-time gate, not a memory reservation.')
        if name == 'audit':
            q.add_argument('--similarity', action='store_true', help='Also compute source-only same-locus similarity audit.')
        if name == 'alleles':
            q.add_argument('--phase', required=True, choices=['pretrained', 'finetuned', 'both'])
        if name == 'train':
            q.add_argument('--limit', type=int, help='Run this many pending jobs; no partial report is certified.')
        if name == 'export':
            q.add_argument('--output', type=Path, required=True)
            q.add_argument('--include-individual-records', action='store_true',
                           help='Also export donor assignments/scores locally; review source terms before publishing.')
        if name == 'prune-lr':
            q.add_argument('--apply', action='store_true', help='Delete only the verified retired LR checkpoint inventory.')
        if name == 'recover':
            q.add_argument('--path', type=Path, required=True, help='Exact incomplete run/assessment/evidence folder to archive.')
    return p


def activate_model_runtime(settings):
    root=Path(settings['workspace']);paths=load(root/'paths.json')
    config=Path(paths['work_root'])/'model_configs'/(settings['models'][0]+'.json')
    os.environ['FEDGFM_MODEL_CONFIG']=str(config)
    os.environ['PYTHONPATH']=os.pathsep.join([str(REPOSITORY/'runtime'),str(REPOSITORY/'src'),os.environ.get('PYTHONPATH','')])
    from .runtime import install
    install(load(config))


def wait_for_memory(settings, minimum):
    """Wait for launch capacity only; another process may allocate memory later."""
    if minimum <= 0:
        raise ValueError('The free-memory threshold must be positive.')
    if not settings['device'].startswith('cuda'):
        return
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible:
        devices = [v.strip() for v in visible.split(',') if v.strip()]
    else:
        import torch
        devices = list(map(str, range(torch.cuda.device_count())))
    four = os.environ.get('FEDGFM_GENERATOR_FOUR') == '1'
    if four and len(devices) != 4:
        raise ValueError('Set CUDA_VISIBLE_DEVICES to four distinct GPUs for GENERATOR.')
    if not four:
        index = int(settings['device'].split(':')[1]) if ':' in settings['device'] else 0
        if index >= len(devices):
            raise ValueError('The configured CUDA device is not visible.')
        devices = [devices[index]]
    while True:
        free = {d: float(subprocess.check_output(['nvidia-smi', '-i', d, '--query-gpu=memory.free',
                        '--format=csv,noheader,nounits'], text=True).strip()) / 1024 for d in devices}
        if min(free.values()) >= minimum:
            return
        print('WAIT_GPU_FREE_GIB', free, 'required_each', minimum, flush=True)
        time.sleep(30)


def config_files(paths, settings):
    return [Path(paths['work_root']) / 'model_configs' / (model + '.json') for model in settings['models']]


def execute(stage, root, settings, paths, args):
    """Each stage has visible inputs/outputs; expensive stages are never hidden in status."""
    from . import setup
    from . import experiments as X
    if stage in GPU_STAGES:
        activate_model_runtime(settings)
        wait_for_memory(settings, getattr(args, 'min_free_gib', 10.))
    if stage == 'data':
        families = [args.family] if getattr(args, 'family', None) else list(paths['arms'])
        save(root / 'DATA_READY.json', setup.prepare_data(paths, families))
    elif stage == 'split':
        source = setup.helper()
        report = {family: source.check_counts(Path(paths['data_root']) / relative,
                      source.GSFM_COUNTS if family == 'GSFM' else source.GEFM_COUNTS)
                  for family, relative in paths['arms'].items()}
        save(root / 'SPLIT_VERIFIED.json', dict(role_counts=report,
            split_creation='source-only immutable role assignment is part of the data stage',
            target_or_attack_data_used_to_choose_roles=False))
    elif stage == 'utility-data':
        save(root / 'UTILITY_READY.json', setup.prepare_utility(paths, settings['protocol']))
    elif stage == 'models':
        setup.download_models(root, settings, paths)
    elif stage == 'configure':
        setup.configure(paths, settings['models'], settings['protocol'])
    elif stage == 'native-export':
        catalog = load(REPOSITORY / 'configs/models.json')
        expression = [m for m in settings['models'] if catalog[m]['family'] == 'GEFM']
        if expression:
            script('native_models.py', 'native-export', '--paths', root / 'paths.json', '--models', *expression)
            setup.configure(paths, settings['models'], settings['protocol'])
    elif stage == 'audit':
        from .audit import audit_sources
        audit_sources(root, paths, similarity=getattr(args, 'similarity', False))
    elif stage == 'preflight':
        script('native_models.py', 'preflight', '--paths', root / 'paths.json', '--models', *settings['models'])
        from fedgfm_privacy.core.provenance import export_active
        export_active(REPOSITORY, paths['work_root'], paths)
    elif stage == 'pretrained':
        from fedgfm_privacy.core.defense_tuning import original_entries
        from fedgfm_privacy.core.review_workflow import export_pretrained
        from fedgfm_privacy.core.native_preflight import require_native_preflight
        for filename in config_files(paths, settings):
            require_native_preflight(load(filename))
        entries = original_entries([load(p) for p in config_files(paths, settings)],
                    settings['protocol']['final_seeds'], Path(paths['work_root']) / 'pretrained_configs')
        export_pretrained(entries, Path(paths['work_root']) / 'pretrained_only', repeats=2000)
    elif stage == 'lr-search':
        from fedgfm_privacy.core.model_tuning import search
        from fedgfm_privacy.core.io import write_records
        selected_rows = []
        for model in settings['models']:
            for branch in ('site_fedavg',):
                filename = Path(paths['work_root']) / 'branch_configs' / model / (branch + '.json')
                # Separate auxiliary roots preserve protocol-specific batch sizes.
                selected_rows.extend(search(paths, [filename], branches=[branch]))
        write_records(Path(paths['work_root']) / 'model_tuning/SELECTED_MODEL_PARAMETERS.csv', selected_rows)
    elif stage == 'freeze':
        X.freeze(root, settings, paths)
    elif stage == 'develop':
        X.freeze(root, settings, paths)
        X.development(root, settings, paths)
    elif stage == 'plan':
        X.final_plan(root, settings, paths)
    elif stage == 'train':
        entries = X.final_plan(root, settings, paths)
        pending = [row for row in entries if not (Path(load(row['config'])['output']) / 'completion.json').exists()]
        limit = getattr(args, 'limit', None)
        if limit is not None and limit <= 0:
            raise ValueError('--limit must be positive.')
        for entry in pending if limit is None else pending[:limit]:
            wait_for_memory(settings, getattr(args, 'min_free_gib', 10.))
            X.train_one(Path(entry['config']))
        for entry in entries:
            run = Path(load(entry['config'])['output'])
            if (run / 'completion.json').exists():
                X.train_one(Path(entry['config']))
    elif stage == 'report':
        from .report import report
        report(root, settings, paths)
    elif stage == 'alleles':
        from .alleles import run
        run(root, settings, paths, phase=args.phase)
    elif stage == 'export':
        from .release import export
        export(root, settings, paths, args.output, include_individual=args.include_individual_records)
    elif stage == 'prune-lr':
        from .release import prune_lr
        prune_lr(root, settings, paths, apply=args.apply)
    elif stage == 'recover':
        path = args.path.resolve()
        if not path.is_relative_to(root) or path == root or path.is_symlink():
            raise ValueError('Archive only an exact child folder of this experiment workspace.')
        if not path.is_dir() or (path / 'completion.json').exists() or (path / 'DONE.json').exists():
            raise ValueError('Only incomplete folders without completion evidence can be archived.')
        if path.parts[len(root.parts)] not in {'runs', 'development', 'assessments', 'results'}:
            raise ValueError('Recovery is limited to runs, development, assessments and results.')
        target = root / 'interrupted' / str(time.time_ns()) / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        path.rename(target)
        print('PRESERVED_INCOMPLETE', target)
    elif stage == 'status':
        entries = load(root / 'FINAL_PLAN.json') if (root / 'FINAL_PLAN.json').exists() else []
        completed = sum((Path(load(r['config'])['output']) / 'completion.json').exists() for r in entries)
        print(json.dumps(dict(workspace=str(root), models=settings['models'], final_jobs=len(entries),
            defenses=settings['protocol']['primary_methods'],
            completed_training_runs=completed, development_selected=(root / 'DEFENSE_SELECTION.json').exists(),
            report_complete=(root / 'results/COMPLETE.json').exists(),
            completion_is_not_public_publication=True), indent=2))
    elif stage == 'run-all':
        # Downloads/training are deliberately opt-in. CPU smoke is a separate
        # command, not a shortcut that can produce biological completion markers.
        args.similarity = True
        for step in ['data', 'split', 'utility-data', 'models', 'configure', 'native-export',
                     'audit', 'preflight', 'pretrained', 'freeze', 'plan', 'train', 'report']:
            print('STAGE', step, flush=True)
            execute(step, root, settings, paths, args)
    else:
        raise ValueError('Unknown workflow stage: ' + stage)


def main(argv=None, modality=None):
    arguments=list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0].lower() in ('gsfm','gefm'):
        modality=arguments.pop(0).upper()
    p = parser(modality)
    args = p.parse_args(arguments)
    try:
        if args.command == 'doctor':
            packages = {}
            for name in ['torch', 'numpy', 'scipy', 'scikit-learn', 'transformers', 'peft',
                         'anndata', 'cellxgene-census', 'huggingface-hub', 'flash-attn']:
                try:
                    packages[name] = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    packages[name] = 'not installed'
            print(json.dumps(dict(python=sys.version, packages=packages, model_execution_verified=False), indent=2))
            return
        if args.command == 'smoke':
            from .smoke import run
            print(run(args.output))
            return
        if args.command == 'init':
            catalog=load(REPOSITORY/'configs/models.json')
            if modality and any(catalog[m]['family']!=modality for m in args.models):
                raise ValueError('Choose a model from the selected modality')
            from .setup import initialize
            with lock(args.workspace):
                initialize(args.workspace, args.models, args.device, policy=args.policy, reproduction=args.reproduction,
                           defenses=args.defenses)
            print('INITIALIZED', args.workspace.resolve())
            return
        root, settings, paths = configured(args.workspace)
        if modality and set(paths['arms'])!={modality}:
            raise ValueError('Workspace belongs to another modality')
        with lock(root):
            execute(args.command, root, settings, paths, args)
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError, subprocess.CalledProcessError) as error:
        if args.traceback:
            raise
        p.exit(2, f'ERROR: {error}\nUse --traceback before the command for diagnostic details.\n')


if __name__ == '__main__':
    main()
