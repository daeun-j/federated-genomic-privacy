"""One native inference task per process, releasing its GPU allocations on exit."""
from __future__ import annotations

from pathlib import Path
import sys
import json

from .common import digest, load, save


def assess(request):
    """Run a validation/test probe and, for development only, shadow OOF attacks."""
    import numpy as np
    from fedgfm_privacy.core.io import read_records, write_records
    from fedgfm_privacy.core.utility import export_embeddings, evaluate_embeddings, bootstrap_embeddings
    request = Path(request)
    task = load(request)
    path = Path(task['config'])
    config = load(path)
    split, number, privacy = task['split'], task['number'], task['privacy']
    development = config['public_phase'] == 'development'
    if development and (config['cohort'] != 'shadow' or split != 'validation'):
        raise ValueError('Development assessments must use shadow runs and validation utility.')
    if privacy and not development:
        raise ValueError('OOF privacy is a development selection criterion, not a target-fit attack.')
    family = 'GSFM' if config['adapter'] == 'gsfm' else 'GEFM'
    run = Path(config['output'])
    checkpoint = run / f'checkpoint_{number:04d}.pt'
    output = request.parent
    exported = export_embeddings(config, checkpoint, read_records(config['utility_manifests'][family]),
                                 output / 'embeddings', split=split)
    metrics = evaluate_embeddings(exported)
    tasks=json.loads(metrics['task_metrics_json']) if isinstance(metrics.get('task_metrics_json'),str) else []
    if family=='GSFM':
        from fedgfm_privacy.downstream.gsfm import evaluate_linear_probe
        for name,filename in zip(exported['task_names'],exported['embeddings']):
            with np.load(filename,allow_pickle=False) as data:
                values=evaluate_linear_probe(data['train_x'],data['train_y'],data['eval_x'],data['eval_y'])
            for metric in ('mcc','auroc'):
                if metric in values:tasks.append(dict(task=name,metric=metric,utility=values[metric]))
    elif 'macro_f1' in metrics:
        tasks.append(dict(task=exported['task_names'][0],metric='macro_f1',utility=metrics['macro_f1']))
    metrics['task_metrics_json']=json.dumps(tasks,sort_keys=True)
    draws = bootstrap_embeddings(exported, repeats=2000, seed=1729)
    if not np.isfinite(metrics['utility']) or not np.isfinite(draws).all():
        raise FloatingPointError('Non-finite downstream utility; no assessment is certified.')
    save(output / 'draws.json', draws)
    if privacy:
        from fedgfm_privacy.core.defense_tuning import crossfit_scores, privacy_summary
        values = read_records(run / 'attack_scores.csv')
        actual = {r['donor_id']: int(r['observed_member'])
                  for r in read_records(run / 'actual_donor_membership.csv')}
        if not values or any(int(r['member']) != actual.get(r['donor_id']) or r['cohort'] != 'shadow' for r in values):
            raise ValueError('Development scores have target data or incorrect realized exposure labels.')
        oof, folds = crossfit_scores(values)
        metrics.update(privacy_summary(oof, repeats=2000))
        write_records(output / 'OOF.csv', oof)
        save(output / 'folds.json', folds)
    # Keep one explicit endpoint identifier for the frozen DP comparison.
    # Per-round identifiers append r<round> and are never matched to another round.
    metrics.update(backbone=config['backbone'], family=family, seed=config['seed'],
        experiment_id=config['experiment_id'], defense=config['defense'],
        training_protocol=config['training_protocol'], split=split, round=number,
        config_id=f'{config["experiment_id"]}:{config["backbone"]}:s{config["seed"]}' +
                  (f':r{number}' if number != config['rounds'] else ''),
        epsilon=config['dp']['epsilon'] if config['defense'] in ('donor_cdp', 'donor_ldp') else '',
        binding=dict(config=digest(path), checkpoint=digest(checkpoint), privacy=privacy),
        checkpoint_sha256=digest(checkpoint), utility_draws_path=str(output / 'draws.json'),
        draws_sha256=digest(output / 'draws.json'),
        utility_ci_low=float(np.quantile(draws, .025)), utility_ci_high=float(np.quantile(draws, .975)))
    save(output / 'RESULT.json', metrics)


if __name__ == '__main__':
    if sys.argv[1] == 'assess':
        from .runtime import install
        install(load(load(sys.argv[2])['config']))
        assess(sys.argv[2])
    elif sys.argv[1] == 'train':
        config=load(sys.argv[2])
        from .runtime import install
        install(config)
        from fedgfm_privacy.core.training import run_training
        try:
            run_training(config,cohort=config['cohort'])
        except FloatingPointError as error:
            if config.get('public_phase')=='development' and str(error) in ('Non-finite local training loss','Non-finite aggregated global parameters'):
                save(Path(config['output'])/'numerical_failure.json',dict(
                    status='explicit_nonfinite_training_failure',exception_type='FloatingPointError',
                    reason=str(error),config_sha256=digest(sys.argv[2]),cohort=config['cohort']),frozen=True)
            raise
    else:raise ValueError('Unknown worker task')
