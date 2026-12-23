"""Offline CPU integration check. Every output is synthetic, never biological evidence."""
from pathlib import Path

from .common import digest, save
from fedgfm_privacy.core.io import read_records, write_records


def run(output):
    import torch
    import numpy as np
    from fedgfm_privacy.core.data import assign_donor_splits, validate_splits
    from fedgfm_privacy.core.training import run_training
    from fedgfm_privacy.core.statistics import evaluate_groups, donor_scores
    from fedgfm_privacy.core.external_observer import publish, prepare_queries, score, join_evaluation
    from fedgfm_privacy.core.adaptive_attacks import adaptive_attack, mixture_rows
    from fedgfm_privacy.core.dp_tuning import check_accounting
    from fedgfm_privacy.core.utility import export_embeddings, evaluate_embeddings, bootstrap_embeddings
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new smoke output directory; fixture outputs are immutable.')
    torch.set_num_threads(1)
    values = [dict(candidate_id=f'person{i}:q{j}', donor_id=f'person{i}', site=f'site{i % 2}',
                   family='GSFM', features=[i / 60, j / 4, (i + j) % 2], label=(i + j) % 2)
              for i in range(50) for j in range(4)]
    values = assign_donor_splits(values, seed=42, fractions=(.2, .2, .2, .2, .2))
    validate_splits(values)
    manifest = output / 'synthetic_membership.jsonl'
    write_records(manifest, values)
    benchmark = output / 'synthetic_utility.jsonl'
    write_records(benchmark, [dict(candidate_id=f'benchmark{i}', family='GSFM', group_id=f'locus{i}',
                  evaluation_split='train' if i < 20 else 'validation' if i < 30 else 'test',
                  task='synthetic_binary', label=i % 2, features=[i / 40, i % 2, (i % 3) / 3])
                  for i in range(40)])
    roster = output / 'public_roster.jsonl'
    write_records(roster, list({r['donor_id']: dict(donor_id=r['donor_id'], site=r['site']) for r in values}.values()))
    rows = []
    external_by = {}
    for defense in ('none', 'leakage_filter', 'advsmooth', 'donor_cdp', 'donor_ldp'):
        external_by[defense] = {}
        for cohort in ('target', 'shadow'):
            run = output / 'runs' / f'{defense}_{cohort}'
            config = dict(adapter='tiny', backbone='synthetic-tiny', manifest=str(manifest),
                query_manifest=str(manifest), output=str(run), device='cpu', seed=42,
                rounds=2, evaluate_rounds=[1, 2], local_epochs=1, learning_rate=.005,
                batch_size=2, defense=defense, local_training_unit='donor', training_protocol='donor_matched',
                public_normalizer=64, save_client_uploads=True, experiment_id=f'smoke_{defense}',
                dp=dict(epsilon=4., delta=1e-5, clip_norm=.2, public_normalizer=64, adjacency='add_remove', public_roster=str(roster)))
            run_training(config, cohort=cohort)
            raw = read_records(run / 'attack_scores.csv')
            assert all(r['cohort'] == cohort for r in raw)
            # Exercises publishing, label-free external scoring and label joining
            # on synthetic data only.
            publish(run, run / 'public_release')
            prepare_queries(manifest, run / 'owned_queries.jsonl',
                            candidate_ids={r['candidate_id'] for r in raw})
            score(run / 'public_release', run / 'owned_queries.jsonl', run / 'external', device='cpu')
            joined = join_evaluation(run / 'external', raw, public_bundle=run / 'public_release')
            external_by[defense][cohort] = joined
            if defense in ('donor_cdp', 'donor_ldp'):
                check_accounting(config, run)
            if cohort == 'target':
                rows.extend(raw)
        attacked, fits, _ = adaptive_attack(external_by[defense]['shadow'], external_by[defense]['target'],
                                            observation='external', estimator='logistic', attacks={'GD', 'RA'}, endpoint_only=False)
        assert fits and all(r['target_labels_used_for_fit_orientation_selection'] is False for r in fits)
        write_records(output / 'adaptive' / (defense + '.csv'), attacked + mixture_rows(attacked))
    write_records(output / 'raw_metrics_CI.csv', evaluate_groups(rows, repeats=20, seed=42))
    # Exercise the same frozen-embedding interface used by native downstream tasks.
    config['output'] = str(output / 'runs/none_target')
    config['defense'] = 'none'
    exported = export_embeddings(config, Path(config['output']) / 'checkpoint_0002.pt',
                                 read_records(benchmark), output / 'utility', split='test')
    utility = evaluate_embeddings(exported)
    draws = bootstrap_embeddings(exported, repeats=20, seed=1729)
    assert np.isfinite(utility['utility']) and np.isfinite(draws).all()
    save(output / 'SMOKE_COMPLETE.json', dict(synthetic_fixture_only=True, biological_results=False,
        trained_runs=10, independent_external_scoring=True, shadow_only_adaptive_fit=True,
        donor_cdp_and_ldp_accounting_checked=True, downstream_utility=utility,
        bootstrap_repeats=20, production_bootstrap_repeats=2000,
        manifest_sha256=digest(manifest)))
    return output
