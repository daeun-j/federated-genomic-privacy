"""Tests for split leakage, statistical interpretation and release reproducibility."""
from __future__ import annotations

import math

import numpy as np
import pytest

from fedgfm_privacy.core.data import (assign_donor_splits, deduplicate,
    nonoverlapping_windows, sequence_controls, validate_splits)
from fedgfm_privacy.core.privacy import gaussian_noise_multiplier, composed_epsilon
from fedgfm_privacy.core.statistics import membership_metrics, bootstrap_summary, frontier_bootstrap
from fedgfm_privacy.core.adaptive import shadow_attack


def candidates():
    return [{'candidate_id': f'{site}:{i}:{j}', 'donor_id': f'd{i}', 'site': site,
             'family': 'GSFM', 'features': [i, j, 1 if site == 'a' else 2]}
            for site in ('a', 'b') for i in range(20) for j in range(2)]


def test_donor_stays_in_one_role_across_sites():
    rows = assign_donor_splits(candidates())
    for donor in {r['donor_id'] for r in rows}:
        assert len({r['split'] for r in rows if r['donor_id'] == donor}) == 1
    validate_splits(rows)


def test_dedup_excludes_heldout_content_seen_during_training():
    rows = assign_donor_splits(candidates())
    train = next(r for r in rows if r['split'] == 'train')
    holdout = next(r for r in rows if r['split'] == 'holdout')
    holdout['sequence_hash'] = train['sequence_hash']
    with pytest.raises(ValueError, match='Exact duplicate'):
        validate_splits(rows)
    kept, removed = deduplicate(rows, policy='training_first')
    assert holdout['candidate_id'] in {r['candidate_id'] for r in removed}
    assert train['candidate_id'] in {r['candidate_id'] for r in kept}


def test_dedup_detects_cell_overlap_between_different_probe_batches():
    rows = assign_donor_splits(candidates())
    train = next(r for r in rows if r['split'] == 'train')
    holdout = next(r for r in rows if r['split'] == 'holdout')
    train['cell_profile_hashes'] = ['shared', 'a']
    holdout['cell_profile_hashes'] = ['shared', 'b']
    kept, removed = deduplicate(rows, policy='training_first')
    assert holdout['candidate_id'] in {r['candidate_id'] for r in removed}


def test_signed_auroc_does_not_turn_reversed_attack_into_success():
    metrics = membership_metrics([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
    assert metrics['auroc'] == 0.0
    assert metrics['signed_auroc_minus_chance'] == -0.5
    assert metrics['absolute_auroc_distance'] == 0.5
    assert metrics['tpr_at_1pct_fpr'] == 0.0
    assert metrics['low_fpr_status'] == 'sparse_tail'


def test_gaussian_accounting_composes_all_releases():
    for epsilon in (0.5, 1, 2, 8, 20):
        sigma = gaussian_noise_multiplier(epsilon, 1e-5, 200)
        assert composed_epsilon(sigma, 1e-5, 200) == pytest.approx(epsilon)
        assert composed_epsilon(sigma, 1e-5, 100) < epsilon


def test_dp_noise_is_not_recoverable_from_the_published_training_seed():
    import torch
    from fedgfm_privacy.core.privacy import DonorGaussian
    settings = dict(epsilon=2, delta=1e-5, rounds=2, clip_norm=1, normalizer=16)
    torch.manual_seed(42)
    first = DonorGaussian(**settings)
    left = first.release({'w': torch.zeros(32)})
    torch.manual_seed(42)
    second = DonorGaussian(**settings)
    right = second.release({'w': torch.zeros(32)})
    assert not torch.equal(left['w'], right['w'])
    assert first.report()['noise_rng'] == 'independent_private_seed_not_exported'


def test_local_running_statistics_are_reset_between_donors():
    import torch
    from fedgfm_privacy.core.training import buffer_snapshot, load_buffers
    model = torch.nn.BatchNorm1d(4)
    before = buffer_snapshot(model)
    model.train()
    model(torch.full((8, 4), 10.0))
    assert not torch.equal(model.running_mean, before['running_mean'])
    load_buffers(model, before)
    assert torch.equal(model.running_mean, before['running_mean'])


def test_missing_donors_cannot_be_treated_as_cells():
    rows = candidates()
    rows[0]['donor_id'] = 'unknown'
    with pytest.raises(ValueError, match='donor'):
        assign_donor_splits(rows)


def test_coordinate_selection_is_common_to_both_classes():
    rows = [{'chromosome': '1', 'start': i, 'end': i + 10, 'member': m}
            for i in (0, 5, 10, 15, 20) for m in (0, 1)]
    selected = nonoverlapping_windows(rows)
    assert {r['start'] for r in selected} == {0, 10, 20}
    assert len(selected) == 6


def scores(defense='none', shift=0):
    return [{'family': 'GSFM', 'backbone': 'fixture', 'defense': defense, 'experiment_id': defense,
             'seed': seed, 'site': 'a', 'round': 1, 'attack': 'RA', 'donor_id': f'd{i}',
             'candidate_id': f'd{i}:u0', 'cohort': 'target', 'member': i % 2,
             'score': (i % 2) * 0.2 + i / 20 + shift}
            for seed in (1, 2) for i in range(20)]


def test_bootstrap_keeps_correlated_windows_as_donor_clusters():
    rows = scores()
    result = bootstrap_summary(rows, repeats=30)
    assert result['min_member_donors'] == 10
    assert result['min_nonmember_donors'] == 10
    assert result['auroc_ci_low'] <= result['auroc_ci_high']
    duplicated = rows + [{**r, 'candidate_id': r['candidate_id'] + ':copy'} for r in rows]
    repeat = bootstrap_summary(duplicated, repeats=30)
    assert result['auroc_ci_low'] == repeat['auroc_ci_low']
    assert result['auroc_ci_high'] == repeat['auroc_ci_high']


def test_frontier_does_not_pool_different_dp_budgets():
    first = [{**r, 'defense': 'donor_cdp', 'experiment_id': 'eps1'} for r in scores()]
    second = [{**r, 'defense': 'donor_cdp', 'experiment_id': 'eps8'} for r in scores(shift=0.2)]
    assert len(frontier_bootstrap(first + second, repeats=20)) == 2


def test_adaptive_attacker_rejects_shared_target_donors():
    shadow = [{**r, 'cohort': 'shadow'} for r in scores()]
    with pytest.raises(ValueError, match='overlap'):
        shadow_attack(shadow, scores())


def test_tuning_ignores_attack_columns():
    from fedgfm_privacy.core.experiments import utility_matched
    common = {'family': 'GSFM', 'backbone': 'fixture', 'seed': 1,
              'utility_metric': 'accuracy', 'split': 'validation'}
    rows = [{**common, 'defense': 'advsmooth', 'utility': .8, 'config_id': 'target'},
            {**common, 'defense': 'donor_cdp', 'utility': .8, 'epsilon': 1, 'config_id': 'low_eps'},
            {**common, 'defense': 'donor_cdp', 'utility': .8, 'epsilon': 8, 'config_id': 'high_eps'}]
    assert utility_matched(rows)[0]['matched_config'] == 'low_eps'
    rows[0]['split'] = 'test'
    with pytest.raises(ValueError, match='validation'):
        utility_matched(rows)


def test_utility_command_uses_heldout_embeddings_and_preserves_units(tmp_path):
    from fedgfm_privacy.core.utility import evaluate_embeddings
    path = tmp_path / 'cells.npz'
    np.savez(path, embeddings=np.array([[0., 0.], [.1, 0.], [5., 5.], [5.1, 5.]]),
             labels=np.array([0, 0, 1, 1]), donors=np.array(['a', 'b', 'c', 'd']))
    result = evaluate_embeddings({'family': 'GEFM', 'backbone': 'fixture', 'defense': 'none',
             'seed': 1, 'split': 'validation', 'config_id': 'fixture',
             'embeddings': [str(path)], 'task_names': ['cell_type']})
    assert result['utility'] == 1.0
    assert result['utility_metric'] == 'cell_type_clustering_ari'
