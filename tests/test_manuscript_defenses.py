from __future__ import annotations

import numpy as np
import pytest
import torch

from fedgfm_privacy.defenses import AdvSmooth, LeakageFilter


def test_spectral_attenuation_preserves_dc_and_damps_alternating_noise():
    defense = LeakageFilter(beta=.1, rho=0, alpha_parallel=1, alpha_perp=1)
    high = torch.tensor([1., -1.] * 32)
    source = torch.ones(64) * 2 + high
    result = defense.apply([{'w': source}])[0]['w']
    assert torch.allclose(result, torch.ones(64) * 2 + high * .1, atol=1e-5)
    assert torch.equal(source, torch.ones(64) * 2 + high)


def test_history_uses_only_previous_rounds_and_keeps_clients_separate():
    defense = LeakageFilter(rho=0)
    first = {'w': torch.arange(64, dtype=torch.float32)}
    defense.apply_to_client_update(first, client_id='a')
    assert defense.last_stats['history_rank'] == 0
    defense.apply_to_client_update({'w': torch.ones(64)}, client_id='b')
    assert defense.last_stats['history_rank'] == 0
    for _ in range(4):
        defense.apply_to_client_update(first, client_id='a')
        assert defense.last_stats['warmup'] is True
    defense.apply_to_client_update({'w': torch.ones(64)}, client_id='a')
    assert defense.last_stats['history_rank'] == 1
    assert defense.last_stats['basis_source_rounds'] == [1, 2, 3, 4, 5]


def test_flattening_does_not_depend_on_dictionary_insertion_order():
    a = {'b': torch.tensor([2., 3.]), 'a': torch.tensor([0., 1.])}
    b = {'a': a['a'], 'b': a['b']}
    left = LeakageFilter().apply([a])[0]
    right = LeakageFilter().apply([b])[0]
    assert all(torch.equal(left[k], right[k]) for k in left)


def test_full_leakagefilter_pipeline_matches_numpy_manuscript_equations():
    """Independent FFT/quantile/SVD reference for all three equations over time."""
    rng = np.random.default_rng(31)
    defense = LeakageFilter()
    sensitivity = np.zeros(24)
    history, basis = [], None
    refresh_rounds = []
    for round_num in range(1, 14):
        raw = rng.normal(size=24)
        response = np.where(np.abs(np.fft.fftfreq(24)) <= .2, 1., .1)
        filtered = np.fft.ifft(np.fft.fft(raw) * response).real
        sensitivity = .95 * sensitivity + .05 * filtered ** 2 / (np.sum(filtered ** 2) + 1e-12)
        expected = filtered * (sensitivity <= np.quantile(sensitivity, .7))
        if round_num >= 6 and (round_num - 6) % 5 == 0:
            h = np.stack(history[-5:], axis=1)
            u, singular, _ = np.linalg.svd(h, full_matrices=False)
            basis = u[:, singular > np.finfo(float).eps * min(h.shape) * singular.max()]
        if basis is not None:
            parallel = basis @ (basis.T @ expected)
            residual = expected - parallel
            if np.linalg.norm(residual) / (np.linalg.norm(expected) + 1e-12) > .1:
                expected = .9 * parallel + .2 * residual
        # Split across tensors to catch unintended per-layer transforms/norms.
        result = defense.apply_to_client_update({'b': torch.tensor(raw[9:]),
                                                'a': torch.tensor(raw[:9])}, client_id='site_a')
        actual = np.concatenate([result['a'].numpy(), result['b'].numpy()])
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
        if defense.last_stats['basis_refreshed']:
            refresh_rounds.append(round_num)
        history.append(raw.copy())
    assert refresh_rounds == [6, 11]


def test_projection_is_conditional_and_retains_weak_nonzero_history_direction():
    defense = LeakageFilter(low_frequency_fraction=1., rho=0.)
    history = torch.eye(12, dtype=torch.float64)[:5].clone()
    history[1] *= 1e-4
    for vector in history:
        defense.apply_to_client_update({'w': vector})
    almost_parallel = torch.zeros(12, dtype=torch.float64)
    almost_parallel[1], almost_parallel[6] = 1., .01
    result = defense.apply_to_client_update({'w': almost_parallel})['w']
    assert defense.last_stats['history_rank'] == 5
    assert defense.last_stats['projection_applied'] is False
    torch.testing.assert_close(result, almost_parallel, atol=1e-12, rtol=1e-12)
    transverse = torch.zeros(12, dtype=torch.float64)
    transverse[1], transverse[6] = 1., 1.
    result = defense.apply_to_client_update({'w': transverse})['w']
    expected = torch.zeros_like(transverse)
    expected[1], expected[6] = .9, .2
    torch.testing.assert_close(result, expected, atol=1e-12, rtol=1e-12)
    assert defense.last_stats['basis_source_rounds'] == [1, 2, 3, 4, 5]


def test_rank_zero_history_uses_the_zero_projector():
    defense = LeakageFilter(low_frequency_fraction=1., rho=0.)
    for _ in range(5):
        defense.apply([{'w': torch.zeros(12)}])
    result = defense.apply([{'w': torch.ones(12)}])[0]['w']
    assert defense.last_stats['history_rank'] == 0
    assert defense.last_stats['projection_applied'] is True
    torch.testing.assert_close(result, torch.full_like(result, .2))


def test_quantile_ties_follow_the_manuscript_less_than_or_equal_rule():
    defense = LeakageFilter(low_frequency_fraction=1.)
    result = defense.apply([{'w': torch.ones(20, dtype=torch.float64)}])[0]['w']
    torch.testing.assert_close(result, torch.ones_like(result))
    assert defense.last_stats['retained_fraction'] == 1.


def test_advsmooth_uses_one_global_scale_for_all_tensors():
    source = {'a': torch.tensor([3., 0.], dtype=torch.float64),
              'b': torch.tensor([0., 4.], dtype=torch.float64)}
    sigma = .01 * 5. / np.sqrt(4)
    generator = torch.Generator().manual_seed(17)
    expected = {name: value + torch.randn(value.shape, dtype=value.dtype, generator=generator) * sigma
                for name, value in source.items()}
    defense = AdvSmooth()
    actual = defense.apply(source, generator=torch.Generator().manual_seed(17))
    assert defense.get_stats()['sigma'] == pytest.approx(sigma)
    for name in source:
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)


def test_advsmooth_preserves_float64_update_norm_scale():
    defense = AdvSmooth()
    defense.apply({'w': torch.tensor([3e-100, 4e-100], dtype=torch.float64)})
    assert defense.get_stats()['update_norm'] == pytest.approx(5e-100, rel=1e-12, abs=0)
    assert defense.get_stats()['sigma'] == pytest.approx(.01 * 5e-100 / np.sqrt(2), rel=1e-12, abs=0)


def test_nonfinite_update_is_rejected_before_noise_sampling():
    generator = torch.Generator().manual_seed(5)
    previous_state = generator.get_state().clone()
    with pytest.raises(ValueError, match='finite'):
        AdvSmooth().apply({'w': torch.tensor([float('nan')])}, generator=generator)
    assert torch.equal(previous_state, generator.get_state())
