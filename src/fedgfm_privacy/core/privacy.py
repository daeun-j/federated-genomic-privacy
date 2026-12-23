"""Full-participation Gaussian accounting for explicitly clipped donor contributions.

Gaussian zCDP: rho = sensitivity^2/(2*noise_std^2) per release; composition
adds rho; epsilon = rho + 2*sqrt(rho*log(1/delta)). No subsampling
amplification is assumed. See https://arxiv.org/abs/1605.02065.
"""
from __future__ import annotations

import math
import secrets


def gaussian_noise_multiplier(epsilon, delta, releases):
    if not math.isfinite(epsilon) or epsilon <= 0 or not 0 < delta < 1 or releases < 1:
        raise ValueError('epsilon > 0, 0 < delta < 1 and releases >= 1 are required')
    log_delta = math.log(1 / delta)
    # Stable inverse of epsilon = rho + 2 sqrt(rho log(1/delta)).
    rho = (epsilon / (math.sqrt(log_delta + epsilon) + math.sqrt(log_delta))) ** 2
    return math.sqrt(releases / (2 * rho))


def composed_epsilon(noise_multiplier, delta, releases):
    rho = releases / (2 * noise_multiplier ** 2)
    return rho + 2 * math.sqrt(rho * math.log(1 / delta))


class DonorGaussian:
    """Noise for one clipped-donor sum with a fixed public normalizer.

    Add/remove adjacency treats absent donors as zero contributions. Replace-one
    adjacency uses twice the clipping bound. All observed donors participate.
    Global checkpoints are protected against an outside observer under central
    DP; unnoised per-donor/client uploads are not protected from the aggregator.
    Diagnostic metrics and attack-score exports require separate access controls.
    """

    def __init__(self, *, epsilon, delta, rounds, clip_norm, normalizer, adjacency='add_remove'):
        if clip_norm <= 0 or normalizer < 1 or adjacency not in {'add_remove', 'replace_one'}:
            raise ValueError('Invalid clipping, public normalizer or adjacency')
        self.epsilon, self.delta, self.rounds = epsilon, delta, rounds
        self.clip_norm, self.normalizer, self.adjacency = clip_norm, normalizer, adjacency
        self.multiplier = gaussian_noise_multiplier(epsilon, delta, rounds)
        self.sensitivity = clip_norm * (2 if adjacency == 'replace_one' else 1) / normalizer
        self.noise_std = self.multiplier * self.sensitivity
        self.releases = 0
        import torch
        # Training seeds are published for reproducibility. DP noise must use an
        # independent seed that is neither exported nor reset by evaluation RNG.
        self._noise_generator = torch.Generator(device='cpu').manual_seed(secrets.randbits(63))
        self._testing_generator_used = False

    def release(self, clipped_sum, *, generator=None):
        import torch
        if self.releases >= self.rounds:
            raise ValueError('Privacy budget exhausted: more releases than calibrated rounds')
        self.releases += 1
        self._testing_generator_used |= generator is not None
        generator = generator if generator is not None else self._noise_generator
        return {name: (value.float() / self.normalizer + torch.randn(value.shape, dtype=torch.float32,
                device='cpu', generator=generator).to(value.device) * self.noise_std).to(value.dtype)
                for name, value in clipped_sum.items()}

    def report(self):
        return {'accountant': 'full_participation_gaussian_zcdp', 'privacy_unit': 'donor',
                'adjacency': self.adjacency, 'target_epsilon': self.epsilon, 'delta': self.delta,
                'composed_epsilon': composed_epsilon(self.multiplier, self.delta, self.releases),
                'noise_multiplier': self.multiplier, 'noise_std': self.noise_std,
                'l2_clip_norm': self.clip_norm, 'public_normalizer': self.normalizer,
                'releases': self.releases, 'subsampling_amplification': False,
                'noise_rng': 'explicit_test_generator' if self._testing_generator_used else 'independent_private_seed_not_exported',
                'protected_release': 'global_model_trajectory_only',
                'unprotected_internal_outputs': ['raw_client_updates', 'attack_scores', 'private_validation_metrics']}
