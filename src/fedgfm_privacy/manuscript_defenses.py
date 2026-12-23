"""Client-side LeakageFilter as specified in submit/v3/main.tex."""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence

import torch


MANUSCRIPT_SOURCE = {
    'file': 'submit/v3/main.tex',
    'sha256': '2fe8c9a8c1effa8498287e3ad91cfed67fedbb75f4f84b25625915ef31693c1c',
}


LEAKAGE_FILTER_DEFAULTS = {
    'low_frequency_fraction': 0.40,
    'beta': 0.10,
    'rho': 0.30,
    'eta': 0.05,
    'history_window': 5,
    'alpha_parallel': 0.90,
    'alpha_perp': 0.20,
    'residual_threshold': 0.10,
    'recompute_every': 5,
    'eps': 1e-12,
    'svd_rtol': None,
}


class LeakageFilter:
    """FFT -> coordinate sensitivity mask -> conditional history projection.

    The vector concatenates floating-point tensors in sorted parameter-name
    order. History contains previous raw client updates and excludes the current
    update. All numerically nonzero thin-SVD directions are retained.

    The manuscript does not specify eta, eps, numerical rank tolerance, or
    startup behavior. Explicit choices are eta=0.05, eps=1e-12, projection after
    five complete past updates, and a relative SVD tolerance of
    machine_epsilon * min(d, history_window) unless svd_rtol is supplied.
    """

    name = 'leakage_filter'

    def __init__(self, low_frequency_fraction=0.40, beta=0.10, rho=0.30, eta=0.05,
                 history_window=5, alpha_parallel=0.90, alpha_perp=0.20,
                 residual_threshold=0.10, recompute_every=5, eps=1e-12,
                 svd_rtol=None):
        for name, value in {'low_frequency_fraction': low_frequency_fraction,
                            'beta': beta, 'rho': rho, 'eta': eta,
                            'alpha_parallel': alpha_parallel, 'alpha_perp': alpha_perp,
                            'residual_threshold': residual_threshold}.items():
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{name} must be finite and in [0, 1]')
        for name, value in {'history_window': history_window,
                            'recompute_every': recompute_every}.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError('eps must be finite and positive')
        if svd_rtol is not None and (not math.isfinite(svd_rtol) or not 0 <= svd_rtol < 1):
            raise ValueError('svd_rtol must be None or finite and in [0, 1)')
        self.low_frequency_fraction, self.beta = low_frequency_fraction, beta
        self.rho, self.eta = rho, eta
        self.history_window, self.recompute_every = history_window, recompute_every
        self.alpha_parallel, self.alpha_perp = alpha_parallel, alpha_perp
        self.residual_threshold, self.eps, self.svd_rtol = residual_threshold, eps, svd_rtol
        self.states = {}
        self.last_stats = {}

    def get_settings(self):
        return {name: getattr(self, name) for name in LEAKAGE_FILTER_DEFAULTS}

    @torch.no_grad()
    def apply_to_client_update(self, update, *, client_id='default'):
        for name, value in update.items():
            if not isinstance(value, torch.Tensor) or value.is_complex():
                raise TypeError(f'{name!r} must be a real tensor')
        names = sorted(name for name, value in update.items() if value.is_floating_point())
        if not names:
            raise ValueError('LeakageFilter requires a nonempty floating-point update')
        dtype = torch.float64 if any(update[n].dtype == torch.float64 for n in names) else torch.float32
        flat = torch.cat([update[n].detach().to(device='cpu', dtype=dtype).reshape(-1) for n in names])
        if flat.numel() == 0 or not torch.isfinite(flat).all():
            raise ValueError('Update must be nonempty and finite')
        signature = tuple((name, tuple(update[name].shape), update[name].dtype) for name in names)
        state = self.states.get(str(client_id))
        if state is None:
            state = {'sensitivity': torch.zeros_like(flat),
                     'history': deque(maxlen=self.history_window), 'basis': None,
                     'round': 0, 'basis_round': None, 'basis_source_rounds': [],
                     'rank_tolerance': None, 'signature': signature}
            self.states[str(client_id)] = state
        if state['signature'] != signature:
            raise ValueError('Parameter ordering/shape/dtype changed within a client history')
        state['round'] += 1
        round_num = state['round']

        # Low-frequency filtering and sensitivity scaling.
        if self.low_frequency_fraction == 1.0 or self.beta == 1.0:
            filtered = flat.clone()
        else:
            spectrum = torch.fft.rfft(flat)
            frequencies = torch.fft.rfftfreq(flat.numel(), dtype=dtype)
            response = torch.where(frequencies <= 0.5 * self.low_frequency_fraction,
                                   torch.ones_like(frequencies), torch.full_like(frequencies, self.beta))
            filtered = torch.fft.irfft(spectrum * response, n=flat.numel())
        energy = filtered.square()
        if not torch.isfinite(energy.sum()):
            raise ValueError('Update energy exceeds the working floating-point range')
        state['sensitivity'].mul_(1 - self.eta).add_(energy / (energy.sum() + self.eps),
                                                   alpha=self.eta)
        threshold = torch.quantile(state['sensitivity'], 1 - self.rho)
        mask = state['sensitivity'] <= threshold
        masked = filtered * mask

        # History subspace via truncated SVD: at most W directions are kept and
        # no d-by-d projector is materialized.
        history = state['history']
        history_ready = len(history) == self.history_window
        refresh = history_ready and (state['basis_round'] is None
                                     or round_num - state['basis_round'] >= self.recompute_every)
        if refresh:
            matrix = torch.stack(list(history), dim=1)
            left, singular_values, _ = torch.linalg.svd(matrix, full_matrices=False)
            relative_tolerance = (self.svd_rtol if self.svd_rtol is not None
                                  else torch.finfo(dtype).eps * min(matrix.shape))
            tolerance = float(singular_values.max()) * relative_tolerance
            state['basis'] = left[:, singular_values > tolerance]
            state['rank_tolerance'] = tolerance
            state['basis_round'] = round_num
            state['basis_source_rounds'] = list(range(round_num - self.history_window, round_num))

        basis = state['basis']
        residual_ratio, projected = 0.0, False
        defended = masked
        if basis is not None:
            parallel = basis @ (basis.T @ masked)
            residual = masked - parallel
            residual_ratio = float(residual.norm() / (masked.norm() + self.eps))
            if residual_ratio > self.residual_threshold:
                defended = self.alpha_parallel * parallel + self.alpha_perp * residual
                projected = True
        # Append only after the complete transformation: no current-update leakage
        # into its own subspace, and no defended updates substituted for raw history.
        history.append(flat.clone())

        result, offset = {}, 0
        for name in sorted(update):
            value = update[name]
            if value.is_floating_point():
                count = value.numel()
                result[name] = defended[offset:offset + count].reshape(value.shape).to(value.device, value.dtype)
                offset += count
            else:
                result[name] = value.detach().clone()
        self.last_stats = {
            'client_id': str(client_id), 'round': round_num,
            'retained_fraction': float(mask.to(dtype).mean()),
            'mask_threshold': float(threshold), 'history_size': len(history),
            'history_rank': basis.shape[1] if basis is not None else 0,
            'basis_round': state['basis_round'],
            'basis_source_rounds': list(state['basis_source_rounds']),
            'basis_refreshed': refresh, 'svd_rank_tolerance': state['rank_tolerance'],
            'warmup': not history_ready, 'residual_ratio': residual_ratio,
            'projection_applied': projected, 'update_norm': float(flat.norm()),
            'defended_norm': float(defended.norm()),
        }
        return result

    def apply(self, client_updates: Sequence[Mapping[str, torch.Tensor]], *,
              client_ids: Sequence[str] | None = None):
        if client_ids is not None and len(client_ids) != len(client_updates):
            raise ValueError('client_ids and client_updates must have the same length')
        ids = client_ids if client_ids is not None else [str(i) for i in range(len(client_updates))]
        return [self.apply_to_client_update(update, client_id=client_id)
                for client_id, update in zip(ids, client_updates)]
