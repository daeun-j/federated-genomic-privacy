"""Model-agnostic score functions for the three reported attacks."""

from __future__ import annotations

from collections.abc import Mapping

import torch

TensorMap = Mapping[str, torch.Tensor]


def _common_flattened(a: TensorMap, b: TensorMap) -> tuple[torch.Tensor, torch.Tensor]:
    keys = sorted(set(a).intersection(b))
    if not keys:
        raise ValueError("The two tensor mappings have no common parameter names.")
    left = torch.cat([a[key].detach().reshape(-1).float().cpu() for key in keys])
    right = torch.cat([b[key].detach().reshape(-1).float().cpu() for key in keys])
    return left, right


def _cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    denominator = float(a.norm() * b.norm())
    if denominator <= eps:
        return 0.0
    return float(torch.dot(a, b) / denominator)


def gradient_alignment_score(
    candidate_gradient: TensorMap,
    transmitted_client_update: TensorMap,
) -> float:
    """GA score for an identified client.

    Client updates are defined as local-model minus global-model parameters.
    The candidate loss gradient is therefore negated to obtain its descent
    direction before cosine alignment is computed.
    """

    gradient, update = _common_flattened(candidate_gradient, transmitted_client_update)
    return _cosine(-gradient, update)


def global_model_difference_score(
    candidate_gradient: TensorMap,
    global_before: TensorMap,
    global_after: TensorMap,
) -> float:
    """GD score using the observable difference between global checkpoints."""

    common = sorted(set(global_before).intersection(global_after))
    if not common:
        raise ValueError("Global checkpoints have no common parameter names.")
    difference = {
        key: global_after[key].detach() - global_before[key].detach()
        for key in common
    }
    gradient, update = _common_flattened(candidate_gradient, difference)
    return _cosine(-gradient, update)


def reconstruction_loss_score(loss: float | torch.Tensor) -> float:
    """RA score: lower reconstruction/token-prediction loss gives a higher score."""

    value = float(loss.detach().item()) if isinstance(loss, torch.Tensor) else float(loss)
    return -value


