"""Defense implementations exposed in the reported experiment matrix."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

Update = dict[str, torch.Tensor]


def _clone_update(update: Mapping[str, torch.Tensor]) -> Update:
    return {name: value.clone() for name, value in update.items()}


def _update_norm(update: Mapping[str, torch.Tensor]) -> float:
    return math.sqrt(sum(float(value.norm(2)) ** 2 for value in update.values()))


class NoDefense:
    name = "none"

    def apply(self, client_updates: Sequence[Mapping[str, torch.Tensor]]) -> list[Update]:
        return [_clone_update(update) for update in client_updates]


class LocalDP:
    """Client-side Gaussian perturbation used for the LDP comparison."""

    name = "ldp"

    def __init__(self, noise_multiplier: float = 0.5, max_grad_norm: float = 1.0):
        self.noise_multiplier = float(noise_multiplier)
        self.max_grad_norm = float(max_grad_norm)

    def apply(self, client_updates: Sequence[Mapping[str, torch.Tensor]]) -> list[Update]:
        scale = self.noise_multiplier * self.max_grad_norm
        return [
            {name: value + torch.randn_like(value) * scale for name, value in update.items()}
            for update in client_updates
        ]


class CentralDP:
    """Server-side Gaussian perturbation used for the CDP comparison."""

    name = "cdp"

    def __init__(self, noise_multiplier: float = 0.5, max_grad_norm: float = 1.0):
        self.noise_multiplier = float(noise_multiplier)
        self.max_grad_norm = float(max_grad_norm)

    def apply_to_aggregate(self, aggregate: Mapping[str, torch.Tensor]) -> Update:
        scale = self.noise_multiplier * self.max_grad_norm
        return {
            name: value + torch.randn_like(value) * scale
            for name, value in aggregate.items()
        }


class LDPFed:
    """Clip, perturb, and optionally sparsify each client update."""

    name = "ldp_fed"

    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        clip_norm: float = 1.0,
        mechanism: str = "gaussian",
        sparsify_ratio: float = 0.0,
    ):
        if mechanism not in {"gaussian", "laplace"}:
            raise ValueError("mechanism must be 'gaussian' or 'laplace'")
        if not 0.0 <= sparsify_ratio < 1.0:
            raise ValueError("sparsify_ratio must be in [0, 1)")
        self.epsilon = float(epsilon)
        self.delta = float(delta)
        self.clip_norm = float(clip_norm)
        self.mechanism = mechanism
        self.sparsify_ratio = float(sparsify_ratio)
        if mechanism == "gaussian":
            self.noise_scale = clip_norm * math.sqrt(2 * math.log(1.25 / delta)) / epsilon
        else:
            self.noise_scale = clip_norm / epsilon

    def _one(self, update: Mapping[str, torch.Tensor]) -> Update:
        factor = min(1.0, self.clip_norm / (_update_norm(update) + 1e-8))
        output: Update = {}
        for name, value in update.items():
            clipped = value * factor
            if self.mechanism == "gaussian":
                defended = clipped + torch.randn_like(clipped) * self.noise_scale
            else:
                distribution = torch.distributions.Laplace(
                    torch.zeros_like(clipped), torch.full_like(clipped, self.noise_scale)
                )
                defended = clipped + distribution.sample()
            if self.sparsify_ratio:
                flat = defended.flatten()
                keep = max(1, int(flat.numel() * (1.0 - self.sparsify_ratio)))
                threshold = torch.topk(flat.abs(), keep).values.min()
                defended = defended * (defended.abs() >= threshold)
            output[name] = defended
        return output

    def apply(self, client_updates: Sequence[Mapping[str, torch.Tensor]]) -> list[Update]:
        return [self._one(update) for update in client_updates]


class NbAFL:
    """Clip and perturb client updates before aggregation."""

    name = "nbafl"

    def __init__(self, noise_scale: float = 0.01, clip_norm: float = 1.0):
        self.noise_scale = float(noise_scale)
        self.clip_norm = float(clip_norm)

    def apply(self, client_updates: Sequence[Mapping[str, torch.Tensor]]) -> list[Update]:
        output = []
        for update in client_updates:
            factor = min(1.0, self.clip_norm / (_update_norm(update) + 1e-8))
            output.append({
                name: value * factor + torch.randn_like(value) * self.noise_scale
                for name, value in update.items()
            })
        return output


class FedSEL:
    """Cosine-similarity-based selective aggregation."""

    name = "fedsel"

    def __init__(
        self,
        selection_ratio: float = 0.8,
        similarity_threshold: float = 0.0,
        clip_norm: float = 1.0,
        warmup_rounds: int = 3,
    ):
        self.selection_ratio = float(selection_ratio)
        self.similarity_threshold = float(similarity_threshold)
        self.clip_norm = float(clip_norm)
        self.warmup_rounds = int(warmup_rounds)
        self.round = 0
        self.reference: torch.Tensor | None = None

    @staticmethod
    def _flatten(update: Mapping[str, torch.Tensor], keys: list[str]) -> torch.Tensor:
        return torch.cat([update[key].flatten() for key in keys])

    def aggregate(self, client_updates: Sequence[Mapping[str, torch.Tensor]]) -> Update:
        if not client_updates:
            raise ValueError("FedSEL requires at least one client update.")
        keys = sorted(set.intersection(*(set(update) for update in client_updates)))
        clipped = []
        for update in client_updates:
            factor = min(1.0, self.clip_norm / (_update_norm(update) + 1e-8))
            clipped.append({key: update[key] * factor for key in keys})
        vectors = [self._flatten(update, keys) for update in clipped]

        if self.round < self.warmup_rounds or self.reference is None:
            selected = list(range(len(clipped)))
            weights = torch.full((len(selected),), 1.0 / len(selected))
        else:
            similarities = torch.tensor([
                F.cosine_similarity(vector, self.reference, dim=0).item()
                for vector in vectors
            ])
            keep = max(1, int(len(vectors) * self.selection_ratio))
            order = torch.argsort(similarities, descending=True).tolist()
            selected = [idx for idx in order[:keep] if similarities[idx] >= self.similarity_threshold]
            if not selected:
                selected = [order[0]]
            weights = torch.softmax(similarities[selected], dim=0)

        aggregate = {
            key: sum(clipped[idx][key] * weights[pos] for pos, idx in enumerate(selected))
            for key in keys
        }
        self.reference = self._flatten(aggregate, keys).detach()
        self.round += 1
        return aggregate


class RelaxLoss:
    """Loss relaxation used during local optimization."""

    name = "relax_loss"

    def __init__(self, alpha: float = 0.5, num_classes: int = 10):
        self.alpha = float(alpha)
        self.num_classes = int(num_classes)

    def compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cross_entropy = F.cross_entropy(logits, labels, reduction="none")
        log_probabilities = F.log_softmax(logits, dim=-1)
        uniform = torch.full_like(log_probabilities, 1.0 / self.num_classes)
        uniform_cross_entropy = -(uniform * log_probabilities).sum(dim=-1)
        return torch.where(
            cross_entropy < self.alpha, uniform_cross_entropy, cross_entropy
        ).mean()


class Soteria:
    """Prune the largest-magnitude coordinates in selected update tensors."""

    name = "soteria"

    def __init__(self, prune_ratio: float = 0.8, target_layers: Sequence[str] | None = None):
        if not 0.0 <= prune_ratio < 1.0:
            raise ValueError("prune_ratio must be in [0, 1)")
        self.prune_ratio = float(prune_ratio)
        self.target_layers = tuple(target_layers) if target_layers else None

    def _one(self, update: Mapping[str, torch.Tensor]) -> Update:
        output = {}
        for name, value in update.items():
            targeted = self.target_layers is None or any(name.startswith(x) for x in self.target_layers)
            if not targeted:
                output[name] = value.clone()
                continue
            flat = value.flatten()
            count = max(1, int(flat.numel() * self.prune_ratio))
            indices = torch.topk(flat.abs(), count).indices
            mask = torch.ones_like(flat)
            mask[indices] = 0.0
            output[name] = (flat * mask).reshape_as(value)
        return output

    def apply(self, client_updates: Sequence[Mapping[str, torch.Tensor]]) -> list[Update]:
        return [self._one(update) for update in client_updates]


class LeakageFilter:
    """Targeted adaptive update filter exposed as a single defense.

    The implementation preserves the three-stage execution used by the
    experiment code while keeping the internal stages private to this class.
    """

    name = "leakage_filter"

    def __init__(
        self,
        mask_sparsity: float = 0.3,
        sensitivity_threshold: float = 0.1,
        adaptation_window: int = 10,
        orthogonal_strength: float = 0.8,
        redirect_threshold: float = 0.1,
        spectral_threshold: float = 0.1,
        filter_strength: float = 0.7,
    ):
        self.mask_sparsity = float(mask_sparsity)
        self.sensitivity_threshold = float(sensitivity_threshold)
        self.adaptation_window = int(adaptation_window)
        self.orthogonal_strength = float(orthogonal_strength)
        self.redirect_threshold = float(redirect_threshold)
        self.spectral_threshold = float(spectral_threshold)
        self.filter_strength = float(filter_strength)
        self.sensitivity_history: dict[str, list[float]] = defaultdict(list)
        self.thresholds = defaultdict(lambda: self.sensitivity_threshold)
        self.spectral_history: dict[str, list[float]] = defaultdict(list)

    @staticmethod
    def _layer(name: str) -> str:
        return ".".join(name.split(".")[:2])

    def _sensitivity_filter(self, value: torch.Tensor, layer: str) -> torch.Tensor:
        norm = float(value.norm())
        score = float(value.var()) * norm / (1.0 + norm) if value.numel() > 1 else 0.0
        history = self.sensitivity_history[layer]
        history.append(score)
        if len(history) > self.adaptation_window:
            del history[:-self.adaptation_window]
            self.thresholds[layer] = float(torch.quantile(torch.tensor(history), 0.8))
        threshold = self.thresholds[layer]
        if score > threshold:
            protection = min(0.8, score - threshold)
            return value * (1.0 - protection * self.mask_sparsity)
        return value * 0.98

    def _redirect(self, value: torch.Tensor) -> torch.Tensor:
        risk = float(value.norm()) / (1.0 + float(value.norm()))
        if risk > self.redirect_threshold:
            damping = 1.0 - self.orthogonal_strength * min(
                1.0, (risk - self.redirect_threshold) * 2.0
            )
            return value * damping
        return value * 0.99

    def _spectral_filter(self, value: torch.Tensor, layer: str) -> torch.Tensor:
        variance = float(value.var()) if value.numel() > 1 else 0.0
        signature = variance / (1.0 + abs(float(value.mean())))
        history = self.spectral_history[layer]
        history.append(signature)
        if len(history) > 15:
            del history[:-15]
        if signature <= self.spectral_threshold:
            return value
        ratio = self.filter_strength * min(1.0, signature / self.spectral_threshold)
        return (value + torch.randn_like(value) * 0.01 * ratio) * (1.0 - 0.1 * ratio)

    def _one(self, update: Mapping[str, torch.Tensor]) -> Update:
        output = {}
        for name, value in update.items():
            layer = self._layer(name)
            defended = self._sensitivity_filter(value, layer)
            defended = self._redirect(defended)
            output[name] = self._spectral_filter(defended, layer)
        return output

    def apply(self, client_updates: Sequence[Mapping[str, torch.Tensor]]) -> list[Update]:
        return [self._one(update) for update in client_updates]


class AdvSmooth:
    """Server-side adaptive Gaussian smoothing used in the experiments.

    Noise is added after FedAvg with
    ``sigma = kappa * ||aggregated_update||_2 / sqrt(d)``.
    """

    name = "advsmooth"

    def __init__(
        self,
        kappa: float = 0.01,
    ):
        if kappa < 0:
            raise ValueError("kappa must be non-negative")
        self.kappa = float(kappa)

    def apply(self, aggregated_update: Mapping[str, torch.Tensor]) -> Update:
        tensors = [value for value in aggregated_update.values() if value.is_floating_point()]
        if not tensors:
            return _clone_update(aggregated_update)
        squared_norm = sum(torch.sum(value.float() ** 2) for value in tensors)
        dimension = sum(value.numel() for value in tensors)
        sigma = self.kappa * torch.sqrt(squared_norm) / math.sqrt(dimension)
        output = {}
        for name, value in aggregated_update.items():
            if value.is_floating_point():
                output[name] = value + torch.randn_like(value) * sigma.to(value.device, value.dtype)
            else:
                output[name] = value.clone()
        return output


AVAILABLE_DEFENSES = (
    "none",
    "cdp",
    "ldp",
    "ldp_fed",
    "nbafl",
    "fedsel",
    "relax_loss",
    "soteria",
    "leakage_filter",
    "advsmooth",
)

_ALIASES = {"ldpfed": "ldp_fed"}


def build_defense(name: str, *, model: nn.Module | None = None, **kwargs: Any):
    """Construct one of the defenses included in the reported experiments."""

    key = str(name).strip().lower().replace("-", "_")
    key = _ALIASES.get(key, key)
    constructors = {
        "none": NoDefense,
        "cdp": CentralDP,
        "ldp": LocalDP,
        "ldp_fed": LDPFed,
        "nbafl": NbAFL,
        "fedsel": FedSEL,
        "relax_loss": RelaxLoss,
        "soteria": Soteria,
        "leakage_filter": LeakageFilter,
    }
    if key == "advsmooth":
        return AdvSmooth(**kwargs)
    if key not in constructors:
        raise ValueError(f"Unknown defense {name!r}. Available: {AVAILABLE_DEFENSES}")
    return constructors[key](**kwargs)
