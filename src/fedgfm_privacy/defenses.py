"""Defense implementations exposed in the reported experiment matrix."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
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


@dataclass(frozen=True)
class AdvSmoothStats:
    """Diagnostics from one server-side AdvSmooth application."""

    kappa: float
    dimension: int
    update_norm: float
    sigma: float
    noise_norm: float
    relative_noise_norm: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


class AdvSmooth:
    """Adaptive Gaussian smoothing of the aggregated FedAvg update.

    For the aggregated update ``delta_bar`` with total floating-point dimension
    ``d``, the manuscript rule is

    ``sigma = kappa * ||delta_bar||_2 / sqrt(d)`` and
    ``delta_tilde = delta_bar + Normal(0, sigma^2 I_d)``.

    The defense must run once after FedAvg and before updating the global model.
    The manuscript configuration is ``kappa=0.01``.
    """

    name = "advsmooth"

    def __init__(self, kappa: float = 0.01):
        if not math.isfinite(kappa) or kappa < 0:
            raise ValueError("kappa must be finite and non-negative")
        self.kappa = float(kappa)
        self.last_stats: AdvSmoothStats | None = None

    @staticmethod
    def _validate(update: Mapping[str, torch.Tensor], *, label: str) -> None:
        if not update:
            raise ValueError(f"{label} must contain at least one tensor")
        for name, value in update.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{label}[{name!r}] is not a torch.Tensor")

    @staticmethod
    def _floating_dimension(update: Mapping[str, torch.Tensor]) -> int:
        return sum(value.numel() for value in update.values() if value.is_floating_point())

    @staticmethod
    def _floating_norm(update: Mapping[str, torch.Tensor]) -> float:
        # Keep full tensors on their current devices and transfer one scalar per
        # tensor, which avoids a large CPU float64 copy for 100M+ parameter models.
        total = 0.0
        for value in update.values():
            if value.is_floating_point():
                total = math.hypot(total, float(value.detach().float().norm().item()))
        return total

    @staticmethod
    def _noise_like(
        value: torch.Tensor,
        sigma: float,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        sample_dtype = (
            torch.float32
            if value.dtype in (torch.float16, torch.bfloat16)
            else value.dtype
        )
        return (
            torch.randn(
                value.shape,
                dtype=sample_dtype,
                device=value.device,
                generator=generator,
            )
            .mul_(sigma)
            .to(dtype=value.dtype)
        )

    @torch.no_grad()
    def apply_to_update(
        self,
        aggregated_update: Mapping[str, torch.Tensor],
        *,
        generator: torch.Generator | None = None,
    ) -> Update:
        """Return a smoothed aggregated update without mutating the input."""

        self._validate(aggregated_update, label="aggregated_update")
        dimension = self._floating_dimension(aggregated_update)
        if dimension == 0:
            raise ValueError("aggregated_update contains no floating-point tensors")

        update_norm = self._floating_norm(aggregated_update)
        sigma = self.kappa * update_norm / math.sqrt(dimension)
        output: Update = {}
        noises: Update = {}
        for name, value in aggregated_update.items():
            if not value.is_floating_point() or sigma == 0.0:
                output[name] = value.detach().clone()
                if value.is_floating_point():
                    noises[name] = torch.zeros_like(value)
                continue
            noise = self._noise_like(value, sigma, generator)
            noises[name] = noise
            output[name] = value.detach().clone().add_(noise)

        noise_norm = self._floating_norm(noises)
        self.last_stats = AdvSmoothStats(
            kappa=self.kappa,
            dimension=dimension,
            update_norm=update_norm,
            sigma=sigma,
            noise_norm=noise_norm,
            relative_noise_norm=noise_norm / update_norm if update_norm > 0 else 0.0,
        )
        return output

    def apply(
        self,
        aggregated_update: Mapping[str, torch.Tensor],
        *,
        generator: torch.Generator | None = None,
    ) -> Update:
        """Backward-compatible alias for :meth:`apply_to_update`."""

        return self.apply_to_update(aggregated_update, generator=generator)

    @torch.no_grad()
    def apply_after_fedavg(
        self,
        previous_global: Mapping[str, torch.Tensor],
        fedavg_parameters: Mapping[str, torch.Tensor],
        *,
        generator: torch.Generator | None = None,
    ) -> Update:
        """Smooth ``FedAvg(W_i) - W_t`` and return ``W_(t+1)``.

        This method prevents scaling noise by the norm of the full model rather
        than by the norm of the aggregated update.
        """

        self._validate(previous_global, label="previous_global")
        self._validate(fedavg_parameters, label="fedavg_parameters")
        if set(previous_global) != set(fedavg_parameters):
            missing = sorted(set(previous_global) - set(fedavg_parameters))
            unexpected = sorted(set(fedavg_parameters) - set(previous_global))
            raise KeyError(
                "parameter keys differ between previous_global and fedavg_parameters; "
                f"missing={missing}, unexpected={unexpected}"
            )

        aggregated_update: Update = {}
        for name, previous in previous_global.items():
            averaged = fedavg_parameters[name]
            if previous.shape != averaged.shape:
                raise ValueError(
                    f"shape mismatch for {name!r}: previous={tuple(previous.shape)}, "
                    f"fedavg={tuple(averaged.shape)}"
                )
            if previous.dtype != averaged.dtype:
                raise ValueError(
                    f"dtype mismatch for {name!r}: previous={previous.dtype}, "
                    f"fedavg={averaged.dtype}"
                )
            if previous.device != averaged.device:
                raise ValueError(
                    f"device mismatch for {name!r}: previous={previous.device}, "
                    f"fedavg={averaged.device}"
                )
            aggregated_update[name] = (
                averaged.detach() - previous.detach()
                if previous.is_floating_point()
                else torch.zeros_like(previous)
            )

        smoothed_update = self.apply_to_update(
            aggregated_update,
            generator=generator,
        )
        return {
            name: (
                previous.detach().clone().add_(smoothed_update[name])
                if previous.is_floating_point()
                else fedavg_parameters[name].detach().clone()
            )
            for name, previous in previous_global.items()
        }

    def get_stats(self) -> dict[str, float | int]:
        """Return diagnostics from the latest application."""

        return self.last_stats.to_dict() if self.last_stats is not None else {}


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
