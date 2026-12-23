import math

import pytest
import torch

from fedgfm_privacy.attacks import (
    global_model_difference_score,
    gradient_alignment_score,
    reconstruction_loss_score,
)
from fedgfm_privacy.defenses import AdvSmooth, LeakageFilter, build_defense
from fedgfm_privacy.metrics import evaluate_membership_scores
from fedgfm_privacy.downstream.gefm import cell_type_clustering_ari
from fedgfm_privacy.downstream.gsfm import evaluate_linear_probe


def test_attack_scores_and_metrics():
    gradient = {"w": torch.tensor([1.0, -1.0])}
    update = {"w": torch.tensor([-1.0, 1.0])}
    assert gradient_alignment_score(gradient, update) > 0.99
    assert global_model_difference_score(gradient, {"w": torch.zeros(2)}, update) > 0.99
    assert reconstruction_loss_score(0.25) == -0.25
    metrics = evaluate_membership_scores([0.9, 0.8], [0.2, 0.1])
    assert metrics.auroc == 1.0
    assert metrics.leak == 0.5


def test_public_names():
    assert isinstance(build_defense("advsmooth", kappa=0.01), AdvSmooth)
    assert isinstance(build_defense("leakage_filter"), LeakageFilter)


def test_advsmooth_and_downstream_protocols():
    update = {"w": torch.ones(200_000), "b": torch.zeros(10_000)}
    defense = AdvSmooth(kappa=0.01)
    defended = defense.apply(
        update,
        generator=torch.Generator().manual_seed(0),
    )
    assert defended["w"].shape == update["w"].shape
    assert not torch.equal(defended["w"], update["w"])
    assert torch.equal(update["w"], torch.ones_like(update["w"]))

    stats = defense.get_stats()
    assert stats["dimension"] == 210_000
    assert stats["relative_noise_norm"] == pytest.approx(0.01, abs=1e-4)
    assert stats["sigma"] == pytest.approx(
        0.01 * stats["update_norm"] / math.sqrt(stats["dimension"])
    )

    embeddings = torch.tensor([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]]).numpy()
    labels = torch.tensor([0, 0, 1, 1]).numpy()
    assert cell_type_clustering_ari(embeddings, labels) == 1.0
    scores = evaluate_linear_probe(embeddings, labels, embeddings, labels)
    assert scores["accuracy"] == 1.0


def test_advsmooth_runs_on_the_fedavg_update_not_full_parameters():
    previous = {
        "weight": torch.full((100_000,), 100.0),
        "step": torch.tensor(4, dtype=torch.int64),
    }
    fedavg = {
        "weight": previous["weight"] + 0.01,
        "step": torch.tensor(5, dtype=torch.int64),
    }
    defense = AdvSmooth(kappa=0.01)
    next_parameters = defense.apply_after_fedavg(
        previous,
        fedavg,
        generator=torch.Generator().manual_seed(7),
    )

    stats = defense.get_stats()
    assert stats["update_norm"] == pytest.approx(math.sqrt(100_000) * 0.01, rel=2e-3)
    assert stats["sigma"] == pytest.approx(0.0001, rel=2e-3)
    assert stats["relative_noise_norm"] == pytest.approx(0.01, abs=1e-4)
    assert next_parameters["step"].item() == 5
    assert torch.equal(previous["weight"], torch.full_like(previous["weight"], 100.0))


def test_advsmooth_zero_update_is_unchanged():
    defense = AdvSmooth(kappa=0.01)
    update = {"weight": torch.zeros(32)}
    defended = defense.apply(update)
    assert torch.equal(defended["weight"], update["weight"])
    assert defense.get_stats()["sigma"] == 0.0

