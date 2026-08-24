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
    torch.manual_seed(0)
    update = {"w": torch.ones(32)}
    defended = AdvSmooth(kappa=0.01).apply(update)
    assert defended["w"].shape == update["w"].shape
    assert not torch.equal(defended["w"], update["w"])

    embeddings = torch.tensor([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]]).numpy()
    labels = torch.tensor([0, 0, 1, 1]).numpy()
    assert cell_type_clustering_ari(embeddings, labels) == 1.0
    scores = evaluate_linear_probe(embeddings, labels, embeddings, labels)
    assert scores["accuracy"] == 1.0
