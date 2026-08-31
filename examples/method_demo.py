"""Small CPU smoke example for the public method API."""

import torch

from fedgfm_privacy.attacks import (
    global_model_difference_score,
    gradient_alignment_score,
    reconstruction_loss_score,
)
from fedgfm_privacy.defenses import AdvSmooth
from fedgfm_privacy.metrics import evaluate_membership_scores


def main() -> None:
    gradient = {"weight": torch.tensor([1.0, -1.0])}
    client_update = {"weight": torch.tensor([-0.8, 0.9])}
    before = {"weight": torch.zeros(2)}
    after = {"weight": client_update["weight"]}

    defense = AdvSmooth(kappa=0.01)
    defended_after = defense.apply_after_fedavg(
        before,
        after,
        generator=torch.Generator().manual_seed(0),
    )

    print("GA:", gradient_alignment_score(gradient, client_update))
    print("GD:", global_model_difference_score(gradient, before, after))
    print("RA:", reconstruction_loss_score(torch.tensor(0.25)))
    print("AdvSmooth parameters:", defended_after)
    print("AdvSmooth diagnostics:", defense.get_stats())
    print("Metrics:", evaluate_membership_scores([0.8, 0.7], [0.2, 0.3]))


if __name__ == "__main__":
    main()
