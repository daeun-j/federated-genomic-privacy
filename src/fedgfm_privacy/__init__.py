"""Privacy-evaluation methods used in the federated GFM study.

Exports are loaded lazily so data preparation does not require importing
PyTorch before a model-based method is used.
"""

from importlib import import_module

__all__ = [
    "AVAILABLE_DEFENSES",
    "AdvSmooth",
    "AttackMetrics",
    "LeakageFilter",
    "build_defense",
    "evaluate_membership_scores",
    "global_model_difference_score",
    "gradient_alignment_score",
    "reconstruction_loss_score",
]

_MODULE_BY_NAME = {
    "global_model_difference_score": "attacks",
    "gradient_alignment_score": "attacks",
    "reconstruction_loss_score": "attacks",
    "AVAILABLE_DEFENSES": "defenses",
    "AdvSmooth": "defenses",
    "LeakageFilter": "defenses",
    "build_defense": "defenses",
    "AttackMetrics": "metrics",
    "evaluate_membership_scores": "metrics",
}


def __getattr__(name: str):
    if name not in _MODULE_BY_NAME:
        raise AttributeError(name)
    return getattr(import_module(f".{_MODULE_BY_NAME[name]}", __name__), name)

