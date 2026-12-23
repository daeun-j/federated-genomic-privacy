"""Metrics reported in the federated GFM privacy experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


@dataclass(frozen=True)
class AttackMetrics:
    auroc: float
    leak: float
    tpr_at_1pct_fpr: float
    n_members: int
    n_nonmembers: int


def _finite(values) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    return array[np.isfinite(array)]


def evaluate_membership_scores(member_scores, nonmember_scores) -> AttackMetrics:
    """Evaluate a fixed attack-score direction.

    Leak is the direction-independent distance between AUROC and chance.
    TPR@1%FPR uses the supplied score direction and linear interpolation of the
    empirical ROC curve.
    """

    members = _finite(member_scores)
    nonmembers = _finite(nonmember_scores)
    if members.size == 0 or nonmembers.size == 0:
        raise ValueError("Both member and non-member scores are required.")

    labels = np.concatenate([np.ones(members.size), np.zeros(nonmembers.size)])
    scores = np.concatenate([members, nonmembers])
    if np.all(scores == scores[0]):
        auroc = 0.5
        tpr = 0.0
    else:
        auroc = float(roc_auc_score(labels, scores))
        fpr, roc_tpr, _ = roc_curve(labels, scores)
        tpr = float(np.interp(0.01, fpr, roc_tpr))

    return AttackMetrics(
        auroc=auroc,
        leak=abs(auroc - 0.5),
        tpr_at_1pct_fpr=tpr,
        n_members=int(members.size),
        n_nonmembers=int(nonmembers.size),
    )


