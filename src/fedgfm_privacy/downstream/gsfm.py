"""Frozen-embedding linear-probe evaluation for reported GSFM benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NT_DATASET = "InstaDeepAI/nucleotide_transformer_downstream_tasks_revised"
NT_REVISION = "851f9946252e90c665cdb3cc3eedb78f1f26197c"
CLINVAR_DATASET = "InstaDeepAI/genomics-long-range-benchmark"
CLINVAR_REVISION = "b56f68ee30c01daf8f80a8d0b8a47f84199de08e"
CLINVAR_FILE = "variant_effect_pathogenic/vep_pathogenic_coding.csv"
CLINVAR_TASK = "variant_effect_pathogenic_clinvar"
CLINVAR_WINDOW = 1024
HG38_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz"
NT_TASKS = (
    "H2AFZ", "H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me2",
    "H3K4me3", "H3K9ac", "H3K9me3", "H4K20me1", "promoter_all",
    "promoter_no_tata", "promoter_tata", "enhancers", "enhancers_types",
    "splice_sites_all",
)
GENOMIC_BENCHMARK_TASKS = (
    "human_enhancers_cohn",
    "human_nontata_promoters",
)
SUITES = ("genomic_benchmarks", "nucleotide_transformer", "clinvar")


def manuscript_gsfm_tasks() -> dict[str, Any]:
    """Return the public benchmark registry that the utility stage can build.

    Suites are selected with ``utility_suites`` in the protocol file; each task is
    scored with a frozen-embedding linear probe and the utility is their mean accuracy.
    """
    return {
        "genomic_benchmarks": {"tasks": list(GENOMIC_BENCHMARK_TASKS)},
        "nucleotide_transformer": {"dataset": NT_DATASET, "revision": NT_REVISION, "tasks": list(NT_TASKS)},
        "clinvar": {"dataset": CLINVAR_DATASET, "revision": CLINVAR_REVISION, "task": CLINVAR_TASK,
                    "window": CLINVAR_WINDOW},
    }


def evaluate_linear_probe(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
    *,
    seed: int = 42,
    max_iter: int = 2000,
) -> dict[str, float]:
    """Fit the reported frozen-representation linear probe and score a test set."""
    x_train, y_train = np.asarray(train_embeddings), np.asarray(train_labels)
    x_test, y_test = np.asarray(test_embeddings), np.asarray(test_labels)
    if x_train.ndim != 2 or x_test.ndim != 2:
        raise ValueError("Embedding arrays must be two-dimensional.")
    probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=max_iter, random_state=seed, class_weight="balanced"),
    )
    probe.fit(x_train, y_train)
    prediction = probe.predict(x_test)
    result = {
        "accuracy": float(accuracy_score(y_test, prediction)),
        "mcc": float(matthews_corrcoef(y_test, prediction)),
    }
    if np.unique(y_test).size == 2:
        result["auroc"] = float(roc_auc_score(y_test, probe.predict_proba(x_test)[:, 1]))
    return result


def composite_utility(task_scores: dict[str, float]) -> float:
    """Unweighted mean across the reported GSFM downstream task scores."""
    if not task_scores:
        raise ValueError("At least one task score is required.")
    return float(np.mean(list(task_scores.values())))

