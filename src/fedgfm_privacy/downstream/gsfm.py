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
CLINVAR_DATASET = "InstaDeepAI/genomics-long-range-benchmark"
CLINVAR_TASK = "variant_effect_pathogenic_clinvar"
NT_TASKS = (
    "H2AFZ", "H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me2",
    "H3K4me3", "H3K9ac", "H3K9me3", "H4K20me1", "promoter_all",
    "promoter_no_tata", "promoter_tata", "enhancers", "enhancers_types",
    "splice_sites_all",
)
GENOMIC_BENCHMARK_TASKS = (
    "human_enhancers_cohn",
    "human_enhancers_ensembl",
    "human_nontata_promoters",
    "human_ocr_ensembl",
)


def manuscript_gsfm_tasks() -> dict[str, Any]:
    """Return the exact public benchmark registry used for GSFM utility."""
    return {
        "clinvar": {"dataset": CLINVAR_DATASET, "task": CLINVAR_TASK},
        "nucleotide_transformer": {"dataset": NT_DATASET, "tasks": list(NT_TASKS)},
        "genomic_benchmarks": {"tasks": list(GENOMIC_BENCHMARK_TASKS)},
    }


def download_manuscript_benchmarks(output_dir: str | Path) -> dict[str, str]:
    """Materialize the public GSFM downstream datasets used by the study."""
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover
        raise ImportError('Install the downstream extras: pip install -e ".[downstream-data]"') from exc

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    locations: dict[str, str] = {}
    nt = load_dataset(NT_DATASET)
    nt_path = out / "nucleotide_transformer"
    nt.save_to_disk(str(nt_path))
    locations["nucleotide_transformer"] = str(nt_path)

    clinvar = load_dataset(
        CLINVAR_DATASET,
        task_name=CLINVAR_TASK,
        sequence_length=1024,
        trust_remote_code=True,
    )
    clinvar_path = out / "clinvar"
    clinvar.save_to_disk(str(clinvar_path))
    locations["clinvar"] = str(clinvar_path)

    try:
        from genomic_benchmarks.dataset_getters.pytorch_datasets import get_dataset
    except ImportError as exc:  # pragma: no cover
        raise ImportError('Install the downstream extras: pip install -e ".[downstream-data]"') from exc
    for task in GENOMIC_BENCHMARK_TASKS:
        get_dataset(task, split="train", version=0)
        get_dataset(task, split="test", version=0)
    locations["genomic_benchmarks"] = "package cache"
    return locations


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
