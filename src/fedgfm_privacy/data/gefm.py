"""CELLxGENE download and study-level GEFM client construction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


def download_cellxgene(
    dataset_ids: Sequence[str],
    output: str | Path,
    *,
    organism: str = "Homo sapiens",
    census_version: str = "stable",
) -> Path:
    """Download selected public CELLxGENE Census studies to one AnnData file."""
    try:
        import cellxgene_census
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError('Install the data extras: pip install -e ".[gefm-data]"') from exc

    ids = list(dict.fromkeys(str(item).strip() for item in dataset_ids if str(item).strip()))
    if not ids:
        raise ValueError("At least one CELLxGENE dataset_id is required.")
    value_filter = " or ".join(f"dataset_id == '{item}'" for item in ids)
    with cellxgene_census.open_soma(census_version=census_version) as census:
        adata = cellxgene_census.get_anndata(
            census,
            organism=organism,
            obs_value_filter=value_filter,
            X_name="raw",
        )
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(destination)
    return destination


def _fingerprints(matrix, top_k: int) -> list[str]:
    from scipy import sparse

    output: list[str] = []
    for row_index in range(matrix.shape[0]):
        row = matrix.getrow(row_index) if sparse.issparse(matrix) else np.asarray(matrix[row_index])
        if sparse.issparse(row):
            indices = row.indices
            values = row.data
            chosen = indices[np.argsort(values)[-top_k:]] if indices.size else indices
        else:
            flat = np.asarray(row).reshape(-1)
            count = min(top_k, flat.size)
            chosen = np.argpartition(flat, -count)[-count:] if count else np.array([], dtype=int)
        key = ",".join(map(str, np.sort(chosen).tolist()))
        output.append(hashlib.sha1(key.encode("utf-8")).hexdigest())
    return output


def partition_gefm_clients(
    input_h5ad: str | Path,
    output_dir: str | Path,
    client_studies: Mapping[str, str],
    *,
    study_column: str = "dataset_id",
    min_cells: int = 100,
    fingerprint_top_k: int = 50,
    train_fraction: float = 0.8,
    max_train_cells: int | None = 3000,
    seed: int = 42,
) -> dict[str, int]:
    """Create four study-level clients and remove cross-study duplicates.

    ``client_studies`` maps the public client label (for example ``lung``) to
    one CELLxGENE ``dataset_id``. Complete studies are preserved; cells are not
    randomly redistributed across clients.
    """
    try:
        import anndata as ad
    except ImportError as exc:  # pragma: no cover
        raise ImportError('Install the data extras: pip install -e ".[gefm-data]"') from exc

    if len(client_studies) != 4:
        raise ValueError("The manuscript setting requires exactly four GEFM clients.")
    adata = ad.read_h5ad(input_h5ad)
    if study_column not in adata.obs:
        raise KeyError(f"Missing AnnData.obs column: {study_column}")

    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between zero and one.")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    summary: dict[str, int] = {}
    audit: dict[str, dict[str, object]] = {}
    for label, study_id in client_studies.items():
        subset = adata[adata.obs[study_column].astype(str) == str(study_id)].copy()
        before = int(subset.n_obs)
        if before < min_cells:
            raise ValueError(f"Study {study_id!r} has {before} cells; minimum is {min_cells}.")
        fingerprints = _fingerprints(subset.X, fingerprint_top_k)
        keep = np.asarray([item not in seen for item in fingerprints], dtype=bool)
        seen.update(item for item, retained in zip(fingerprints, keep) if retained)
        subset = subset[keep].copy()
        subset.obs["fl_client"] = str(label)
        rng = np.random.default_rng(seed)
        order = rng.permutation(subset.n_obs)
        n_train_pool = int(round(subset.n_obs * train_fraction))
        train_indices = order[:n_train_pool]
        heldout_indices = order[n_train_pool:]
        if max_train_cells is not None and len(train_indices) > max_train_cells:
            train_indices = train_indices[:max_train_cells]
        train = subset[train_indices].copy()
        heldout = subset[heldout_indices].copy()
        train.obs["split"] = "train"
        heldout.obs["split"] = "heldout"
        train.write_h5ad(out / f"client_{label}.h5ad")
        heldout.write_h5ad(out / f"heldout_{label}.h5ad")
        summary[str(label)] = int(train.n_obs)
        audit[str(label)] = {
            "dataset_id": str(study_id),
            "cells_before_cross_study_dedup": before,
            "cells_after_cross_study_dedup": int(subset.n_obs),
            "train_pool_before_cap": n_train_pool,
            "training_cells": int(train.n_obs),
            "heldout_cells": int(heldout.n_obs),
        }
    (out / "client_manifest.json").write_text(
        json.dumps({
            "clients": audit,
            "fingerprint_top_k": fingerprint_top_k,
            "train_fraction": train_fraction,
            "max_train_cells": max_train_cells,
            "seed": seed,
        }, indent=2),
        encoding="utf-8",
    )
    return summary

