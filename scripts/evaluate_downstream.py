#!/usr/bin/env python3
"""Evaluate saved embeddings using the manuscript downstream protocols."""

from __future__ import annotations

import argparse
import json

import numpy as np

from fedgfm_privacy.downstream.gefm import cell_type_clustering_ari
from fedgfm_privacy.downstream.gsfm import evaluate_linear_probe


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="modality", required=True)
    gefm = sub.add_parser("gefm")
    gefm.add_argument("--embeddings", required=True, help="NPZ with embeddings and cell_types")
    gsfm = sub.add_parser("gsfm")
    gsfm.add_argument("--train", required=True, help="NPZ with embeddings and labels")
    gsfm.add_argument("--test", required=True, help="NPZ with embeddings and labels")
    args = parser.parse_args()
    if args.modality == "gefm":
        data = np.load(args.embeddings, allow_pickle=False)
        result = {"ari": cell_type_clustering_ari(data["embeddings"], data["cell_types"])}
    else:
        train = np.load(args.train, allow_pickle=False)
        test = np.load(args.test, allow_pickle=False)
        result = evaluate_linear_probe(train["embeddings"], train["labels"], test["embeddings"], test["labels"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
