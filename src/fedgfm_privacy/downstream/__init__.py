"""Downstream utility protocols (linear probe for GSFM, clustering ARI for GEFM)."""

from .gefm import cell_type_clustering_ari
from .gsfm import evaluate_linear_probe, manuscript_gsfm_tasks

__all__ = ["cell_type_clustering_ari", "evaluate_linear_probe", "manuscript_gsfm_tasks"]

