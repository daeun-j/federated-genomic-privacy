# Federated Genomic Foundation Model Privacy Methods

This repository contains the reference implementation used to
evaluate membership-inference leakage and privacy defenses in federated
genome-sequence foundation models (GSFMs) and gene-expression foundation
models (GEFMs), together with public-data preparation, federated-client
construction, and downstream utility evaluation.

The public API is intentionally limited to methods included in the reported
experiments. Development-only attacks, centralized baselines, unused defense
variants, and ablation-only aliases are not exposed.

## Included methods

### Membership-inference attacks

- **Gradient alignment (GA):** compares a candidate-unit descent direction
  with the update transmitted by an identified client.
- **Global-model difference (GD):** compares the candidate-unit descent
  direction with the difference between consecutive global models.
- **Reconstruction-loss attack (RA):** uses negative reconstruction or
  token-prediction loss as the membership score.

Candidate units are sequence windows for GSFMs and probe mini-batches for
GEFMs. The package reports AUROC, `Leak = |AUROC - 0.5|`, and TPR at 1% FPR.

### Defenses

| Public name | Location | Description |
| --- | --- | --- |
| `none` | — | Undefended FedAvg |
| `cdp` | server | Gaussian perturbation after aggregation |
| `ldp` | client | Gaussian perturbation before transmission |
| `ldp_fed` | client | Clipping and local Gaussian/Laplace perturbation |
| `nbafl` | client | Clipping and noise before aggregation |
| `fedsel` | server | Similarity-based selective aggregation |
| `relax_loss` | training | Loss relaxation |
| `soteria` | client | Update-coordinate pruning |
| `leakage_filter` | client | Targeted adaptive update filtering |
| `advsmooth` | server | Adaptive Gaussian smoothing of the aggregated update |

`AdvSmooth` is the targeted server-side smoothing defense used in the experiments.
`LeakageFilter` is exposed as one defense; its internal filtering stages are
not presented as separate methods.

These empirical defenses do not provide formal differential-privacy
guarantees unless a complete, valid privacy accountant is supplied for the
specific training procedure.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

Install the data and downstream dependencies when reproducing the full flow:

```bash
pip install -e ".[all,test]"
```

## Data and FL-client preparation

### GEFM: CELLxGENE Census

The four study IDs used for the lung-, liver-, breast-, and brain-linked
clients are frozen in `configs/data/gefm_client_studies.json`. The downloader
uses the stable CELLxGENE Census release. Each complete
study remains one client; studies below 100 cells are rejected, and cross-study
duplicates are removed with the top-50-expressed-gene fingerprint described in
the manuscript. An 80/20 split is then created, with at most 3,000 training
cells per client, matching the retained experiment manifest. Both training and
held-out H5AD shards are written.

```bash
python scripts/prepare_data.py download-gefm \
  --dataset-ids 0ba16f4b-cb87-4fa3-9363-19fc51eec6e7 \
                0c9a8cfb-6649-4d52-b418-6d8e56bd7afe \
                0c86f0de-ddcb-454c-b00b-37feb69e7da1 \
                0d7f4c06-a6bd-47d2-a42b-3a7196704f77 \
  --output data/gefm/cellxgene_selected.h5ad

python scripts/prepare_data.py partition-gefm \
  --input data/gefm/cellxgene_selected.h5ad \
  --client-studies configs/data/gefm_client_studies.json \
  --output-dir data/gefm/clients
```

The adjacent example file documents the expected mapping format for alternate
cohorts; it is not used by the manuscript workflow.

### GSFM: 1000 Genomes / IGSR

The fixed workflow uses the IGSR 2019 integrated, phased, biallelic SNV+INDEL
GRCh38 reanalysis of the Phase 3 low-coverage and exome data. The main call set
contains the unrelated Phase 3 panel. The workflow downloads the official
chromosome-1 VCF index, Phase 3 sample panel, and a versioned Ensembl GRCh38
chromosome-1 FASTA.
It then retrieves only `1:10,000,001-10,250,000` (the release uses Ensembl-style
contig name `1`), retains SNVs and indels,
normalizes multiallelic records against the reference, indexes the regional
VCF/FASTA, groups samples into AFR, AMR, EAS, EUR, and SAS clients, inserts
phased alleles, and writes 10-kb windows with a 5-kb stride. The equivalent
0-based half-open interval is `[10,000,000, 10,250,000)`. Client windows are
stored as compressed `client_<SUPERPOP>.jsonl.gz` files. After indel insertion,
right overflow is truncated and deletions are right-padded with `N`, so every
model input remains exactly 10,000 bases.

The frozen Phase 3 panel contains 2,504 samples. The 2019 GRCh38 VCF contains
2,503 of them; `NA18498` is absent and is therefore recorded under
`missing_panel_samples` rather than silently imputed. The 45 VCF samples not in
the frozen Phase 3 panel are excluded.

```bash
bash scripts/prepare_gsfm_grch38.sh data/gsfm
```

The resolved sources and interval convention are frozen in
`configs/data/gsfm_download.json`. `bcftools`, `tabix`, and the Python
`gsfm-data` dependencies are required. The regional VCF is used instead of
downloading the complete 1.0-GB chromosome-1 file. Expected variant, sample,
and client-window counts are frozen in
`configs/data/gsfm_expected_manifest.json` and checked automatically.

## Downstream utility tests

GEFM utility is the held-out cell-type clustering ARI. Save the checkpoint's
held-out cell embeddings as an NPZ with `embeddings` and `cell_types` arrays:

```bash
python scripts/evaluate_downstream.py gefm --embeddings heldout_cells.npz
```

GSFM utility uses frozen-representation linear probes on ClinVar, the
Nucleotide Transformer tasks, Genomic Benchmarks, and the remaining reported
gene-level tasks. Save train/test NPZ files with `embeddings` and `labels`:

```bash
python scripts/prepare_data.py download-gsfm-downstream \
  --output-dir data/gsfm/downstream

python scripts/evaluate_downstream.py gsfm \
  --train train_embeddings.npz --test test_embeddings.npz
```

The exact public task registry is returned by
`fedgfm_privacy.downstream.gsfm.manuscript_gsfm_tasks()`. Backbone-specific
tokenization and embedding extraction remain in each model adapter; the shared
evaluation code starts from frozen embeddings so the scoring protocol is
identical across all five GSFMs.

## Minimal usage

```python
import torch

from fedgfm_privacy.attacks import gradient_alignment_score
from fedgfm_privacy.defenses import build_defense
from fedgfm_privacy.metrics import evaluate_membership_scores

candidate_gradient = {"encoder.weight": torch.randn(32, 8)}
transmitted_update = {"encoder.weight": torch.randn(32, 8)}

score = gradient_alignment_score(candidate_gradient, transmitted_update)
defense = build_defense("advsmooth", kappa=0.01)
metrics = evaluate_membership_scores(member_scores, nonmember_scores)
```

See [`examples/method_demo.py`](examples/method_demo.py) for a model-independent
smoke example and [`configs/manuscript_methods.json`](configs/manuscript_methods.json)
for the public method registry.

## Repository layout

```text
.
├── configs/                 # Manuscript-facing method names and settings
├── examples/                # Small API example
├── results/                 # Guidance for releasing verified per-run metrics
├── scripts/                 # Data preparation and downstream evaluation CLIs
├── src/fedgfm_privacy/
│   ├── attacks.py           # GA, GD, and RA scores
│   ├── data/                # CELLxGENE and 1000 Genomes client construction
│   ├── defenses.py          # Reported defenses only
│   ├── downstream/          # GSFM linear probes and GEFM clustering ARI
│   └── metrics.py           # AUROC, Leak, and TPR@1%FPR
└── tests/                   # CPU smoke tests
```

## Scope and responsible use

The code is provided for authorized privacy evaluation of federated learning
systems. It does not include private datasets, model checkpoints, credentials,
or institution-specific paths. Users are responsible for complying with the
licenses and data-use conditions of the genomic datasets and pretrained models
they evaluate.
