# Donor-level privacy evaluation for genomic foundation models

Code for donor-disjoint data preparation, federated **full fine-tuning**, privacy
defenses, defense-aware membership inference, downstream utility evaluation and
donor-bootstrap confidence intervals.

- **GSFM** (sequence models) and **GEFM** (expression models) use separate commands
  and workspaces; one workspace owns one model.
- Every parameter is trained (backbone, embeddings and prediction head). LoRA and
  parameter subsets are rejected, and a job fails if any tensor is frozen.
- Training settings are read from JSON files, not from code (see
  [Configuration](#configuration)).

Default protocol: 50 rounds, batch size 4, one local epoch, seed 42. Ten methods give
**20 final jobs per model** (target and shadow for each): None, LeakageFilter,
AdvSmooth, Donor CDP, Donor LDP, LDP-Fed, NbAFL, FedSEL, RelaxLoss and Soteria. The
donor-DP comparison fixes epsilon = 4.

## Models

| Family | Models |
|---|---|
| GSFM | `hyenadna-small`, `hyenadna-medium`, `hyenadna-large`, `dnabert2`, `generator-v2-1.2b` |
| GEFM | `geneformer-v1-10m` (6L), `geneformer-v1-12l`, `scbert` |

Pinned revisions and weight hashes are in [configs/models.json](configs/models.json);
see [docs/MODELS.md](docs/MODELS.md) for native runtimes. No weights are distributed here.

## Hardware

| Model | GPUs |
|---|---|
| `hyenadna-*`, `dnabert2`, `geneformer-*`, `scbert` | one CUDA GPU (`CUDA_VISIBLE_DEVICES=0`) |
| `generator-v2-1.2b` | **exactly four** visible GPUs, bfloat16 weights, FlashAttention; decoder layers are split across the GPUs and the model is trained in full |

Peak GPU memory per model has not been measured for this release; the launch gate
(`--min-free-gib`, default 10) only checks free memory when a stage starts. Independent
workspaces can run in parallel on different GPUs. Lower `batch_size` (or set a
per-model `model_batch_sizes` entry) in the protocol file if a model runs out of memory;
this changes the experiment, so use a new workspace.

## Installation

Use Python 3.11. Keep datasets, weights and outputs outside this checkout.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Use the CPU index instead for CPU-only checks.
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -c requirements/public-constraints.txt -e '.[training,data,download,test]'
python scripts/gsfm.py doctor
```

scBERT also needs `python -m pip install -e '.[scbert]'`. GENERATOR needs a compatible
FlashAttention build and four visible GPUs.

## Offline check

```bash
python scripts/gsfm.py smoke --output ../synthetic-check
python -m pytest tests -q
python scripts/check_release.py
```

The smoke fixture trains a tiny CPU network on synthetic data and exercises donor
splitting, federated updates, the defenses, external scoring, attack fitting and the
utility probe. It says nothing about native models or biology.

## Run an experiment

Replace `gsfm.py` with `gefm.py` and the model name for expression models.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false

# 1. Prepare data and model (downloads, donor split, downstream data, checks)
python scripts/gsfm.py init          --workspace ../work --models hyenadna-small
python scripts/gsfm.py data          --workspace ../work   # download sources and split donors
python scripts/gsfm.py split         --workspace ../work   # verify the frozen split
python scripts/gsfm.py utility-data  --workspace ../work   # downstream benchmark data
python scripts/gsfm.py models        --workspace ../work   # download pinned weights
python scripts/gsfm.py configure     --workspace ../work
python scripts/gsfm.py native-export --workspace ../work
python scripts/gsfm.py audit         --workspace ../work
python scripts/gsfm.py preflight     --workspace ../work   # native forward/backward check
python scripts/gsfm.py pretrained    --workspace ../work

# 2. Train and evaluate
python scripts/gsfm.py freeze --workspace ../work
python scripts/gsfm.py plan   --workspace ../work
python scripts/gsfm.py train  --workspace ../work
python scripts/gsfm.py report --workspace ../work
python scripts/gsfm.py status --workspace ../work
```

`run-all` runs the preparation and reference-setting stages in order. After an
editable install the same commands are `fedgfm-privacy gsfm ...` and `fedgfm-privacy gefm ...`.
GENERATOR needs `CUDA_VISIBLE_DEVICES=0,1,2,3`. The launch gate requires 10 GiB free on
each selected GPU; it is not a memory reservation.

### Choose which defenses to run

Pass `--defenses` to `init`; every later stage uses that saved selection. Omit it to
run all ten conditions of the policy.

```bash
python scripts/gsfm.py init --workspace ../work-lf-as --models hyenadna-small \
    --defenses none leakage_filter advsmooth
python scripts/gsfm.py run-all --workspace ../work-lf-as
```

Identifiers: `none`, `leakage_filter`, `advsmooth`, `donor_cdp`, `donor_ldp`,
`ldp_fed`, `nbafl`, `fedsel`, `relax_loss`, `soteria`. Each selected condition is a
target/shadow pair (two jobs), so the example above creates six jobs. Training,
reports and exports cover only the selected conditions, and `status` lists them. An
undefended condition runs only if `none` is selected. With a subset, `develop`
searches only the selected LF/AS and donor-DP methods; LF/AS tuning still trains an
undefended shadow reference for its paired utility constraint, and fixed baselines use
their reference settings without extra development jobs. The selection is frozen in `experiment.json`
and the contract; use a new workspace to change it. With a custom `--policy` that
already restricts `primary_methods`, `--defenses` must be a subset of it.

Optional stages:

- `lr-search`, then `freeze` and `develop`: a new shadow-only search for the learning
  rate, LF/AS strength and the epsilon/clipping grid, run before `plan`. Without it the
  values in `reproduction.json` are used and no new search is claimed.
- `alleles --phase both`: sequence-substitution controls (GSFM).
- `export`, `prune-lr`, `recover`: release export, checkpoint cleanup and archiving of
  interrupted runs ([docs/RECOVERY.md](docs/RECOVERY.md)).

## Configuration

Copy [configs/protocol.json](configs/protocol.json) and
[configs/reproduction.json](configs/reproduction.json), edit the copies and pass them
to `init`. Each combination of settings is its own workspace.

```bash
python scripts/gsfm.py init --workspace ../work-s43 --models hyenadna-small \
    --policy my_protocol.json --reproduction my_reproduction.json
```

| File | Settings |
|---|---|
| `protocol.json` | `rounds` (`checkpoints` must be `[rounds]`), `batch_size` (`model_batch_sizes` overrides it per model), `local_epochs`, `weight_decay`, `gradient_clip` (`null` disables), `final_seeds` (exactly one), `epsilon_grid`, `final_epsilon`, `primary_methods` (or `init --defenses`), `bootstrap_repeats`, and the utility options below |
| `reproduction.json` | per-model `learning_rate` and defense parameters |

The workspace stores a frozen copy of both files and every job is checked against it,
so a mismatch aborts the run. Editing the checkout or a frozen workspace afterwards is
refused. To repeat an experiment with another seed, create a new workspace with a
different `final_seeds`.

## Downstream utility

Utility is measured after federated training with a frozen-embedding linear probe
(standardized logistic regression, class-balanced). The probe is fit on the train
split and scored on validation or test; the model is not fine-tuned further.

**GSFM** utility is the mean accuracy over the tasks of the suites chosen with
`utility_suites` (default `["genomic_benchmarks"]`):

| Suite | Tasks | Source |
|---|---|---|
| `genomic_benchmarks` | `human_nontata_promoters`, `human_enhancers_cohn` | Genomic Benchmarks v0 (pinned commit, Zenodo checksum) |
| `nucleotide_transformer` | up to 16 tasks from `utility_nt_tasks` | `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`, pinned revision |
| `clinvar` | `variant_effect_pathogenic_clinvar` (1,024 bp windows) | pinned coordinate table of `InstaDeepAI/genomics-long-range-benchmark`; windows cut from UCSC hg38 (about 1 GB download) |

```json
"utility_suites": ["genomic_benchmarks", "nucleotide_transformer", "clinvar"],
"utility_nt_tasks": ["promoter_tata", "H3K4me3"],
"utility_train_cap": 2000,
"utility_eval_cap": 500
```

Records are pooled and re-split by genomic dependence group (coordinate overlap,
exact and reverse-complement duplicates); the privacy chromosome is excluded. Each task
keeps at most `utility_train_cap` records per class for fitting and `utility_eval_cap`
per class for validation and for test. A task with fewer than 100 records per class and
role stops preparation and is named in the error. ClinVar variants are represented as
`[ref embedding, alt embedding - ref embedding]`. Changing the suites changes the
utility scale, so compare runs only with the same suites. Cost grows with the number of
tasks: one forward pass per record (two for ClinVar) and checkpoint.

**GEFM** utility is a donor-weighted cell-type probe on OneK1K cells from donors that
are disjoint from federated training.

## GEFM notes

Input length is 2,048 tokens. scBERT selects 2,047 genes using shadow-training
expression-bin variance, then keeps its cell token and the original gene2vec rows; the
checkpoint vocabulary and prediction head are not resized.

## Results

Written to `<workspace>/results/`:

- `attacker_metrics.csv`: AUROC, signed AUROC - 0.5 and TPR at empirical FPR caps of
  5% and 1%, with confidence intervals.
- `frontiers_by_observer.csv`: observed maxima for the external, server-upload,
  all-available and legacy external-logistic observers. Each of the 2,000
  membership-stratified donor-bootstrap replicates reselects its best attack; there is
  no ROC interpolation or clipping of percentile intervals.
- `utility.csv`: downstream metrics, one column per task.
- `conditions/*/donor_bootstrap.npz`: donor multiplicities and attacker TPR draws.

Each privacy estimate is paired with the utility of its own checkpoint. Adaptive
classifiers are fit on shadow donors trained with the same defense. Central-DP server
uploads are evaluated explicitly and lie outside the central-DP guarantee of the
released model.

## Scope

Membership means participation of the fixed query package. It does not establish
whole-genome, disease or clinical membership. Exact deduplication does not remove
near-homology or certify that a donor is absent from pretraining data.

This source release contains no result snapshots, raw counts or genomes, model weights
or private DP random states. Native GPU runs have not been repeated for this release.
See [docs/PROTOCOL.md](docs/PROTOCOL.md), [docs/VALIDATION.md](docs/VALIDATION.md) and
[docs/REQUIREMENTS.md](docs/REQUIREMENTS.md).

## License

Code is MIT licensed ([LICENSE](LICENSE)). Datasets, weights and upstream model code
keep their own terms ([THIRD_PARTY.md](THIRD_PARTY.md)).

## Citation

Archived on Zenodo: v1.1.0 [10.5281/zenodo.25581315](https://doi.org/10.5281/zenodo.25581315);
all versions [10.5281/zenodo.22711886](https://doi.org/10.5281/zenodo.22711886).
See [CITATION.cff](CITATION.cff).
