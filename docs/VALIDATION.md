# Validation scope

The CPU test suite after the defense-selection and configuration updates on
23 December 2026 completed with **251 passed, 5 skipped and 1 warning**. The skips require unavailable official Small
source assets; they are not counted as successful native-model validation.
The warning concerns AnnData string index conversion. All ten native defense paths ran on the tiny fixture.

The release is checked with CPU tests, staged CLI initialization for both
modalities, a synthetic training/observer/utility integration run, and a wheel
installation check. The focused tests exercise all ten native training defense
paths on a small embedding model, fixed-size donor bootstrap ROC calculations,
per-replicate attack reselection, original-head Soteria calibration, private
noise accounting and exact-order streaming aggregation. Non-finite native
validation losses and attack gradients/scores stop evaluation rather than
becoming reported measurements.

Defense-selection checks cover both modality entry points, each of the ten
conditions as a standalone final pair, saved multi-condition choices,
selection/contract integrity, selective shadow development and a report that
finishes without unselected runs. Expensive model/observer operations in those
selection-flow checks use fixtures; the native-model scope below still applies.

The built wheel was installed into a separate temporary directory. Both
modality initializers, packaged configuration lookup and the complete synthetic
training/observer/utility smoke run passed from that installed copy.

These are software checks. The eight large pretrained models, raw source
downloads, 50-round jobs and their native utilities were not all rerun from
scratch as part of packaging. Run `native-export`, `audit`, `preflight` and
`pretrained` in each actual model environment before training.

Skipped tests are reported as skipped. Installed versions are visible through
`doctor`; `requirements/observed-runtime.txt` records a previously observed
runtime, not a freshly verified universal dependency lock.

Historical tests for the old 200-round final-plan interface were replaced by
the public-plan contract (20 jobs by default, or two per selected condition).
Core donor identity, preprocessing,
privacy accounting, attack boundaries and shadow-only tuning tests remain.
Scientific schema identifiers in source manifests are retained even though
legacy version suffixes were removed from public filenames and entry points.
