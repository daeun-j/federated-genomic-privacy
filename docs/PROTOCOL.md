# Scientific protocol

The attacker's input is a known candidate donor package. The unknown is whether
that package participated in the specified fine-tuning run. Target donors are
reserved for final evaluation. Shadow donors fit attack classifiers and support
development; target labels and test utility do not select parameters or directions.

| Item | GSFM | GEFM |
|---|---|---|
| Source | Phased 1000 Genomes GRCh38 | OneK1K blood, one study/assay/fine cell type |
| Fixed query budget | Two loci x two phased haplotypes | Four disjoint 16-cell probes |
| Donor package | Four sequence queries | 64 cells, four probes |
| Target member / nonmember | 100 / 120 | 160 / 320 |
| Shadow member / nonmember | 100 / 100 | 160 / 160 |
| Other source donors | Eight reserve | 176 reserve |
| Simulated clients | Five ancestry groups | Four groups of author-recorded multiplex pools |

The sequence intervals are chromosome 1 `[16500000,16532000)` and
`[98250000,98282000)`: GRCh38, 0-based, half-open coordinates. Their coordinate
overlap is zero. This representation convention does not justify region
selection biologically. Exact cross-donor sequence identity is removed before
assigning membership roles; near-identity remains. Locus stratification is not
an independently added-region experiment or genome-wide validation.

OneK1K source preparation keeps the declared study, 10x 3-prime v2 assay and
central-memory CD4-positive alpha-beta T-cell annotation. Author donor and pool
metadata determine the source identity. Four simulated clients are technical
pool groups, not four hospitals or disease cohorts. Geneformer and scBERT use
native preprocessing; native token collisions are audited separately from raw
cell identity. A 2,048-token limit does not make their gene representations identical.

The release's default budget is 50 rounds, batch 4, one epoch and seed 42; these
are read from `protocol.json` (or `init --policy`) and are not fixed in code.
The default plan has ten conditions and one target/shadow pair per condition.
`init --defenses ...` freezes a smaller condition set for the workspace; the
final budget is two jobs per selected condition. Reporting requires every
selected pair, and does not require runs for unselected conditions. Optional
LF/AS development needs an undefended shadow reference even if the final
condition set omits `none`.
Published training seeds are distinct from private DP noise seeds. Donor
contributions are clipped, all declared slots participate and absent local-DP
donors emit noisy zero slots. Accounting uses full-participation Gaussian zCDP
composition with delta 1e-5, without subsampling amplification. Central DP covers
the global release trajectory, not raw uploads visible to an aggregator.
Diagnostic metrics and attack-score files are evaluation artifacts, not DP releases.

LDP-Fed, NbAFL, FedSEL, RelaxLoss and Soteria are documented GFM adaptations.
Their exact model-specific settings are in `configs/reproduction.json`.
LDP-Fed/NbAFL protect a site-level release under their stated adjacency; they
are not relabeled donor DP. Soteria uses an initial training-only reference
per site and exact feature sensitivity of the native prediction head.

Signed AUROC is AUROC minus 0.5, without absolute value or target-driven reversal.
TPR thresholds retain whole score ties at empirical FPR <= 5% or <= 1%; no ROC
interpolation is used. Bootstrap units are donors, with fixed member/nonmember
counts and 2,000 replicates. Observed-attack frontier maxima are selected again
inside every replicate. Percentile limits are not moved to contain the point.
These intervals are conditional on the training seed and frozen query panel.

Window/probe observations are averaged within donor before donor-level metrics.
The resulting membership is conditional on the small observed package. It does
not establish membership of a person's complete genome, tissue or clinical cohort.
Original-checkpoint controls use future fine-tuning labels and do not certify
pretraining-corpus exclusion. Additional independent regions and multiseed
spectral ablations are not claimed by this primary release.
