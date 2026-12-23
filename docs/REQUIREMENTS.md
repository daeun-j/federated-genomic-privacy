# Requirements and implementation

| Requirement | Implementation |
|---|---|
| Donor-disjoint roles and candidate counts | Source freeze, role integrity audit, actual exposure ledgers |
| Exact sequence deduplication and locus overlap | Sequence source audit; same-coordinate four-query packages |
| Pretraining controls | Original native checkpoint scoring with fixed future fine-tuning labels |
| Observation channels | RA, GD, GA and pretrained RA delta; independent external scoring |
| Defense-aware attacks | Defense-matched shadow logistic and random-forest fits; target-only final scoring |
| CDP server access | Explicit upload GA/server variants, separate from the global-release DP guarantee |
| Signed AUROC and low-FPR endpoints | Fixed orientation; empirical FPR caps; no interpolation |
| Worst-case frontier uncertainty | Fixed-count donor bootstrap, reselect maximum per replicate |
| Utility and tuning separation | Native validation/test tasks; optional shadow tuning; checkpoint-bound metrics |
| Model identity | Pinned model revisions and expected weight SHA-256 values |
| Full-parameter Small | No LoRA or trainable regex in initialization or final jobs |
| Optional additional studies | Allele-control command; independent regions and repeated-seed spectral results not asserted |

There is no new DOI or claim of an already published revised archive in this
source package. The release contains configuration and code, not fabricated
measurements or interpolation curves. The existing repository URL in citation
metadata does not assert that this local candidate was uploaded.
