# Completed outputs and interrupted work

Workspace initialization, source freezes, settings and jobs are hash-bound.
Repeating a completed stage verifies its inputs before reusing it. A changed
catalog, protocol or selection requires a new workspace.

Interrupted training is preserved rather than silently overwritten. Use
`recover --workspace WORK --path EXACT_INCOMPLETE_CHILD` to archive an incomplete
run or assessment, inspect the cause, then retry the stage. This is a fresh
run, not a claim to continue the same private DP noise trajectory. Previously
published releases remain part of any privacy-composition analysis.

`train --limit N` intentionally runs a bounded number of pending jobs. The final
report refuses incomplete target/shadow pairs. `status` reads state without
launching training. `prune-lr` lists eligible completed Site FedAvg LR trial
weights; `--apply` deletes only the validated retirement inventory. Final
checkpoints and observer artifacts remain available for utility/attack verification.

The code retains one weighted update sum per client and one clipped donor sum,
preserving accumulation order and normalizers. Native cell microbatches keep the
configured optimizer batch mean. Do not silently lower the input budget, alter
the donor roster, change batch size or enable LoRA to resolve an OOM.
