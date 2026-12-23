# Native model assets

| Backbone | Source | Resolved revision |
|---|---|---|
| hyenadna-small | [LongSafari/hyenadna-small-32k-seqlen-hf](https://huggingface.co/LongSafari/hyenadna-small-32k-seqlen-hf) | `8fe770c78eb13fe33bf81501612faeddf4d6f331` |
| hyenadna-medium | [LongSafari/hyenadna-medium-450k-seqlen-hf](https://huggingface.co/LongSafari/hyenadna-medium-450k-seqlen-hf) | `42dedd4d374eac0fb8168549e546a3472fbd27ae` |
| hyenadna-large | [LongSafari/hyenadna-large-1m-seqlen-hf](https://huggingface.co/LongSafari/hyenadna-large-1m-seqlen-hf) | `0a629abf9c7f85b4ec9aa6a1aefa3adcf1907446` |
| geneformer-v1-10m | [ctheodoris/Geneformer](https://huggingface.co/ctheodoris/Geneformer) | `1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5` |
| geneformer-v1-12l | [ctheodoris/Geneformer](https://huggingface.co/ctheodoris/Geneformer) | `31bf641d0f173a18a5e06d9a6574bb0d3fe5edc1` |
| dnabert2 | [zhihan1996/DNABERT-2-117M](https://huggingface.co/zhihan1996/DNABERT-2-117M) | `7bce263b15377fc15361f52cfab88f8b586abda0` |
| generator-v2-1.2b | [GenerTeam/GENERator-v2-eukaryote-1.2b-base](https://huggingface.co/GenerTeam/GENERator-v2-eukaryote-1.2b-base) | `c41b0018da9ee13b9e96ee54647de8da381ccd72` |
| scbert | [btraven/scbert-panglao-pretrain](https://huggingface.co/btraven/scbert-panglao-pretrain) | `cbf8b4eb68bb3a17dce9aad7250b5d027fe1f2b6` |

The complete expected weight SHA-256 values are in `configs/models.json`. Downloads stop on a mismatch. Geneformer 6L uses `Geneformer-V1-10M`; 12L uses `gf-12L-30M-i2048` at its own pinned repository revision.

DNABERT-2 combines official weights/tokenizer with a separately pinned, source-hash-checked no-FlashAttention implementation. Original-kernel numerical identity is not asserted.

GENERATOR uses four distinct visible GPUs, bfloat16 native weights, FlashAttention and contiguous decoder-layer placement with autograd-preserving transfers. It does not use inference device offloading. Model-native forward/backward preflight must pass before a full run. A 10 GiB free-memory launch gate is not a peak-memory estimate.

scBERT downloads the pinned Panglao mirror, original source commit and original gene order. Gene2vec is reconstructed from its positional-embedding matrix, with a reference checksum, and registered with the native source tree. The original 16,907-token input is verified before deriving a shadow-only 2,048-token panel. Original mirror-to-author-release byte identity and OneK1K pretraining exclusion remain uncertified.

All model-native input summaries, raw source hashes, fixed query masks and native preprocessing contracts are generated within the workspace. GEFM source-axis and derived-panel audits are distinct. No model weights are distributed in this repository.
