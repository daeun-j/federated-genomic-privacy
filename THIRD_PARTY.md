# Third-party sources and licenses

The local scientific implementation is distributed under the included MIT license. This does not relicense model weights, upstream custom model code or genomic/expression datasets.

- HyenaDNA: LongSafari repositories/checkpoints and the model's own license/provenance.
- Geneformer: the original V1 checkpoints, dictionaries and code from `ctheodoris/Geneformer`, with pinned revisions in the downloader/native asset module.
- DNABERT-2: official `zhihan1996/DNABERT-2-117M` tensors/tokenizer and a separately recorded, source-hash-checked `quietflamingo/dnabert2-no-flashattention` implementation. Config compatibility and reviewed-source hashes are checked; kernel numerical identity is not asserted.
- GENERATOR: `GenerTeam/GENERator-v2-eukaryote-1.2b-base`; source/weight revisions and original native execution requirements are recorded separately from model-family literature.
- scBERT: `TencentAILabHealthcare/scBERT` original architecture and Panglao assets. They must be registered with actual provenance; an unverified mirror is not called official byte identity.
- Genomic inputs: original public GRCh38/phased variation resources and published source QC/metadata; dataset terms remain applicable.
- Expression inputs: OneK1K source records and the pinned CZ CELLxGENE Census release; original source consent/access and redistribution terms remain applicable.
- Downstream inputs: Genomic Benchmarks task data and the source expression panel, with separate original terms.

Downloaders record source URLs/revisions/hashes; downloads and registration are not a blanket permission to redistribute assets. No upstream weights, individual biological records, raw matrices or private training snapshots are bundled in this source folder. The optional local release exporter must be reviewed against the relevant source terms before public posting.
