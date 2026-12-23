"""1000 Genomes download, ancestry clients, and sequence-window construction."""

from __future__ import annotations

import json
import gzip
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Mapping

SUPERPOPULATIONS = ("AFR", "AMR", "EAS", "EUR", "SAS")


def download_files(files: Mapping[str, str], output_dir: str | Path) -> dict[str, Path]:
    """Download URL-to-filename entries from an explicit, versioned manifest."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    for filename, url in files.items():
        destination = out / filename
        if not destination.exists():
            urllib.request.urlretrieve(url, destination)
        result[filename] = destination
    return result


def read_superpopulation_panel(panel_path: str | Path) -> dict[str, list[str]]:
    """Read an IGSR sample panel and group samples into the five clients."""
    clients: dict[str, list[str]] = defaultdict(list)
    with Path(panel_path).open(encoding="utf-8") as handle:
        header = handle.readline().strip().split("\t")
        lowered = [item.lower() for item in header]
        sample_index = next((lowered.index(key) for key in ("sample", "sample_id") if key in lowered), 0)
        super_index = next(
            (lowered.index(key) for key in ("super_pop", "superpopulation", "superpopulation code") if key in lowered),
            2,
        )
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) <= max(sample_index, super_index):
                continue
            group = fields[super_index].upper()
            if group in SUPERPOPULATIONS:
                clients[group].append(fields[sample_index])
    missing = [group for group in SUPERPOPULATIONS if not clients[group]]
    if missing:
        raise ValueError(f"Panel contains no samples for: {', '.join(missing)}")
    return {group: clients[group] for group in SUPERPOPULATIONS}


def _resolve_contig(vcf, fasta, requested: str) -> tuple[str, str]:
    candidates = (requested, requested.removeprefix("chr"), f"chr{requested.removeprefix('chr')}")
    vcf_name = next((item for item in candidates if item in vcf.header.contigs), None)
    fasta_name = next((item for item in candidates if item in fasta.references), None)
    if vcf_name is None or fasta_name is None:
        raise ValueError(f"Could not resolve contig {requested!r} in both VCF and FASTA.")
    return vcf_name, fasta_name


def build_gsfm_windows(
    vcf_path: str | Path,
    reference_fasta: str | Path,
    panel_path: str | Path,
    output_dir: str | Path,
    *,
    chromosome: str = "1",
    start: int = 10_000_000,
    end: int = 10_250_000,
    window_size: int = 10_000,
    stride: int = 5_000,
) -> dict[str, int]:
    """Insert phased variants into fixed reference windows and write JSONL clients."""
    try:
        import pysam
    except ImportError as exc:  # pragma: no cover
        raise ImportError('Install the data extras: pip install -e ".[gsfm-data]"') from exc

    clients = read_superpopulation_panel(panel_path)
    vcf = pysam.VariantFile(str(vcf_path))
    fasta = pysam.FastaFile(str(reference_fasta))
    vcf_contig, fasta_contig = _resolve_contig(vcf, fasta, chromosome)
    vcf_samples = set(vcf.header.samples)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    client_manifest: dict[str, dict[str, int | str]] = {}
    missing_panel_samples: dict[str, list[str]] = {}
    windows_per_haplotype = len(range(start, end - window_size + 1, stride))
    for group, panel_samples in clients.items():
        samples = [sample for sample in panel_samples if sample in vcf_samples]
        missing_panel_samples[group] = [sample for sample in panel_samples if sample not in vcf_samples]
        count = 0
        with gzip.open(out / f"client_{group}.jsonl.gz", "wt", encoding="utf-8") as handle:
            for left in range(start, end - window_size + 1, stride):
                right = left + window_size
                reference = fasta.fetch(fasta_contig, left, right).upper()
                records = list(vcf.fetch(vcf_contig, left, right))
                for sample in samples:
                    for haplotype in (0, 1):
                        sequence = reference
                        edits: list[tuple[int, int, str]] = []
                        for record in records:
                            call = record.samples[sample]
                            genotype = call.get("GT")
                            if not genotype or len(genotype) <= haplotype or genotype[haplotype] in (None, 0):
                                continue
                            if not call.phased:
                                raise ValueError(
                                    f"Encountered an unphased non-reference genotype for {sample} at "
                                    f"{vcf_contig}:{record.pos}."
                                )
                            allele_index = genotype[haplotype]
                            if allele_index >= len(record.alleles):
                                continue
                            offset = record.start - left
                            ref = record.ref.upper()
                            alt = record.alleles[allele_index].upper()
                            if 0 <= offset and offset + len(ref) <= len(reference):
                                edits.append((offset, offset + len(ref), alt))
                        for edit_start, edit_end, alternate in sorted(edits, reverse=True):
                            sequence = sequence[:edit_start] + alternate + sequence[edit_end:]
                        # Reference-coordinate windows remain fixed-size model inputs
                        # after indel insertion. Truncate right-overflow or right-pad
                        # deletions with N, matching the declared 10-kb unit.
                        sequence = sequence[:window_size].ljust(window_size, "N")
                        handle.write(json.dumps({
                            "client": group,
                            "sample": sample,
                            "haplotype": haplotype,
                            "chromosome": chromosome,
                            "start": left,
                            "end": right,
                            "sequence": sequence,
                        }) + "\n")
                        count += 1
        counts[group] = count
        client_manifest[group] = {
            "samples": len(samples),
            "haplotypes_per_sample": 2,
            "windows_per_haplotype": windows_per_haplotype,
            "records": count,
            "file": f"client_{group}.jsonl.gz",
        }
    manifest = {
        "assembly": "GRCh38",
        "coordinate_system": "0-based, half-open",
        "chromosome": chromosome,
        "start": start,
        "end": end,
        "window_size": window_size,
        "stride": stride,
        "clients": client_manifest,
        "panel_samples": sum(len(values) for values in clients.values()),
        "panel_samples_present_in_vcf": sum(item["samples"] for item in client_manifest.values()),
        "missing_panel_samples": missing_panel_samples,
        "counts": counts,
    }
    (out / "client_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return counts

