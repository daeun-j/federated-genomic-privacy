#!/usr/bin/env python3
"""Download public inputs and construct manuscript FL clients."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    gefm_download = sub.add_parser("download-gefm")
    gefm_download.add_argument("--dataset-ids", nargs="+", required=True)
    gefm_download.add_argument("--output", required=True)
    gefm_split = sub.add_parser("partition-gefm")
    gefm_split.add_argument("--input", required=True)
    gefm_split.add_argument("--output-dir", required=True)
    gefm_split.add_argument("--client-studies", required=True, help="JSON mapping tissue label to dataset_id")
    gsfm_download = sub.add_parser("download-gsfm")
    gsfm_download.add_argument("--manifest", required=True, help="JSON mapping local filename to public URL")
    gsfm_download.add_argument("--output-dir", required=True)
    gsfm_split = sub.add_parser("partition-gsfm")
    gsfm_split.add_argument("--vcf", required=True)
    gsfm_split.add_argument("--reference", required=True)
    gsfm_split.add_argument("--panel", required=True)
    gsfm_split.add_argument("--output-dir", required=True)
    downstream = sub.add_parser("download-gsfm-downstream")
    downstream.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    if args.command == "download-gefm":
        from fedgfm_privacy.data.gefm import download_cellxgene
        download_cellxgene(args.dataset_ids, args.output)
    elif args.command == "partition-gefm":
        from fedgfm_privacy.data.gefm import partition_gefm_clients
        mapping = json.loads(Path(args.client_studies).read_text(encoding="utf-8"))
        print(json.dumps(partition_gefm_clients(args.input, args.output_dir, mapping), indent=2))
    elif args.command == "download-gsfm":
        from fedgfm_privacy.data.gsfm import download_files
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        download_files(manifest["files"], args.output_dir)
    elif args.command == "partition-gsfm":
        from fedgfm_privacy.data.gsfm import build_gsfm_windows
        print(json.dumps(build_gsfm_windows(args.vcf, args.reference, args.panel, args.output_dir), indent=2))
    else:
        from fedgfm_privacy.downstream.gsfm import download_manuscript_benchmarks
        print(json.dumps(download_manuscript_benchmarks(args.output_dir), indent=2))


if __name__ == "__main__":
    main()
