#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="${1:-${REPO_ROOT}/data/gsfm}"
RAW_DIR="${OUTPUT_DIR}/raw"
CLIENT_DIR="${OUTPUT_DIR}/clients"
FEDGFM_PYTHON="${FEDGFM_PYTHON:-python3}"

VCF_URL="https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/release/20190312_biallelic_SNV_and_INDEL/ALL.chr1.shapeit2_integrated_snvindels_v2a_27022019.GRCh38.phased.vcf.gz"
VCF_INDEX_URL="${VCF_URL}.tbi"
REFERENCE_URL="https://ftp.ensembl.org/pub/release-113/fasta/homo_sapiens/dna/Homo_sapiens.GRCh38.dna.chromosome.1.fa.gz"
PANEL_URL="https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.panel"

REFERENCE_GZ="${RAW_DIR}/Homo_sapiens.GRCh38.dna.chromosome.1.fa.gz"
REFERENCE_FA="${RAW_DIR}/GRCh38.chromosome.1.ensembl.fa"
REMOTE_INDEX="${RAW_DIR}/ALL.chr1.shapeit2_integrated_snvindels_v2a_27022019.GRCh38.phased.vcf.gz.tbi"
REGIONAL_VCF="${RAW_DIR}/1kGP.phase3.GRCh38.1.10000000_10250000.phased.snps_indels.v2a.vcf.gz"
PANEL_FILE="${RAW_DIR}/integrated_call_samples_v3.20130502.ALL.panel"

mkdir -p "${RAW_DIR}" "${CLIENT_DIR}"
command -v curl >/dev/null
command -v bcftools >/dev/null
command -v tabix >/dev/null

download_if_missing() {
  local url="$1"
  local destination="$2"
  if [[ "${FEDGFM_FORCE:-0}" == "1" || ! -s "${destination}" ]]; then
    curl --fail --location --retry 3 "${url}" --output "${destination}"
  fi
}

download_if_missing "${REFERENCE_URL}" "${REFERENCE_GZ}"
download_if_missing "${PANEL_URL}" "${PANEL_FILE}"
download_if_missing "${VCF_INDEX_URL}" "${REMOTE_INDEX}"

if [[ "${FEDGFM_FORCE:-0}" == "1" || ! -s "${REFERENCE_FA}" ]]; then
  gzip -dc "${REFERENCE_GZ}" > "${REFERENCE_FA}"
fi

"${FEDGFM_PYTHON}" - "${REFERENCE_FA}" <<'PY'
from pathlib import Path
import sys

fasta = Path(sys.argv[1])
with fasta.open("rb") as source:
    header = source.readline()
    name = header[1:].split(None, 1)[0].decode("ascii")
    offset = source.tell()
    first = source.readline()
    line_bases = len(first.rstrip(b"\r\n"))
    line_width = len(first)
    length = line_bases
    for line in source:
        if line.startswith(b">"):
            raise ValueError("The chromosome-specific FASTA unexpectedly contains multiple records.")
        length += len(line.rstrip(b"\r\n"))
Path(str(fasta) + ".fai").write_text(
    f"{name}\t{length}\t{offset}\t{line_bases}\t{line_width}\n",
    encoding="ascii",
)
PY

if [[ "${FEDGFM_FORCE:-0}" == "1" || ! -s "${REGIONAL_VCF}" ]]; then
  bcftools view \
    --regions 1:10000001-10250000 \
    --types snps,indels \
    --output-type u \
    "${VCF_URL}" \
  | bcftools norm \
      --fasta-ref "${REFERENCE_FA}" \
      --multiallelics -any \
      --output-type z \
      --output "${REGIONAL_VCF}"

  # The upstream header declares AC/SVLEN as Number=1 although these fields
  # are allele-specific. Repair metadata after biallelic normalization so
  # downstream htslib readers do not emit avoidable sanity warnings.
  HEADER_TMP="$(mktemp)"
  VCF_TMP="${REGIONAL_VCF}.reheader.tmp.gz"
  bcftools view --header-only "${REGIONAL_VCF}" 2>/dev/null \
    | sed \
        -e 's/##INFO=<ID=AC,Number=1,/##INFO=<ID=AC,Number=A,/' \
        -e 's/##INFO=<ID=SVLEN,Number=1,/##INFO=<ID=SVLEN,Number=A,/' \
    > "${HEADER_TMP}"
  bcftools reheader --header "${HEADER_TMP}" --output "${VCF_TMP}" "${REGIONAL_VCF}"
  mv "${VCF_TMP}" "${REGIONAL_VCF}"
  rm -f "${HEADER_TMP}"
fi

tabix --force --preset vcf "${REGIONAL_VCF}"
bcftools index --stats "${REGIONAL_VCF}"

PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" \
"${FEDGFM_PYTHON}" "${REPO_ROOT}/scripts/prepare_data.py" partition-gsfm \
  --vcf "${REGIONAL_VCF}" \
  --reference "${REFERENCE_FA}" \
  --panel "${PANEL_FILE}" \
  --output-dir "${CLIENT_DIR}"

"${FEDGFM_PYTHON}" - "${CLIENT_DIR}/client_manifest.json" "${REGIONAL_VCF}" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert manifest["assembly"] == "GRCh38"
assert (manifest["start"], manifest["end"]) == (10_000_000, 10_250_000)
assert (manifest["window_size"], manifest["stride"]) == (10_000, 5_000)
assert manifest["panel_samples"] == 2504
assert manifest["panel_samples_present_in_vcf"] == 2503
missing = [sample for values in manifest["missing_panel_samples"].values() for sample in values]
assert missing == ["NA18498"]
assert all(client["windows_per_haplotype"] == 49 for client in manifest["clients"].values())
record_count = int(subprocess.check_output(["bcftools", "index", "--nrecords", sys.argv[2]], text=True))
assert record_count == 6568
print("Validated: GRCh38, 6,568 variants, 2,503 panel samples, 49 fixed 10-kb windows per haplotype.")
PY

echo "GSFM data preparation complete: ${OUTPUT_DIR}"
