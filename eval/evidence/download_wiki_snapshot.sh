#!/usr/bin/env bash
# download_wiki_snapshot.sh — download a versioned Wikipedia dump to scratch
# Run on head node. Sets the dump_date in configs/eval/evidence_snapshot.yaml.
# Usage: bash eval/evidence/download_wiki_snapshot.sh [YYYY-MM-DD]
set -euo pipefail

SCRATCH="${SCRATCH:-/common/users/as5760/scratch/noise-hallucination}"
DUMP_DATE="${1:-$(date +%Y-%m-01)}"      # default: first of current month
DUMP_DATE_NODASH="${DUMP_DATE//-/}"       # e.g. 20260201
OUTPUT_DIR="${SCRATCH}/evidence/wiki_${DUMP_DATE}"
DUMP_URL="https://dumps.wikimedia.org/enwiki/${DUMP_DATE_NODASH}/enwiki-${DUMP_DATE_NODASH}-pages-articles.xml.bz2"

mkdir -p "${OUTPUT_DIR}"
echo "==> Downloading Wikipedia dump: ${DUMP_DATE}"
echo "    URL: ${DUMP_URL}"
echo "    Output: ${OUTPUT_DIR}"

# Download
wget -c "${DUMP_URL}" -O "${OUTPUT_DIR}/enwiki.xml.bz2" --progress=bar:force

# Compute checksum
SHA256=$(sha256sum "${OUTPUT_DIR}/enwiki.xml.bz2" | cut -d' ' -f1)
echo "    SHA256: ${SHA256}"

# Update evidence_snapshot.yaml
SNAPSHOT_CONFIG="configs/eval/evidence_snapshot.yaml"
sed -i "s/dump_date: \"YYYY-MM-DD\"/dump_date: \"${DUMP_DATE}\"/" "${SNAPSHOT_CONFIG}"
sed -i "s/sha256: \"TBD\"/sha256: \"${SHA256}\"/" "${SNAPSHOT_CONFIG}"

echo "==> Updated ${SNAPSHOT_CONFIG} with dump_date=${DUMP_DATE} and sha256=${SHA256}"
echo ""
echo "Next: index the dump with:"
echo "  python eval/evidence/index_wiki.py --dump ${OUTPUT_DIR}/enwiki.xml.bz2 --output ${OUTPUT_DIR}_index/"
