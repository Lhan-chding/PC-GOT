#!/usr/bin/env bash
set -euo pipefail

ROOT=${1:-./data/PDEBench}
LIMIT=${2:-ns_incom}
mkdir -p "$ROOT"

export DATAVERSE_URL=https://darus.uni-stuttgart.de

if [ -f scripts/download_pdebenchdata.py ]; then
  python scripts/download_pdebenchdata.py --outdir "$ROOT" --limit "$LIMIT"
else
  echo "download_pdebenchdata.py not found. Clone PDEArena or PDEBench and run their official downloader."
  echo "Official data page: https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/darus-2986"
  exit 2
fi
