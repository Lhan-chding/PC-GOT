#!/usr/bin/env bash
set -euo pipefail

ROOT=${1:-./data/realpdebench}
SCENARIO=${2:-cylinder}
TYPE=${3:-real}

mkdir -p "$ROOT"
export HF_HUB_DISABLE_XET=1

realpdebench download \
  --dataset-root "$ROOT" \
  --scenario "$SCENARIO" \
  --what metadata

realpdebench download \
  --dataset-root "$ROOT" \
  --scenario "$SCENARIO" \
  --what hf_dataset \
  --dataset-type "$TYPE"
