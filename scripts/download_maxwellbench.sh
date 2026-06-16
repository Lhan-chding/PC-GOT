#!/usr/bin/env bash
set -euo pipefail

ROOT=${1:-./data/MaxwellBench}
INCLUDE=${2:-}
mkdir -p "$ROOT"

if [ -n "$INCLUDE" ]; then
  huggingface-cli download \
    zz-zhang-ucb/MaxwellBench \
    --repo-type dataset \
    --local-dir "$ROOT" \
    --local-dir-use-symlinks False \
    --include "$INCLUDE"
else
  huggingface-cli download \
    zz-zhang-ucb/MaxwellBench \
    --repo-type dataset \
    --local-dir "$ROOT" \
    --local-dir-use-symlinks False
fi
