#!/usr/bin/env bash
set -euo pipefail

python -m pcgota.tools.inspect_dataset data=maxwellbench_transformer_2d_uu
python -m pcgota.train experiment=maxwellbench_within_topology model=pcgota_mesh trainer=debug
