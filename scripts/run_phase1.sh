#!/usr/bin/env bash
set -euo pipefail

python -m pcgota.tools.inspect_dataset data=pdebench_burgers
python -m pcgota.train experiment=pdebench_burgers_param_ood model=fno_baseline trainer=debug
python -m pcgota.train experiment=pdebench_burgers_param_ood model=pcgota_lite trainer=debug
