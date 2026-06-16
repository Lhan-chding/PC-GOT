#!/usr/bin/env bash
set -euo pipefail

python -m pcgota.tools.inspect_dataset data=airfrans_aoa
python -m pcgota.train experiment=airfrans_aoa_extrap model=meshgraphnet_baseline trainer=debug
python -m pcgota.train experiment=airfrans_aoa_extrap model=pcgota_mesh trainer=debug
