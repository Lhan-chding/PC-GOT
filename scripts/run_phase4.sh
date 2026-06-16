#!/usr/bin/env bash
set -euo pipefail

python -m pcgota.tools.inspect_dataset data=realpdebench_cylinder
python -m pcgota.train experiment=realpdebench_sim2real_cylinder trainer=debug
python -m pcgota.eval experiment=realpdebench_sim2real_cylinder checkpoint=last data.test_mode=unseen
