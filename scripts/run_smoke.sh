#!/usr/bin/env bash
set -euo pipefail

pytest -q
python -m pcgota.tools.make_synthetic_data --out ./data/synthetic --task burgers_1d --num-samples 64
python -m pcgota.train experiment=smoke_synthetic trainer=debug trainer.max_steps=20
python -m pcgota.eval experiment=smoke_synthetic checkpoint=last split=test
