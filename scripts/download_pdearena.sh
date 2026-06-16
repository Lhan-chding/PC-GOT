#!/usr/bin/env bash
set -euo pipefail

ROOT=${1:-./data/pdearena}
mkdir -p "$ROOT"
cd "$ROOT"

git lfs install

[ -d NavierStokes-2D ] || git clone https://huggingface.co/datasets/pdearena/NavierStokes-2D
[ -d ShallowWater-2D ] || git clone https://huggingface.co/datasets/pdearena/ShallowWater-2D
[ -d Kuramoto-Sivashinsky-1D ] || git clone https://huggingface.co/datasets/pdearena/Kuramoto-Sivashinsky-1D

# Optional large 3D Maxwell data:
# [ -d Maxwell-3D ] || git clone https://huggingface.co/datasets/pdearena/Maxwell-3D
