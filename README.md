# PC-GOTA

Physics-Conditioned Geometry Operator with Test-Time Adaptation.

This repository is built so the code can be authored on Windows and cloned on an
Ubuntu GPU server for environment setup, dataset download, and A800 training.

## Ubuntu A800 Quick Start

Run these commands on the Ubuntu server after cloning this repository:

```bash
git clone <YOUR_REMOTE_URL> pc-gota
cd pc-gota

conda create -n pcgota python=3.10 -y
conda activate pcgota

# Install PyTorch for the CUDA version available on the server.
# Example for CUDA 12.1 wheels:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -e ".[dev]"

# Optional PyG. Pick the URL that matches the installed torch/CUDA pair.
python -c "import torch; print(torch.__version__)"
pip install torch-geometric
```

Smoke test without external data:

```bash
pytest -q
bash scripts/run_smoke.sh
```

Download datasets on the Ubuntu server only:

```bash
# PDEArena dense-grid data
bash scripts/download_pdearena.sh ./data/pdearena

# PDEBench. Clone the official PDEBench/PDEArena downloader first if needed.
bash scripts/download_pdebench.sh ./data/PDEBench burgers

# AirfRANS
python scripts/download_airfrans.py --root ./data/airfrans

# MaxwellBench selected subset example
bash scripts/download_maxwellbench.sh ./data/MaxwellBench "Transformer_2D_UU/**"

# RealPDEBench cylinder real split
bash scripts/download_realpdebench.sh ./data/realpdebench cylinder real
```

Inspect before training:

```bash
python -m pcgota.tools.inspect_dataset data=synthetic_burgers
python -m pcgota.tools.inspect_dataset data=airfrans_aoa
python -m pcgota.tools.validate_batch data=synthetic_burgers
```

Training examples:

```bash
python -m pcgota.tools.make_synthetic_data --out ./data/synthetic --task burgers_1d --num-samples 256
python -m pcgota.train experiment=smoke_synthetic trainer=debug
python -m pcgota.eval experiment=smoke_synthetic checkpoint=last split=test

python -m pcgota.train experiment=airfrans_aoa_extrap model=pcgota_mesh trainer=single_a800
python -m pcgota.eval experiment=airfrans_aoa_extrap checkpoint=last split=test
python -m pcgota.tta experiment=airfrans_aoa_extrap checkpoint=last split=test tta.steps=50
```

Distributed A800 example:

```bash
torchrun --nproc_per_node=4 -m pcgota.train experiment=airfrans_aoa_extrap model=pcgota_mesh trainer=ddp_a800
```

## Project Scope

The first closed loop is synthetic dense-grid training and evaluation. Dataset
adapters for PDEBench, PDEArena, AirfRANS, MaxwellBench, and RealPDEBench are
config-driven and must be inspected with `pcgota.tools.inspect_dataset` before
formal training.

Every run writes:

- resolved config
- git commit metadata when available
- environment metadata
- dataset fingerprint
- JSON metrics
- checkpoints
- prediction samples

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest -q --cov=pcgota --cov-report=term-missing
```

The local Windows authoring machine does not need to download datasets or install
CUDA packages. GPU dependencies and external datasets are intentionally handled
on the Ubuntu server.
