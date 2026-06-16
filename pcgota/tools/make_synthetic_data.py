from __future__ import annotations

import argparse
from pathlib import Path

import torch

from pcgota.data.synthetic import generate_burgers_like


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="./data/synthetic")
    parser.add_argument("--task", type=str, default="burgers_1d")
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = generate_burgers_like(args.num_samples, args.nx, (0.005, 0.05), args.seed)
    torch.save(payload, out / f"{args.task}.pt")
    print(out / f"{args.task}.pt")


if __name__ == "__main__":
    main()
