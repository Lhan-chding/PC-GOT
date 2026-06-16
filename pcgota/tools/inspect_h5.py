from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import h5py


def inspect(path: str | Path) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}
    with h5py.File(path, "r") as h5:
        def visitor(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                shapes[name] = tuple(obj.shape)

        h5.visititems(visitor)
    return shapes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    for key, shape in inspect(args.path).items():
        print(f"{key}: {shape}")


if __name__ == "__main__":
    main()
