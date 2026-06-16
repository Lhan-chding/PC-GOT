from pathlib import Path
import argparse

import airfrans as af


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="./data/airfrans")
    parser.add_argument("--openfoam", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    af.dataset.download(
        root=str(root),
        file_name="Dataset",
        unzip=True,
        OpenFOAM=bool(args.openfoam),
    )


if __name__ == "__main__":
    main()
