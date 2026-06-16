from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


FIELDS = [
    "experiment",
    "model",
    "seed",
    "split",
    "test_mode",
    "rel_l2_mean",
    "rel_l2_std",
    "mae",
    "rmse",
    "physics_residual",
    "boundary_error",
    "inference_ms",
    "peak_gpu_mem_gb",
    "params_million",
]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def collect_runs(root: Path) -> list[dict[str, Any]]:
    rows = []
    for metrics_path in sorted(root.glob("*/metrics/*.json")):
        if metrics_path.name not in {"test.json", "val.json", "tta.json"}:
            continue
        run_dir = metrics_path.parents[1]
        metrics = _load_json(metrics_path)
        config_path = run_dir / "config.yaml"
        experiment = run_dir.name
        model = "unknown"
        seed = ""
        if config_path.exists():
            import yaml

            cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            experiment = cfg.get("experiment", {}).get("name", experiment)
            model = cfg.get("model", {}).get("name", model)
            seed = cfg.get("seed", "")
        row = {field: "" for field in FIELDS}
        row.update(
            {
                "experiment": experiment,
                "model": model,
                "seed": seed,
                "split": metrics_path.stem,
                "test_mode": metrics.get("test_mode", ""),
            }
        )
        for key in FIELDS:
            if key in metrics:
                row[key] = metrics[key]
        rows.append(row)
    return rows


def write_outputs(rows: list[dict[str, Any]], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    md_lines = ["| " + " | ".join(FIELDS) + " |", "| " + " | ".join(["---"] * len(FIELDS)) + " |"]
    for row in rows:
        md_lines.append("| " + " | ".join(str(row.get(field, "")) for field in FIELDS) + " |")
    (out / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    latex = ["\\begin{tabular}{" + "l" * len(FIELDS) + "}", " & ".join(FIELDS) + " \\\\", "\\hline"]
    for row in rows:
        latex.append(" & ".join(str(row.get(field, "")) for field in FIELDS) + " \\\\")
    latex.append("\\end{tabular}\n")
    (out / "summary_latex.tex").write_text("\n".join(latex), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=str, default="./runs")
    parser.add_argument("--out", type=str, default="./results")
    args = parser.parse_args()
    rows = collect_runs(Path(args.runs))
    write_outputs(rows, Path(args.out))
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
