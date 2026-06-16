from __future__ import annotations

from pathlib import Path


def write_markdown_report(path: str | Path, metrics: dict[str, float]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = ["| metric | value |", "|---|---:|"]
    rows.extend(f"| {key} | {value:.6g} |" for key, value in sorted(metrics.items()))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
