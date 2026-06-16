from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def tree_fingerprint(root: str | Path, patterns: tuple[str, ...] = ("*.h5", "*.npz", "*.pt")) -> str:
    root = Path(root)
    digest = hashlib.sha256()
    if not root.exists():
        return "missing"
    for pattern in patterns:
        for path in sorted(root.rglob(pattern)):
            digest.update(str(path.relative_to(root)).encode("utf-8"))
            digest.update(str(path.stat().st_size).encode("utf-8"))
    return digest.hexdigest()
