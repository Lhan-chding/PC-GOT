from __future__ import annotations

import time
from contextlib import contextmanager
from collections.abc import Iterator


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    payload = {"seconds": 0.0}
    start = time.perf_counter()
    try:
        yield payload
    finally:
        payload["seconds"] = time.perf_counter() - start
