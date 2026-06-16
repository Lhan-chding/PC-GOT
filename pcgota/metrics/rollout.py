from __future__ import annotations


def error_growth_rate(errors: list[float]) -> float:
    if len(errors) < 2:
        return 0.0
    return (errors[-1] - errors[0]) / max(1, len(errors) - 1)
