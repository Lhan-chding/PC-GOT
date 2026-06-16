from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"
GROUPS = {"data", "model", "trainer", "experiment"}


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping in config file {path}, got {type(data).__name__}")
    return data


def merge_dicts(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge_dicts(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def _parse_value(value: str) -> Any:
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def _set_by_path(cfg: dict[str, Any], dotted_key: str, value: Any) -> None:
    node = cfg
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def _split_overrides(args: list[str]) -> tuple[dict[str, str], dict[str, Any]]:
    groups: dict[str, str] = {}
    values: dict[str, Any] = {}
    for raw in args:
        if "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        if key in GROUPS:
            groups[key] = value
        else:
            values[key] = _parse_value(value)
    return groups, values


def load_config(args: list[str] | None = None) -> dict[str, Any]:
    """Load configs/group.yaml files and apply Hydra-style dotlist overrides."""

    args = args or []
    defaults_doc = _read_yaml(CONFIG_ROOT / "defaults.yaml")
    defaults = dict(defaults_doc.pop("defaults", {}))
    explicit_groups, value_overrides = _split_overrides(args)
    selected = {**defaults, **explicit_groups}

    cfg: dict[str, Any] = defaults_doc

    # Experiment may select a data/model group unless the CLI explicitly did so.
    exp_name = selected.get("experiment")
    if exp_name:
        exp_cfg = _read_yaml(CONFIG_ROOT / "experiment" / f"{exp_name}.yaml")
        exp_data = exp_cfg.get("experiment", {}).get("data")
        exp_model = exp_cfg.get("experiment", {}).get("model")
        if exp_data and "data" not in explicit_groups:
            selected["data"] = exp_data
        if exp_model and "model" not in explicit_groups:
            selected["model"] = exp_model

    for group in ("data", "model", "trainer", "experiment"):
        name = selected.get(group)
        if name:
            cfg = merge_dicts(cfg, _read_yaml(CONFIG_ROOT / group / f"{name}.yaml"))

    for key, value in value_overrides.items():
        _set_by_path(cfg, key, value)

    cfg.setdefault("selected", {}).update(selected)
    return cfg


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=True)
