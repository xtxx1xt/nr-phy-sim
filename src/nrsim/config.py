"""YAML experiment configs with command-line overrides.

    nrsim run configs/awgn_ber.yaml --set stop.target_errors=50 --set seed=7

Overrides use dotted keys and YAML-parsed values, so lists and numbers work:
``--set params.modulations=[QPSK,16QAM]``.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for item in overrides or []:
        apply_override(cfg, item)
    return cfg


def apply_override(cfg: dict, item: str) -> None:
    if "=" not in item:
        raise ValueError(f"override must look like key.sub=value, got {item!r}")
    key, raw = item.split("=", 1)
    value = yaml.safe_load(raw)
    node = cfg
    parts = key.strip().split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
        if not isinstance(node, dict):
            raise ValueError(f"cannot set {key!r}: {p!r} is not a mapping")
    node[parts[-1]] = value


def dump_config(cfg: dict, path: str | Path) -> None:
    """Save the exact config a run used next to its results."""
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(copy.deepcopy(cfg), f, sort_keys=False, allow_unicode=True)
