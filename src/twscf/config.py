"""Load config.yaml and resolve data paths."""
from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load(path: str | Path | None = None) -> dict:
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    root = Path(cfg["paths"]["data_root"]).expanduser()
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    cfg["paths"]["data_root"] = root
    for key in ("raw", "processed", "inventory"):
        p = root / cfg["paths"][key]
        p.mkdir(parents=True, exist_ok=True)
        cfg["paths"][key] = p
    return cfg
