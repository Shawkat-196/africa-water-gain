"""Data folders, read from config.yaml at the top of the repository."""
from __future__ import annotations

import os
from pathlib import Path

from twscf import config as _config

cfg = _config.load(os.environ.get("TWSCF_CONFIG"))   # another settings file can be given, e.g. for a check run
DATA_ROOT = Path(cfg["paths"]["data_root"])
RAW = Path(cfg["paths"]["raw"])
PROC = Path(cfg["paths"]["processed"])
INV = Path(cfg["paths"]["inventory"])
# figures and tables; set TWSCF_FIG to write them somewhere else (used by the reproduction check)
FIG = Path(os.environ.get("TWSCF_FIG", INV / "figures"))
FIG.mkdir(parents=True, exist_ok=True)
