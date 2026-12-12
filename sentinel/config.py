"""Load settings from config.yaml."""
from __future__ import annotations
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"

DEFENSE_NAMES = ["hardened_prompt", "input_filter", "data_separation", "output_filter", "access_control"]


def load_config(path: str | Path | None = None) -> dict:
    """Read config.yaml and return it as a dictionary."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(ROOT)
    return cfg


def resolve(cfg: dict, relative: str) -> Path:
    """Turn a path from the config into a full path inside the project folder."""
    p = Path(relative)
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def with_defenses(cfg: dict, defenses: dict[str, bool]) -> dict:
    """Return a copy of the config with a different set of defenses switched on."""
    new = copy.deepcopy(cfg)
    new["defenses"] = {name: bool(defenses.get(name, False)) for name in DEFENSE_NAMES}
    return new


def all_defenses(on: bool) -> dict[str, bool]:
    return {name: on for name in DEFENSE_NAMES}
