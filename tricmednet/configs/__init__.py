"""Config loader utilities using PyYAML."""

from pathlib import Path
from typing import Any, Dict
import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_config_dir() -> Path:
    return Path(__file__).resolve().parent


def load_all_configs() -> Dict[str, Dict[str, Any]]:
    cfg_dir = get_config_dir()
    return {
        "data": load_yaml(cfg_dir / "data.yaml"),
        "model": load_yaml(cfg_dir / "model.yaml"),
        "stage0a": load_yaml(cfg_dir / "stage0a_mgssm.yaml"),
        "stage0b": load_yaml(cfg_dir / "stage0b_pcer.yaml"),
        "stage1": load_yaml(cfg_dir / "stage1_joint.yaml"),
        "stage2": load_yaml(cfg_dir / "stage2_voi.yaml"),
    }
