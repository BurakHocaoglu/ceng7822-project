from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs"


def load_yaml(rel: str) -> dict:
    with open(CONFIGS / rel) as f:
        return yaml.safe_load(f) or {}


def seeds() -> dict:
    return load_yaml("seeds.yaml")


def env_cfg(name: str) -> dict:
    return load_yaml(f"env/{name}.yaml")


def algo_cfg(name: str) -> dict:
    return load_yaml(f"algo/{name}.yaml")


def ppo_cfg(overrides: dict | None = None) -> dict:
    cfg = load_yaml("ppo.yaml")
    cfg.update(overrides or {})
    return cfg
