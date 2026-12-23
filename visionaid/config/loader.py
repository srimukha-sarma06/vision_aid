"""YAML configuration with deep-merge overrides and dotted-key access."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Optional, Union

import yaml

DEFAULT_PATH = Path(__file__).with_name("default.yaml")
_MISSING = object()


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Config:
    def __init__(self, data: dict):
        self.data = data

    def get(self, dotted: str, default=_MISSING):
        node = self.data
        for part in dotted.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif default is _MISSING:
                raise KeyError(f"missing config key: {dotted}")
            else:
                return default
        return node

    def section(self, dotted: str) -> dict:
        return self.get(dotted)

    def enabled(self, module: str) -> bool:
        return bool(self.get(f"modules.{module}", False))

    def with_overrides(self, overrides: dict) -> "Config":
        return Config(_merge(self.data, overrides))

    # derived values -----------------------------------------------------
    def danger_distance(self, speed: Optional[float] = None) -> float:
        v = self.get("body.walk_speed_max") if speed is None else speed
        t = self.get("view.t_latency") + self.get("view.t_react")
        return v * t + v * v / (2 * self.get("view.decel")) + self.get("view.margin")

    def caution_distance(self, speed: Optional[float] = None) -> float:
        v = self.get("body.walk_speed_max") if speed is None else speed
        return self.danger_distance(v) + v * self.get("view.caution_extra_s")


def load_config(path: Optional[Union[str, Path]] = None, overrides: Optional[dict] = None) -> Config:
    with open(DEFAULT_PATH) as f:
        data = yaml.safe_load(f)
    if path:
        with open(path) as f:
            data = _merge(data, yaml.safe_load(f) or {})
    if overrides:
        data = _merge(data, overrides)
    return Config(data)
