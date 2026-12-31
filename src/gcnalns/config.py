"""Configuration loading and access helpers.

All experiment parameters live in ``config/default.yaml``. This module loads
that file (or a user-supplied override) into a plain nested dict and exposes a
small helper for dotted-key access so downstream code never hard-codes
parameters.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# Repository root = three levels up from this file (src/gcnalns/config.py).
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"
FROZEN_CONFIG_PATH = REPO_ROOT / "config" / "frozen" / "rc_alns_v1.yaml"
# These revisions share host-aware reads, edge commits and static load scoring.
F4_HOST_REVISIONS = ("4.1", "4.2")


def _coerce_inf(obj: Any) -> Any:
    """Recursively convert YAML ``.inf`` sentinels into ``math.inf`` floats."""
    if isinstance(obj, dict):
        return {k: _coerce_inf(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_coerce_inf(v) for v in obj]
    if isinstance(obj, str) and obj.strip().lower() in {".inf", "inf", "+inf"}:
        return math.inf
    return obj


class Config:
    """Lightweight wrapper around the configuration dictionary."""

    def __init__(self, data: dict[str, Any]):
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, dotted: str, default: Any = None) -> Any:
        """Access nested values with a dotted path, e.g. ``"alns.max_iter"``."""
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def data(self) -> dict[str, Any]:
        return self._data


@lru_cache(maxsize=8)
def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Load configuration from YAML (cached by path)."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config(_coerce_inf(raw))


def load_f3_config() -> Config:
    """Fresh development profile for V3, V2.2, RA-MOMA and BA-HEFT.

    The v2 file carries both search phases. Keep the historical inputs,
    parameters and price levels intact, and opt in to all three model changes.
    Pass this config to both the instance loader and the solver.
    """
    from copy import deepcopy

    cfg = deepcopy(load_config(REPO_ROOT / "config/dev/rc_alns_v2.yaml"))
    cfg.data["v2"].update(pool=True, guide=True, lite=True, k=5, objective_feedback=True)
    cfg.data["recovery"]["model"] = "f3"
    cfg.data["resources"] = {"utilization": "separate"}
    cfg.data["cost"]["communication_billing"] = "selected_source"
    return cfg


def load_f4_config() -> Config:
    """Isolated F4 development profile. Timings and tariffs are scenario inputs."""
    from .core.f4_io import io_defaults
    from .data.f4_inputs import input_defaults

    cfg = load_f3_config()
    cfg.data["recovery"]["model"] = "f4"
    cfg.data["cost"].update(communication_billing="durable", reserve_cost_coef=0.,
                            recovery_cost_weight=0.)
    cfg.data["f4"] = {"inputs": input_defaults(), "io": io_defaults()}
    # These illustrative service tiers are not fitted to a solver or an experiment.
    # Explicit mode takes D and W in seconds from a user-supplied instance.
    cfg.data["sla"] = {"mode": "reference", "scenarios": {
        "tight": {"alpha": 1.75, "resume_s": 5.},
        "medium": {"alpha": 2., "resume_s": 15.},
        "loose": {"alpha": 3., "resume_s": 45.},
    }}
    return cfg


def load_f41_config() -> Config:
    """F4.1 uses the F4 recovery clock, with host-aware I/O and load scoring."""
    from .core.f4_io import io41_defaults

    cfg = load_f4_config()
    cfg["f4"].update(revision="4.1", io=io41_defaults(), recovery_load_weight=1.)
    return cfg


def load_f42_config() -> Config:
    """F4.2 bounds the extra delay of an interrupted task's first commit."""
    cfg = load_f41_config()
    cfg["f4"].update(revision="4.2", external_retry="request")
    # Provisional fractions of the same single-copy HEFT reference used for D.
    # There is no historical minimum delay floor.
    cfg.data["sla"] = {"mode": "reference", "scenarios": {
        "tight": {"alpha": 1.75, "beta": .35},
        "medium": {"alpha": 2., "beta": .60},
        "loose": {"alpha": 3., "beta": 1.50},
    }}
    return cfg


def load_f43_config() -> Config:
    """F4.3 keeps F4.2 clocks and tariffs, retrying one external file."""
    cfg = load_f42_config()
    cfg["f4"]["external_retry"] = "file"
    return cfg


def external_retry(cfg: Config) -> str:
    """Older profiles omit the setting and always retry the whole request."""
    policy = cfg.get("f4.external_retry", "request")
    if policy not in ("request", "file") or (
            policy == "file" and cfg.get("f4.revision") != "4.2"):
        raise ValueError(f"Invalid f4.external_retry for this revision: {policy!r}")
    return policy


def load_real_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Resolve real_v1 order and resource mapping without mutating synthetic defaults."""
    from copy import deepcopy
    data = deepcopy(load_config(path).data)
    data["schedule"] = dict(data["real_v1"]["schedule"])
    data["layering"].update(data["real_v1"]["mapping"])
    return Config(data)
