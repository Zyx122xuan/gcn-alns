"""Group reduction on active pairs. These proposals still require verification."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..config import Config
from ..core.model import Instance, Solution
from ..core.schedule_eval import exec_time
from .base import topo_node_order

POLICIES = ("cheap", "fast", "random")


def reduce_group(instance: Instance, sol: Solution, cfg: Config,
                 tasks: Iterable[int] | None = None, *, policy: str = "cheap",
                 rng: np.random.Generator | None = None) -> Solution:
    """Keep one existing copy per selected pair, including the second if preferred.

    A missing group selects every pair. Deterministic ties keep the first copy.
    Prices here are for computation alone. Bill the new schedule after verification.
    """
    if policy not in POLICIES or (policy == "random" and rng is None):
        raise ValueError("Expected cheap, fast, or random with a generator")
    if tasks is None:
        tasks = (i for i, hosts in sol.placement.items() if len(hosts) == 2)
    trial = sol.clone()
    trial.meta.clear()
    nodes = instance.continuum.nodes
    for i in tasks:
        hosts = trial.placement[i]
        if len(hosts) != 2:
            raise ValueError(f"Expected a distinct two-copy task, got {i}")
        if policy == "random":
            keep = hosts[int(rng.integers(2))]
        elif policy == "fast":
            keep = min(hosts, key=lambda k: exec_time(instance, i, k))
        else:
            keep = min(hosts, key=lambda k: nodes[k].cost_coef * exec_time(instance, i, k))
        trial.placement[i] = [keep]
        trial.mode[i] = False
    trial.order = topo_node_order(instance, trial, cfg)
    return trial
