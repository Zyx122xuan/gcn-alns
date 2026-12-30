"""Helpers for active-replica placement under fault-domain isolation."""
from __future__ import annotations

from ..config import Config
from ..core.model import Instance, Solution
from .placement import PlacementLoad


def footprint(instance: Instance, sol: Solution) -> tuple[dict[int, float], dict[int, float]]:
    load = PlacementLoad(instance)
    load.reserve(sol)
    return load.cpu, load.mem


def add_active_replicas(instance: Instance, sol: Solution, tasks: set[int],
                        m: int, cfg: Config, *, finish_time=None) -> None:
    """Promote ``tasks`` to active backup with up to ``m`` total replicas.

    Extra replicas are placed on nodes in *distinct* fault domains, preferring
    reliable, high-capacity nodes, respecting remaining capacity. Tasks that
    cannot satisfy fault-domain isolation stay passive. RA alone supplies
    finish_time(task, node) to select by EFT among these same eligible nodes.
    """
    load = PlacementLoad(instance)
    load.reserve(sol)
    nodes = instance.continuum.nodes

    for i in tasks:
        primary = sol.placement.get(i, [])
        if not primary:
            continue
        domains = {nodes[k].fault_domain for k in primary}
        chosen = list(primary)
        while len(chosen) < m:
            # least-loaded reliable node in a distinct fault domain (spread replicas)
            cands = [k for k in nodes
                     if k not in chosen
                     and nodes[k].fault_domain not in domains
                     and load.fits(i, k)]
            if not cands:
                break
            # prefer fast yet uncongested nodes so the backup is a real
            # alternative (close finish time to the primary), tie-break low failure
            if finish_time is None:
                k = max(cands, key=lambda k: (nodes[k].compute / (1.0 + load.cpu[k]),
                                              -nodes[k].failure_rate))
            else:
                k = min(cands, key=lambda k: (finish_time(i, k), k))
            chosen.append(k)
            domains.add(nodes[k].fault_domain)
            load.add(i, k)
        if len(chosen) >= 2:
            sol.placement[i] = chosen
            sol.mode[i] = True
        else:
            sol.mode[i] = False  # could not isolate -> remain passive
