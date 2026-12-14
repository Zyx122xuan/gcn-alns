"""Hard protection-policy constraints for the two homogeneous ablations.

Hybrid search and all other studies retain their existing semantics. A forced
mode constrains every task, including warm starts and failed search outputs;
an incomplete active deployment must never be accepted as a passive fallback.
"""
from __future__ import annotations

from .model import Instance, Solution


def forced_protection_mode(ablation: dict | None) -> str | None:
    if not ablation or ablation.get("hybrid", True) is not False:
        return None
    mode = ablation.get("hybrid_mode", "all-active")
    if mode not in {"all-active", "all-passive"}:
        raise ValueError(f"Unknown forced protection policy: {mode}")
    return mode


def check_protection_policy(instance: Instance, solution: Solution,
                            ablation: dict | None, m_max: int) -> bool:
    mode = forced_protection_mode(ablation)
    if mode is None:
        return True
    active = mode == "all-active"
    nodes = instance.continuum.nodes
    for i in instance.workflow.tasks:
        replicas = solution.replicas(i)
        if i not in solution.mode or solution.is_active(i) != active:
            return False
        if len(set(replicas)) != len(replicas) or any(k not in nodes for k in replicas):
            return False
        if active:
            if not 2 <= len(replicas) <= m_max:
                return False
            if ablation.get("fault_domain", True):
                domains = {nodes[k].fault_domain for k in replicas}
                if len(domains) != len(replicas):
                    return False
        elif len(replicas) != 1:
            return False
    return True
