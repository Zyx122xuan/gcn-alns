"""SLA parameter generation (Spec sec.7).

F4 and F4.1 use a fixed resumption time in seconds. F4.2 uses the beta
rule without a floor to bound additional time to an interrupted task's
first commit. See apply_f4_sla for explicit service limits.

SLA is anchored to a unified reference schedule (HEFT-NoFT) so all algorithms
face the same deadline regardless of their own output:

    T_ref = C_base(S_HEFT)
    D     = alpha * T_ref
    W     = beta  * T_ref  (F4.2)

with (alpha, beta) per the tight/medium/loose scenarios in config.
"""
from __future__ import annotations

import math

from ..config import Config
from ..core.model import Instance
from ..core.schedule_eval import compute_schedule, require_f4_revision
from .links import get_factory


def _check_f4_limits(deadline: float, window: float) -> None:
    if not (math.isfinite(deadline) and deadline > 0 and math.isfinite(window) and window >= 0):
        raise ValueError("F4 requires a finite positive D and nonnegative W")


def reference_makespan(instance: Instance, cfg: Config) -> float:
    """T_ref = HEFT no-fault makespan on this instance."""
    from ..algorithms.heft import HEFT

    sol = HEFT(cfg).schedule(instance)
    if cfg.get("recovery.model") == "f4":
        from ..core.recovery_ct import valid_structure
        from ..core.schedule_eval import check_resource_feasibility
        if not valid_structure(instance, sol, cfg) or not check_resource_feasibility(instance, sol):
            raise ValueError("F4 reference HEFT could not construct a capacity-feasible placement")
    factory = get_factory(instance, cfg)
    sched = compute_schedule(instance, sol, factory, cfg)
    return sched.cmax


def generate_sla(instance: Instance, cfg: Config, scenario: str = "medium") -> tuple[float, float, float]:
    """Return (T_ref, D, W) for the given SLA scenario."""
    f4 = cfg.get("recovery.model") == "f4"
    if f4:
        if cfg.get("sla.mode") != "reference":
            raise ValueError("Use apply_f4_sla for explicit F4 limits")
        if scenario not in cfg["sla"]["scenarios"]:
            raise ValueError(f"Unknown F4 service tier: {scenario}")
    t_ref = reference_makespan(instance, cfg)
    sc = cfg["sla"]["scenarios"][scenario]
    deadline = sc["alpha"] * t_ref
    if f4:
        window = t_ref * sc["beta"] if cfg.get("f4.revision") == "4.2" else sc["resume_s"]
        _check_f4_limits(deadline, window)
        return t_ref, deadline, window
    recovery_window = sc["beta"] * t_ref
    if cfg.get("sla.r_floor") is not None:
        recovery_window = max(float(cfg.get("sla.r_floor")), recovery_window)
    return t_ref, deadline, recovery_window


def apply_f4_sla(inst: Instance, cfg: Config) -> None:
    """Set the same deadline and recovery limit for every candidate method."""
    if cfg.get("recovery.model") != "f4" or "f4" not in inst.meta:
        raise ValueError("F4 service levels require F4 inputs")
    require_f4_revision(inst, cfg)
    task_delay = cfg.get("f4.revision") == "4.2"
    meta = inst.meta["f4"]
    mode = cfg.get("sla.mode")
    tier = inst.meta.get("sla_scenario", "medium")
    info = {"mode": mode}
    if mode == "reference":
        t, d, w = generate_sla(inst, cfg, tier)
        sc = cfg["sla"]["scenarios"][tier]
        info.update(t_ref=t, alpha=sc["alpha"], tier=tier)
        if task_delay:
            info["beta"] = sc["beta"]
    elif mode == "explicit":
        if task_delay and "resume_s" in meta.get("sla", {}):
            raise ValueError("F4.2 explicit W is a task delay. A snapshot with resume_s "
                             "requires reference mode or a fresh input with explicit D and W.")
        d, w = inst.deadline, inst.recovery_window
        _check_f4_limits(d, w)
    else:
        raise ValueError(f"Unknown F4 SLA mode: {mode}")
    if "original_sla" not in meta:
        meta["original_sla"] = {k: inst.meta[k] for k in ("t_ref", "alpha", "beta", "r_floor")
                                if k in inst.meta}
        meta["original_sla"].update(deadline=inst.deadline, recovery_window=inst.recovery_window)
    for key in ("t_ref", "alpha", "beta", "r_floor"):
        inst.meta.pop(key, None)
    if mode == "reference":
        inst.meta.update(t_ref=t, alpha=sc["alpha"], sla_scenario=tier)
        if task_delay:
            inst.meta["beta"] = sc["beta"]
    inst.deadline, inst.recovery_window = d, w
    info["deadline_s"] = d
    info["task_delay_s" if task_delay else "resume_s"] = w
    meta["sla"] = info
