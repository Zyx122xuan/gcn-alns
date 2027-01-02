"""Task X execution checks on fixed F4.3 deployments (PREREG_ZH.md §1).

The caller supplies the original instance, never the planner's tightened
limits. Each call starts with a fresh copy. No planning or input rebuilding
takes place here.
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

from gcnalns.algorithms.base import topo_node_order
from gcnalns.core.dag import schedule_order
from gcnalns.core.recovery_f4 import EPS, verify_f4
from gcnalns.data.links import get_factory


SLOWDOWN = (1.05, 1.10, 1.20)
BANDWIDTH = (.8, .5)
DELAYS = ("delta_detect", "delta_replan", "delta_switch", "delta_sync", "delta_link_rec")
_DRAWS = tuple((s, b, d)
               for s, bands in enumerate((len(SLOWDOWN), 1, 1, 1, len(BANDWIDTH), 1))
               for b in range(bands)
               for d in range(10 if s in (1, 2, 3) else 1))


def draws():
    """All 36 (scenario, multiplier index, draw index) keys in registration order."""
    return list(_DRAWS)


def sample_indices(N):
    """Index the globally sorted successful deployment-draw records. Keep RNG order."""
    if type(N) is not int or N < 0:
        raise ValueError("Expected a nonnegative record count")
    return np.random.default_rng(20270104).choice(N, size=min(500, N), replace=False).tolist()


def _perturb(inst, cfg, i, s, b, d):
    """Modify an execution copy only. All replicas and retries use its Task objects."""
    if any(type(x) is not int for x in (i, s, b, d)) or i < 0 or (s, b, d) not in _DRAWS:
        raise ValueError(f"Invalid case or draw {(i, s, b, d)}")
    if s == 0:
        for task in inst.workflow.tasks.values():
            task.workload *= SLOWDOWN[b]
    elif s in (1, 2, 3):
        ids = sorted(inst.workflow.tasks)
        rng = np.random.default_rng([20270102, i, s, d])
        if s == 3:
            factors = np.exp(.2 * rng.standard_normal(len(ids)) - .02)
        else:
            lo, hi = (.9, 1.1) if s == 1 else (.8, 1.2)
            factors = rng.uniform(lo, hi, size=len(ids))
        for key, factor in zip(ids, factors.tolist(), strict=True):
            inst.workflow.tasks[key].workload *= factor
    elif s == 4:
        for link in cfg["links"]["table"].values():
            link["bw"] *= BANDWIDTH[b]
    else:
        for name in DELAYS:
            cfg["recovery"][name] *= 2


def _frozen_order(inst, cfg):
    tasks = inst.workflow.tasks
    return [(k, tasks[k].ranku, tasks[k].criticality) for k in schedule_order(inst.workflow, cfg)]


def _check(inst, cfg, sol, draw, slow):
    if cfg.get("f4.revision") != "4.2" or cfg.get("f4.external_retry") != "file":
        raise ValueError("Task X execution requires the F4.3 file retry policy")
    if inst.meta.get("role") in ("f43dry", "f43formal"):
        sla = inst.meta["f4"]["sla"]
        if (inst.deadline, inst.recovery_window) != (sla["deadline_s"], sla["task_delay_s"]):
            raise ValueError("Execution requires the original W deadline and recovery window")
    x, c = deepcopy((inst, cfg))
    plan = sol.clone()
    order = _frozen_order(x, c)
    queues = topo_node_order(x, plan, c)
    if plan.order and plan.order != queues:
        raise ValueError("Deployment queues disagree with the original priority order")
    if draw is not None:
        _perturb(x, c, *draw)
    if _frozen_order(x, c) != order or topo_node_order(x, plan, c) != queues:
        raise ValueError("Perturbation changed the frozen task order or worker queues")

    # Both engines rebuild the nominal routes, fault set and full two-sided
    # event grid. No status-only screening, including on nominal deadline misses.
    result = verify_f4(x, plan, get_factory(x, c), c, fast=not slow, feasibility_only=False)
    if (result.screened or not result.events or result.external_retry != "file"
            or len(result.per_fault) != result.n_faults
            or len(result.per_fault_cmax) != result.n_faults
            or not math.isfinite(result.c_base)
            or result.c_worst != max(result.c_base, max(result.per_fault_cmax.values()))
            or result.r_max != max(result.per_fault.values())):
        raise ValueError("Invalid deployment or incomplete F4.3 report")
    d_exceeded = result.c_worst > inst.deadline + EPS
    w_exceeded = result.r_max > inst.recovery_window + EPS
    guaranteed = not (d_exceeded or w_exceeded)
    if result.feasible != guaranteed:
        raise ValueError("F4.3 verdict and D/W peaks disagree")
    return dict(c_base=result.c_base, c_worst=result.c_worst, r_max=result.r_max,
                normal=result.c_base <= inst.deadline + EPS, guaranteed=guaranteed,
                overrun=max(0., result.c_worst / inst.deadline - 1.),
                d_exceeded=d_exceeded, w_exceeded=w_exceeded,
                faults=result.n_faults, events=result.events)


def unit(inst, cfg, sol, *, slow=False):
    """Unperturbed execution, with the same metrics and original SLA as replay."""
    return _check(inst, cfg, sol, None, slow)


def replay(inst, cfg, sol, i, s, b, d, *, slow=False):
    """Check one registered draw. i is the zero-based case position in lock.json."""
    return dict(s=s, b=b, d=d, **_check(inst, cfg, sol, (i, s, b, d), slow))
