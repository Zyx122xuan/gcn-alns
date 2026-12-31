"""Check the fast F4.2 or F4.3 verifier against the full reference on one deployment.

Supply a local development instance JSON. The normal F4.2 loader resolves
the measured resource window and the original DAX when applicable. Output
goes to stdout only. No search, fallback data, or experiment runs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from ..algorithms.ba_heft import ba_heft
from ..algorithms.base import topo_node_order
from ..config import load_f42_config, load_f43_config
from ..core.dag import schedule_order
from ..core.fault_set import build_fault_set
from ..core.recovery_f4 import EPS, FastReplay, fault_peaks, verify_f4
from ..core.schedule_eval import compute_schedule
from ..data.instance_builder import load_instance
from ..data.links import get_factory
from ..utils.provenance import content_hash, file_hash, json_safe


def fixed_placement(inst, cfg, plan):
    """Partial is a test fixture: remove every second optional replica."""
    if plan not in ("full", "none", "partial"):
        raise ValueError(f"Unknown F4.2 test plan {plan}")
    sol = ba_heft(inst, cfg, backup=plan != "none")
    if plan == "partial":
        for i in schedule_order(inst.workflow, cfg)[1::2]:
            sol.placement[i] = sol.placement[i][:1]
            sol.mode[i] = False
        sol.order = topo_node_order(inst, sol, cfg)
    return sol


def check_plan(inst, sol, cfg, *, details=False):
    """Compare the exact peaks per object and all full-report diagnostics.

    EPS belongs only to the frozen SLA predicate. Numeric equality between
    implementations is strict, including for values close to a limit.
    """
    if cfg.get("f4.revision") != "4.2":
        raise ValueError("F4.2 required")
    fac = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, fac, cfg)
    faults = build_fault_set(inst, sol, base)
    labels = {f.label() for f in faults}
    if not labels or len(labels) != len(faults):
        raise ValueError("Expected a nonempty set of unique fault objects")

    def same(field, reference, actual):
        if reference != actual:
            raise AssertionError(f"{inst.iid} {field}: reference={reference!r}, fast={actual!r}")

    cpu = time.process_time()
    ref = verify_f4(inst, sol, fac, cfg, fast=False)
    slow_s = time.process_time() - cpu
    cpu = time.process_time()
    fast = verify_f4(inst, sol, fac, cfg, fast=True)
    fast_s = time.process_time() - cpu
    for name, result in (("reference", ref), ("fast", fast)):
        for attr in ("per_fault_cmax", "per_fault"):
            got = set(getattr(result, attr))
            if got != labels:
                raise AssertionError(f"{name} {attr} missing={labels-got!r}, extra={got-labels!r}")

    def values(result, label):
        end, delay = result.per_fault_cmax[label], result.per_fault[label]
        return (end, delay, end <= inst.deadline + EPS and delay <= inst.recovery_window + EPS)

    # Exercise the one-sided grid even for objects that would be skipped
    # after the first failure. This is independent of the live early exit.
    reduced = FastReplay(inst, sol, base, cfg)
    rows = {}
    for f in faults:
        label = f.label()
        expected = values(ref, label)
        same(label, expected, values(fast, label))
        same("right endpoints " + label, expected[:2], fault_peaks(reduced, f))
        rows[label] = expected
    for attr in ("feasible", "c_base", "c_worst", "r_max", "r_eff", "margin",
                 "worst_resumption", "worst_result_wait", "worst_delay", "avg_recovery",
                 "n_faults", "events", "by_kind", "witnesses"):
        same(attr, getattr(ref, attr), getattr(fast, attr))
    expected_ok = base.cmax <= inst.deadline + EPS and all(row[2] for row in rows.values())
    same("feasibility from nominal and all objects", expected_ok, fast.feasible)

    # Compare the early-exit path to the complete two-sided reference.
    screen = verify_f4(inst, sol, fac, cfg, fast=True, feasibility_only=True)
    same("feasibility_only", ref.feasible, screen.feasible)
    if screen.feasible:
        # A passing screen visits every object. Only the two constrained
        # peaks are meaningful on its reduced event grid.
        for attr in ("c_worst", "r_max", "per_fault_cmax", "per_fault"):
            same("screen." + attr, getattr(ref, attr), getattr(screen, attr))
    report = dict(
        model="f4.3" if ref.external_retry == "file" else "f4.2", external_retry=ref.external_retry,
        iid=inst.iid, tasks=inst.workflow.num_tasks, nodes=inst.continuum.num_nodes,
        protected_tasks=sum(sol.mode.values()), placement_sha256=content_hash(sol.placement),
        files=inst.meta["f4"].get("provenance", {}).get("files"),
        sla=inst.meta["f4"].get("sla"), objects=len(rows), events=ref.events,
        by_kind=dict(Counter(f.kind for f in faults)), screen_events=getattr(screen, "events", None),
        screen_objects_checked=len(rows),
        objects_meeting_limits=sum(row[2] for row in rows.values()),
        nominal_s=base.cmax, worst_completion_s=ref.c_worst, worst_task_delay_s=ref.r_max,
        worst_resumption_s=ref.worst_resumption, worst_result_wait_s=ref.worst_result_wait,
        feasible=ref.feasible, screen_feasible=screen.feasible, exact_match=True,
        full_reference_cpu_s=slow_s, full_fast_cpu_s=fast_s,
    )
    if details:
        report["per_fault"] = {label: dict(completion_s=end, task_delay_s=delay, meets_limits=ok)
                               for label, (end, delay, ok) in rows.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path)
    parser.add_argument("--plan", choices=("full", "none", "partial"), default="full")
    parser.add_argument("--details", action="store_true", help="include each matched object")
    parser.add_argument("--f43", action="store_true", help="F4.3 with file-level external retries")
    args = parser.parse_args()
    cfg = load_f43_config() if args.f43 else load_f42_config()
    inst = load_instance(args.instance, cfg)
    sol = fixed_placement(inst, cfg, args.plan)
    report = check_plan(inst, sol, cfg, details=args.details)
    report.update(plan=args.plan, instance_sha256=file_hash(args.instance))
    print(json.dumps(json_safe(report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
