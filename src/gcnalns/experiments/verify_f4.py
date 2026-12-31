"""Audit one F4 through F4.3 plan, without search or experiment runners.

With no input paths this checks a fixed example. With input paths
supply both INSTANCE and DEPLOYMENT. No files are modified.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from ..config import (F4_HOST_REVISIONS, external_retry, load_f4_config,
                      load_f41_config, load_f42_config, load_f43_config)
from ..core.cost import compute_cost
from ..core.f4_io import recovery_charges
from ..core.fault_set import build_fault_set
from ..core.model import Solution
from ..core.recovery import verify
from ..core.recovery_ct import valid_structure
from ..core.recovery_f4 import Replay
from ..core.resources_f4 import usage_f4
from ..core.schedule_eval import compute_schedule, require_f4_revision
from ..data.instance_builder import instance_from_dict, load_instance
from ..data.links import get_factory
from ..utils.provenance import json_safe


def _profile(f41, f42, f43=False):
    if sum((f41, f42, f43)) > 1:
        raise ValueError("Select only one F4 revision")
    if f43:
        return load_f43_config()
    if f42:
        return load_f42_config()
    return load_f41_config() if f41 else load_f4_config()


def example(*, f41=False, f42=False, f43=False, explicit_sla=False):
    """Keep the F4.1 placement for F4.2/F4.3 and use medium reference limits."""
    cfg = _profile(f41, f42, f43)
    f42 = f42 or f43
    if not f42 or explicit_sla:
        cfg["sla"]["mode"] = "explicit"
    cfg["f4"]["inputs"].update(price_mode="provided", demand_mode="provided")
    layers = ("device", "edge", "edge", "cloud") if f41 or f42 else ("cloud", "edge", "device")
    nodes = {str(k): dict(compute=1., cpu_cap=2., mem_cap=4., cpu_util=0., mem_util=0.,
                          load=0., load_var=0., failure_rate=0., cost_coef=1.,
                          layer=layer, fault_domain=str(k))
             for k, layer in enumerate(layers)}
    if f41 or f42:
        inputs = dict(output_mb={"0": 15., "1": 15., "2": 0.},
                      external={str(i): [] for i in range(3)},
                      resident_mem={str(i): .1 for i in range(3)})
        doc = dict(iid="device_to_edge", workflow_name="chain", deadline=20., recovery_window=5.,
                   edges=[[0, 1], [1, 2]], data={"0,1": 15., "1,2": 15.},
                   nodes=nodes, meta={"f4": inputs},
                   tasks={str(i): {"workload": 2.} for i in range(3)})
        sol = Solution({i: [i] for i in range(3)}, {i: False for i in range(3)})
        return instance_from_dict(doc, cfg), sol, cfg
    inputs = dict(output_mb={"0": 20., "1": 0.},
                  external={"0": [{"layer": "edge", "mb": 50.}], "1": []},
                  resident_mem={"0": .1, "1": .1})
    doc = dict(iid="two_tasks", workflow_name="chain", deadline=15., recovery_window=4.,
               edges=[[0, 1]], data={"0,1": 20.}, nodes=nodes, meta={"f4": inputs},
               tasks={"0": {"workload": 2.}, "1": {"workload": 3.}})
    return instance_from_dict(doc, cfg), Solution({0: [0], 1: [1]}, {0: False, 1: False}), cfg


def _crosscheck(ctx, faults, result):
    """Rebuild a superset of event cuts, using all nodes and both sides.

    This is an audit of event enumeration. It shares the transition kernel.
    """
    b = ctx.b
    bounds = {0., *b.start.values(), *b.finish.values()}
    bounds.update(s - ctx.rc["delta_detect"] for s in b.start.values())
    n = 0
    peak_wait = peak_resume = 0.
    for f in faults:
        if f.kind == "node":
            lo, hi = 0., max(v for (_, k), v in b.finish.items() if k == f.k)
        elif f.kind == "task":
            lo, hi = b.start[f.i, f.k], b.finish[f.i, f.k]
        else:
            lo, hi = ctx.read_interval(f)
        cuts = bounds | {lo, hi}
        if f.kind == "external" and result.external_retry == "file":
            row = ctx.inst.meta["f4"]["external"][str(f.j)][f.i]
            prefix = 0
            for size in row.get("files_bytes", ()):
                prefix += size
                cuts.add(ctx.read(row["layer"], f.l, prefix / 1e6))
        end = peak = 0.
        for t in sorted(cuts):
            for side in (False, True):
                if not ((lo < t <= hi and not side) or (lo <= t < hi and side)
                        or (f.kind == "node" and t == 0. and not side)):
                    continue
                z = ctx.at(f, t, side)
                end = max(end, z.end)
                peak = max(peak, z.task_delay if ctx.bound_task_delay else z.resume)
                peak_resume = max(peak_resume, z.resume)
                peak_wait = max(peak_wait, z.result_wait)
                n += 1
        if not (math.isclose(end, result.per_fault_cmax[f.label()], rel_tol=0., abs_tol=1e-9)
                and math.isclose(peak, result.per_fault[f.label()], rel_tol=0., abs_tol=1e-9)):
            raise ValueError(f"F4 grid mismatch for {f.label()}")
    if not math.isclose(peak_resume, result.worst_resumption, rel_tol=0., abs_tol=1e-9):
        raise ValueError("F4 resumption grid mismatch")
    if not math.isclose(peak_wait, result.worst_result_wait, rel_tol=0., abs_tol=1e-9):
        raise ValueError("F4 result-wait grid mismatch")
    return n


def audit_deployment(inst, sol, cfg, *, check_grid=False):
    if cfg.get("recovery.model") != "f4" or "f4" not in inst.meta:
        raise ValueError("F4 instance and configuration required")
    require_f4_revision(inst, cfg)
    revision = cfg.get("f4.revision")
    host_io = revision in F4_HOST_REVISIONS
    f42 = revision == "4.2"
    fac = get_factory(inst, cfg)
    if not valid_structure(inst, sol, cfg) or not inst.workflow.tasks:
        raise ValueError("Invalid placement, isolation or execution order")
    hosted, counts = {}, Counter()
    for i, hosts in sol.placement.items():
        for k in hosts:
            hosted.setdefault(k, []).append(i)
            counts[inst.continuum.nodes[k].layer] += 1
    excess = {}
    for k, tasks in hosted.items():
        n = inst.continuum.nodes[k]
        cpu, mem = usage_f4(inst, tasks)
        if cpu > n.res_cpu + 1e-9 or mem > n.res_mem + 1e-9:
            excess[k] = dict(cpu=max(0., cpu - n.res_cpu), memory=max(0., mem - n.res_mem))
    policy = external_retry(cfg)
    model = "f4.3" if policy == "file" else (f"f{revision}" if revision else "f4")
    report = dict(model=model, external_retry=policy, iid=inst.iid, sla=inst.meta["f4"].get("sla"),
                  deadline_s=inst.deadline,
                  capacity_excess=excess, copies_by_tier=dict(counts), feasible=False)
    report["task_delay_limit_s" if f42 else "resume_limit_s"] = inst.recovery_window
    if excess:
        report.update(violations=["capacity"], nominal_cost=None)
        return report
    base = compute_schedule(inst, sol, fac, cfg)
    result = verify(inst, sol, fac, cfg, base)
    faults = build_fault_set(inst, sol, base)
    ctx = Replay(inst, sol, base, cfg)
    if host_io:
        report.update(recovery_load_weight=ctx.load_weight,
                      static_load_s={k: ctx.planned_load.get(k, 0.) for k in ctx.nodes})
        by_kind = "worst_task_delay_by_kind_s" if f42 else "worst_resumption_by_kind_s"
        report[by_kind] = {kind: max(times) for kind, times in result.by_kind.items() if times}
    if check_grid:
        report["crosscheck_events"] = _crosscheck(ctx, faults, result)
    by_label = {f.label(): f for f in faults}
    evidence = {}
    for name, witness in result.witnesses.items():
        trace = {}
        event = ctx.at(by_label[witness["fault"]], witness["time"], witness["side"] == "right",
                       trace=trace)
        charges = recovery_charges(inst, trace, cfg) if trace and math.isfinite(event.end) else None
        evidence[name] = dict(witness, end_s=event.end, resume_s=event.resume,
                              result_wait_s=event.result_wait, recovery_operations=charges)
        if host_io and trace:
            evidence[name].update(recovery_nodes=trace["recovered"],
                                  recovery_queue_wait_s=trace["recovery_queue_wait"])
        if f42:
            evidence[name]["task_delay_s"] = event.task_delay
            if event.delay_task is not None:
                i = event.delay_task
                evidence[name].update(task=i, nominal_first_commit_s=base.eff_finish[i],
                                      actual_first_commit_s=min(trace["finish"][i].values(), default=None))
    failures = []
    if not math.isfinite(result.c_worst):
        failures.append("unrecoverable")
    else:
        if result.c_worst > inst.deadline + 1e-9:
            failures.append("deadline")
        if result.r_max > inst.recovery_window + 1e-9:
            failures.append("task_delay" if f42 else "resumption")
    if f42:
        report.update(worst_task_delay_s=result.r_max,
                      task_delay_slack_s=inst.recovery_window - result.r_max)
    else:
        report["resume_slack_s"] = inst.recovery_window - result.r_max
    report.update(feasible=result.feasible, violations=failures,
                  nominal_s=base.cmax, worst_completion_s=result.c_worst,
                  worst_resumption_s=result.worst_resumption, worst_result_wait_s=result.worst_result_wait,
                  worst_delay_s=result.worst_delay, mean_delay_s=result.avg_recovery,
                  deadline_slack_s=inst.deadline - result.c_worst,
                  nominal_cost=compute_cost(inst, sol, base, fac, cfg).as_dict(),
                  objects=dict(Counter(f.kind for f in faults)), events=result.events,
                  witnesses=evidence)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path, nargs="?")
    parser.add_argument("deployment", type=Path, nargs="?")
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--f41", action="store_true", help="F4.1 with a resumption limit")
    versions.add_argument("--f42", action="store_true", help="F4.2 with an interrupted-task delay limit")
    versions.add_argument("--f43", action="store_true", help="F4.3 with file-level external retries")
    parser.add_argument("--check-grid", action="store_true", help="also audit a larger event set")
    parser.add_argument("--explicit-sla", action="store_true", help="use the file's limits as F4 D and W")
    args = parser.parse_args()
    if args.instance is None and args.deployment is None:
        inst, sol, cfg = example(f41=args.f41, f42=args.f42, f43=args.f43, explicit_sla=args.explicit_sla)
    elif args.deployment is None:
        parser.error("Supply both instance and deployment, or neither for the built-in example")
    else:
        cfg = _profile(args.f41, args.f42, args.f43)
        if args.explicit_sla:
            cfg["sla"]["mode"] = "explicit"
        inst = load_instance(args.instance, cfg)
        raw = json.loads(args.deployment.read_text(encoding="utf-8"))
        sol = Solution(**{key: {int(i): value for i, value in raw[key].items()}
                          for key in ("placement", "mode", "order")})
    report = audit_deployment(inst, sol, cfg, check_grid=args.check_grid)
    print(json.dumps(json_safe(report), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
