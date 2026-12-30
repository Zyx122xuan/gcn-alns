"""Audit one fixed deployment under the development F3 profile, without search.

Run python -m gcnalns.experiments.verify_f3 INSTANCE [--deployment SOLUTION].
If SOLUTION is omitted, construct a single deterministic BA-HEFT placement.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path

from ..algorithms.ba_heft import ba_heft
from ..config import load_f3_config
from ..core import recovery_ct as ct
from ..core.cost import compute_cost
from ..core.fault_set import Fault
from ..core.model import Solution
from ..core.recovery import verify
from ..core.schedule_eval import compute_schedule
from ..data.instance_builder import load_instance
from ..data.links import get_factory
from ..utils.provenance import file_hash, json_safe


def _same(a, b, tag):
    if not math.isclose(a, b, rel_tol=0., abs_tol=ct.EPS):
        raise ValueError(f"{tag} mismatch: {a} vs {b}")


def with_prices(inst, multipliers):
    """Apply explicit sensitivity factors to a copy before placement and replay."""
    if set(multipliers) - {"cloud", "edge", "device"} or any(
            not math.isfinite(x) or x <= 0 for x in multipliers.values()):
        raise ValueError("Tier price factors must be finite and positive")
    nodes = {k: replace(n, cost_coef=n.cost_coef*multipliers.get(n.layer, 1.))
             for k, n in inst.continuum.nodes.items()}
    return replace(inst, continuum=replace(inst.continuum, nodes=nodes))


def _reference(ctx):
    """Rebuild all event sets outside the production screens. One peak per node."""
    b = ctx.base
    for i, hosts in ctx.copies.items():
        for k in hosts:
            t = b.finish[i, k]
            yield Fault("task", i=i, k=k), ct.replay(ctx, t, copy=(i, k)), t, 1

    starts = {0., *b.start.values()}
    for k in sorted(ctx.hosted):
        local = {b.finish[i, k] for i in ctx.hosted[k]}
        last = max(local)
        times = local | {s for s in starts if s <= last+ct.EPS}
        end, t = max(((ct.replay(ctx, t, node=k), t) for t in sorted(times)),
                     key=lambda pair: pair[0])
        yield Fault("node", k=k), end, t, len(times)

    for i, j in ctx.inst.workflow.edges:
        dst = b.eff_node[j]
        src = b.input_sources[i, j, dst]
        if src != dst:
            size = ctx.inst.workflow.data.get((i, j), 0.)
            t = b.finish[i, src] + ctx.fac.comm_delay(src, dst, size)
            yield (Fault("link", i=i, j=j, k=src, l=dst),
                   ct.replay(ctx, t, link=(i, j, dst)), t, 1)


def audit_deployment(inst, sol, cfg):
    """Check the profile, routes, object peaks, SLA and price. No optimizer calls."""
    if (cfg.get("recovery.model") != "f3" or cfg.get("resources.utilization") != "separate"
            or cfg.get("cost.communication_billing") != "selected_source"
            or cfg.get("verifier_impl") != "v1.1"):
        raise ValueError("Use the complete load_f3_config() profile")
    if not ct.valid_structure(inst, sol, cfg) or not inst.workflow.tasks:
        raise ValueError("Invalid deployment, queue order or replica isolation")
    wf, nodes = inst.workflow, inst.continuum.nodes
    fac = get_factory(inst, cfg)
    b = compute_schedule(inst, sol, fac, cfg)
    cpu, mem, tiers = Counter(), Counter(), Counter()
    compute = passive = traffic = 0.
    for i, ks in sol.placement.items():
        task = wf.tasks[i]
        for k in ks:
            cpu[k] += task.resource
            mem[k] += task.mem
            tiers[nodes[k].layer] += 1
            compute += nodes[k].cost_coef*(task.workload/nodes[k].compute)
        if len(ks) == 1:
            passive += cfg["cost"]["reserve_cost_coef"]*task.resource
    over_cpu = [k for k in cpu if cpu[k] > nodes[k].cpu_cap*(1-nodes[k].cpu_util)+ct.EPS]
    over_mem = [k for k in mem if mem[k] > nodes[k].mem_cap*(1-nodes[k].mem_util)+ct.EPS]
    for i, j in wf.edges:
        size = wf.data.get((i, j), 0.)
        for k in sol.placement[j]:
            q = min(sol.placement[i], key=lambda h: b.finish[i, h]+fac.comm_delay(h, k, size))
            if q != b.input_sources[i, j, k]:
                raise ValueError("Nominal sender mismatch")
            if q != k:
                traffic += cfg["cost"]["comm_cost_coef"]*size

    result = verify(inst, sol, fac, cfg, b)
    ctx = ct.Context(inst, sol, b, fac, cfg)
    delays, objects, events = {}, Counter(), 0
    worst = None
    for fault, end, t, count in _reference(ctx):
        label = fault.label()
        if label in delays or label not in result.per_fault_cmax:
            raise ValueError(f"Repeated or missing fault {label}")
        _same(end, result.per_fault_cmax[label], label)
        delay = max(0., end-b.cmax)
        _same(delay, result.per_fault[label], label)
        if worst is None or delay > worst["delay"]:
            worst = dict(object=label, time=t, delay=delay)
        delays[label] = delay
        objects[fault.kind] += 1
        events += count
    if delays.keys() != result.per_fault.keys() or result.n_faults != len(delays):
        raise ValueError("Fault coverage mismatch")
    limit = min(inst.deadline-b.cmax, inst.recovery_window)
    peak = worst["delay"]
    _same(peak, result.r_max, "maximum delay")
    _same(result.c_worst, b.cmax+peak, "worst completion")
    _same(result.r_eff, limit, "effective window")
    _same(result.margin, limit-peak, "SLA margin")
    passed = (not over_cpu and not over_mem and b.cmax <= inst.deadline+ct.EPS
              and math.isfinite(peak) and peak <= limit+ct.EPS)
    if passed != result.feasible:
        raise ValueError("SLA or capacity verdict mismatch")

    # Infeasible plans have no comparable objective. Never report a finite
    # average for an unrecoverable plan, even if the search uses a proxy.
    cost = None
    if passed:
        avg = sum(delays.values())/len(delays)
        _same(result.recovery_cost, avg, "mean delay")
        bd = compute_cost(inst, sol, b, fac, cfg, result.recovery_cost)
        _same(bd.compute, compute, "compute charge")
        _same(bd.comm, traffic, "communication charge")
        _same(bd.reserve, passive, "fixed passive charge")
        _same(bd.recovery, cfg["cost"]["recovery_cost_weight"]*avg, "delay penalty")
        cost = dict(compute=bd.compute, communication=bd.comm, passive=bd.reserve,
                    deployment=bd.deployment, delay_penalty=bd.recovery, total=bd.total)
    return dict(model="f3", iid=inst.iid, feasible=passed, copies_by_tier=dict(tiers),
                over_cpu=over_cpu, over_memory=over_mem, nominal_s=b.cmax,
                deadline_s=inst.deadline, window_s=inst.recovery_window,
                worst_finish_s=result.c_worst, worst_delay_s=peak,
                deadline_slack_s=inst.deadline-result.c_worst, effective_limit_s=limit,
                margin_s=limit-peak, worst_event=worst, objects=dict(objects),
                events=events, cost=cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path)
    parser.add_argument("--deployment", type=Path, help="JSON with placement, mode and order")
    for tier in ("cloud", "edge", "device"):
        parser.add_argument(f"--{tier}-factor", type=float, default=1.)
    args = parser.parse_args()
    cfg = load_f3_config()
    factors = {k: getattr(args, k+"_factor") for k in ("cloud", "edge", "device")}
    inst = with_prices(load_instance(args.instance, cfg), factors)
    if args.deployment:
        raw = json.loads(args.deployment.read_text(encoding="utf8"))
        sol = Solution(**{k: {int(i): v for i, v in raw[k].items()}
                          for k in ("placement", "mode", "order")})
        if not sol.order:
            raise ValueError("Explicit node order required for archived deployments")
    else:
        sol = ba_heft(inst, cfg)
    report = audit_deployment(inst, sol, cfg)
    report.update(instance_sha256=file_hash(args.instance), price_factors=factors,
                  source="archived" if args.deployment else "BA-HEFT")
    print(json.dumps(json_safe(report), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

