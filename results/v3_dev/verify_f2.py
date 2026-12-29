"""Slow F2 audit and fixed-deployment regression. Never starts a search.

python -B results/v3_dev/verify_f2.py --preflight --workers 20 --out <new-file>

The audit shares input types, topology, link delays and the slow replay kernel
with the model. It independently constructs the nominal timeline, failure
objects, event grids, transfer keys, timing aggregates and all cost components.
Only the archive regression also invokes the production verifier for comparison.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if __name__ in ("__main__", "__mp_main__"):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from gcnalns.config import load_config
from gcnalns.core import recovery_ct as ct
from gcnalns.core.cost import compute_cost
from gcnalns.core.dag import schedule_order
from gcnalns.core.fault_set import Fault, build_fault_set
from gcnalns.core.recovery import verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.utils.provenance import content_hash, file_hash
from results.v2_dev import panel_run as dev
from results.v23_dev.verify_v23 import restore, unique_object

EPS = 1e-9
ARCHIVE = ROOT / "results/v23_dev/panel.jsonl.gz"
T0 = ROOT / "results/v3_t0"
SOURCE_SHA = "488d970327b3570c8a5582c2a6c18f599cc7c90b7e3098d7aaf2fe155bdc7436"
TIMINGS_SHA = "1dc82d3f6e01dc91b87211a6033fd26ada5c965be2767c05de56ae1609f000d4"
FLIPS_SHA = "da8c796baeef037f21d3fca9d6df88f1b930346d4e33f8e6ca03c409a224fa51"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(x, y, description):
    require(x == y or abs(x-y) <= EPS, f"{description}: {x!r} != {y!r}")


def _structure(inst, sol, cfg):
    require(cfg.get("recovery.model") == "f2", "F2 audit requires recovery.model=f2")
    nodes, tasks = inst.continuum.nodes, inst.workflow.tasks
    require(bool(tasks), "empty workflow")
    for field in ("placement", "mode"):
        data = getattr(sol, field)
        require(isinstance(data, dict) and all(type(i) is int for i in data)
                and data.keys() == tasks.keys(), f"{field} task coverage")
    cpu, mem = Counter(), Counter()
    limit = min(2, int(cfg.get("alns.m_max", 2)))
    for i, hosts in sol.placement.items():
        require(isinstance(hosts, list) and 1 <= len(hosts) <= limit
                and all(type(k) is int and k in nodes for k in hosts)
                and len(set(hosts)) == len(hosts), f"placement for task {i}")
        require(sol.mode[i] is (len(hosts) > 1), f"mode for task {i}")
        require(len({nodes[k].fault_domain for k in hosts}) == len(hosts),
                f"fault-domain collision on task {i}")
        for k in hosts:
            cpu[k] += tasks[i].resource
            mem[k] += tasks[i].mem
    for k in cpu:
        require(cpu[k] <= nodes[k].res_cpu+EPS and mem[k] <= nodes[k].res_mem+EPS,
                f"resource capacity on node {k}")
    order = schedule_order(inst.workflow, cfg)
    canonical = {k: [] for k in nodes}
    for i in order:
        for k in sol.placement[i]:
            canonical[k].append(i)
    require(isinstance(sol.order, dict) and all(type(k) is int for k in sol.order)
            and all(isinstance(v, list) and all(type(i) is int for i in v)
                    for v in sol.order.values()) and sol.order == canonical, "node order")
    return order


def _timeline(inst, sol, order, fac, base):
    """Rebuild CPU queues, point-to-point arrivals and winning copies."""
    wf, nodes = inst.workflow, inst.continuum.nodes
    incoming = defaultdict(list)
    for p, i in wf.edges:
        incoming[i].append((p, wf.data.get((p, i), 0.)))
    starts, ends, effective, sources, free = {}, {}, {}, {}, dict.fromkeys(nodes, 0.)
    for i in order:
        for k in sol.placement[i]:
            ready = free[k]
            for p, size in incoming[i]:
                arrivals = [(ends[p, q]+fac.comm_delay(q, k, size), pos, q)
                            for pos, q in enumerate(sol.placement[p])]
                arrival, _, source = min(arrivals)
                sources[i, k, p] = source
                ready = max(ready, arrival)
            starts[i, k] = ready
            ends[i, k] = free[k] = ready + wf.tasks[i].workload/nodes[k].compute
            same(ready, base.start[i, k], "start")
            same(ends[i, k], base.finish[i, k], "finish")
        effective[i] = min(sol.placement[i], key=lambda k: ends[i, k])
    c0 = max(ends[i, k] for i, k in effective.items())
    require(math.isfinite(c0) and base.feasible and starts.keys() == base.start.keys()
            and ends.keys() == base.finish.keys() and effective == base.eff_node, "nominal schedule")
    require(base.input_sources == {(p, i, k): source for (i, k, p), source in sources.items()},
            "nominal data routes")
    same(c0, base.cmax, "nominal makespan")
    return starts, ends, effective, sources


def _cost(inst, sol, base, fac, cfg, avg):
    """Independent charges. Backup is a disclosed subset of compute."""
    wf, nodes, rates = inst.workflow, inst.continuum.nodes, cfg["cost"]
    components = dict(compute=0., backup=0., comm=0., reserve=0.,
                      recovery=rates["recovery_cost_weight"]*avg)
    for i, hosts in sol.placement.items():
        if len(hosts) == 1:
            components["reserve"] += rates["reserve_cost_coef"] * wf.tasks[i].resource
        for k in hosts:
            amount = nodes[k].cost_coef * (wf.tasks[i].workload/nodes[k].compute)
            components["compute"] += amount
            if len(hosts) == 2:
                components["backup"] += amount
    # The existing objective charges all cross-machine replica pairs, unlike
    # link failures, which concern the actual effective-consumer route only.
    for i, j in wf.edges:
        amount = rates["comm_cost_coef"] * wf.data.get((i, j), 0.)
        for k in sol.placement[i]:
            for q in sol.placement[j]:
                if k != q:
                    components["comm"] += amount
    report = compute_cost(inst, sol, base, fac, cfg, recovery_cost=avg)
    for name, value in components.items():
        require(math.isfinite(value) and value >= 0, f"invalid {name} cost")
        same(value, getattr(report, name), name)
    total = components["compute"]+components["comm"]+components["reserve"]+components["recovery"]
    same(total, report.total, "total cost")
    require(math.isfinite(total) and total > 0, "invalid total cost")
    return total


def _reference(inst, sol, cfg, *, production=False, flip=None):
    order = _structure(inst, sol, cfg)
    fac = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, fac, cfg)
    start, finish, effective, sources = _timeline(inst, sol, order, fac, base)
    ctx = ct.Context(inst, sol, base, fac, cfg)
    require(sources == ctx.src, "actual delivery sources")
    counts = Counter()
    ends = {}
    worst = dict.fromkeys(("task", "node", "link"), base.cmax)

    def save(f, t):
        require(f not in ends and t >= 0, f"invalid or repeated failure {f.label()}")
        ends[f] = t
        counts[f.kind] += 1
        worst[f.kind] = max(worst[f.kind], t)

    hosted = defaultdict(set)
    for i, hosts in sol.placement.items():
        for k in hosts:
            t = finish[i, k]
            hosted[k].add(t)
            save(Fault("task", i=i, k=k), ct.replay(ctx, t, copy=(i, k)))
    starts = set(start.values()) | {0.}
    node_f1 = base.cmax
    for k, local in sorted(hosted.items()):
        last = max(local)
        grid = local | {s for s in starts if s <= last+EPS}
        values = {t: ct.replay(ctx, t, node=k) for t in sorted(grid)}
        require(all(t >= 0 for t in values.values()), "invalid node endpoint")
        counts["node_events"] += len(grid)
        node_f1 = max(node_f1, *(values[t] for t in local))
        save(Fault("node", k=k), max(values.values()))
        if flip and flip["node"] == k:
            same(values[flip["peak_time"]], flip["f2"], "flip maximum")
            for probe in flip["probes"]:
                value = ct.replay(ctx, probe["t"], node=k)
                same(value, probe["oracle"], "T0 independent event replay")
                same(value, probe["end"], "T0 slow event replay")
                counts["flip_probes"] += 1
    for i, j in inst.workflow.edges:
        target = effective[j]
        source = sources[j, target, i]
        if source == target:
            counts["phantoms_removed"] += int(effective[i] != target)
            continue
        counts["remote_relabeled"] += int(effective[i] != source and effective[i] != target)
        t = finish[i, source]+fac.comm_delay(source, target, inst.workflow.data.get((i, j), 0.))
        save(Fault("link", i=i, j=j, k=source, l=target), ct.replay(ctx, t, link=(i, j, target)))
    emitted = build_fault_set(inst, sol, base)
    require(len(emitted) == len(ends) and set(emitted) == set(ends), "fault object or route mismatch")
    times = {f.label(): t for f, t in ends.items()}
    require(len(times) == len(ends), "duplicate fault label")
    delays = {key: max(0., t-base.cmax) for key, t in times.items()}
    # Match the project's convention for structurally valid, unrecoverable
    # deployments. Their worst delay stays infinite and they cannot pass.
    avg = sum(v for v in delays.values() if math.isfinite(v))/len(ends)
    limit = min(inst.recovery_window, inst.deadline-base.cmax)
    rmax = max(delays.values())
    feasible = (base.cmax <= inst.deadline+EPS and math.isfinite(rmax) and rmax <= limit+EPS)
    price = _cost(inst, sol, base, fac, cfg, avg)
    if production:
        result = verify(inst, sol, fac, cfg, base, feasibility_only=False)
        require(result.n_faults == len(ends) and result.per_fault_cmax.keys() == times.keys()
                and result.per_fault.keys() == times.keys(), "production fault coverage")
        require(bool(result.feasible) == feasible, "production eligibility")
        for key, bound in times.items():
            same(bound, result.per_fault_cmax[key], key)
            same(delays[key], result.per_fault[key], key)
        for key, value in dict(c_base=base.cmax, c_worst=max(worst.values()), r_max=rmax,
                               r_eff=limit, avg_recovery=avg, recovery_cost=avg).items():
            same(value, getattr(result, key), key)
        same(price, compute_cost(inst, sol, base, fac, cfg, result.recovery_cost).total,
             "production price")
    data = dict(cost=price, c_base=base.cmax, r_max=rmax, r_eff=limit, feasible=feasible)
    return data, counts, worst, node_f1


def verify_final(inst, sol, cfg, *, allow_infeasible=False):
    """Fail closed on invalid structure. Optional replay of off-SLA archives."""
    data, _, _, _ = _reference(inst, sol, cfg)
    if not allow_infeasible:
        require(data.pop("feasible"), "F2 recovery or deadline infeasible")
    return data


def _historical(name, digest):
    raw = (T0 / name).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == digest, f"unrecognized history: {name}")
    return raw


def archive_jobs():
    require(file_hash(ARCHIVE) == SOURCE_SHA, "archive checksum")
    panel = {r["iid"]: r for r in dev.read_panel()}
    expected = {(iid, offset) for iid in panel for offset in (960, 961, 962)}
    timing, flips = {}, {}
    for line in _historical("timing_rows.jsonl", TIMINGS_SHA).splitlines():
        row = json.loads(line, object_pairs_hook=unique_object)
        key = row["iid"], row["offset"]
        require(key in expected and key not in timing, "unexpected timing row")
        timing[key] = row
    for case in json.loads(_historical("flips.json", FLIPS_SHA), object_pairs_hook=unique_object)["cases"]:
        flips[case["iid"], case["offset"]] = case
    require(set(timing) == expected and len(flips) == 8 and set(flips) ==
            {k for k, v in timing.items() if v["ok"]["F1"] and not v["ok"]["F2"]},
            "T0 coverage")
    with gzip.open(ARCHIVE, "rt", encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line, object_pairs_hook=unique_object)
            j = r["job"]
            if j["method"] != "V2.2-floor":
                continue
            key = j["iid"], j["offset"]
            require(key in expected and j["rho"] is None and
                    all(j[k] == v for k, v in panel[key[0]].items()), "archive metadata")
            expected.remove(key)
            row = r["rows"][-1]
            require(row["c"] == 2. and row["feasible"] is True and
                    row["solution"] == timing[key]["deployment"], "archived winner")
            yield j, r["deployments"][row["solution"]], timing[key], flips.get(key)
    require(not expected, "missing deployments")


def _audit_job(args):
    j, raw, old, flip = args
    key = j["iid"], j["offset"]
    try:
        cfg = ct.with_f2(load_config(dev.V12_CONFIG))
        inst = load_instance(ROOT / j["path"], cfg)
        sol = restore(raw)
        require(dev.deployment(sol) == old["deployment"], "deployment hash")
        info, counts, worst, node_f1 = _reference(inst, sol, cfg, production=True, flip=flip)
        same(info["c_base"], old["c_base"], "old nominal")
        same(info["r_eff"], old["R_eff"], "old effective recovery budget")
        same(worst["node"], old["node_cmax"]["F2"], "old F2 node")
        same(node_f1, old["node_cmax"]["F1"], "old F1 node")
        for kind in ("link", "task"):
            same(worst[kind], old["task_link"][kind], f"old {kind} maximum")
        f1 = max(node_f1, worst["task"], worst["link"])
        same(f1, old["worst_cmax"]["F1"], "old F1")
        same(max(worst.values()), old["worst_cmax"]["F2"], "old F2")
        require(info["feasible"] == old["ok"]["F2"] and
                (f1 <= old["max_allowed"]+EPS) == old["ok"]["F1"], "F1/F2 decision")
        require(counts["node_events"] == old["counts"]["F2_points"], "node grid size")
        counts.update(jobs=1, F1_feasible=int(old["ok"]["F1"]),
                      F2_feasible=int(info["feasible"]), flips=int(bool(flip)))
        return key, info, counts, old["deployment"], bool(flip)
    except Exception as exc:
        raise ValueError(f"{key}: {exc}") from exc


def preflight(workers):
    jobs = list(archive_jobs())
    totals, rows, flips = Counter(), [], []
    with mp.get_context("spawn").Pool(workers) as pool:
        for key, info, counts, digest, flip in pool.imap_unordered(_audit_job, jobs):
            totals.update(counts)
            rows.append((key, digest, info))
            if flip:
                flips.append(key)
            if totals["jobs"] % 80 == 0:
                print("Audited", totals["jobs"], "archived deployments", flush=True)
    expected = dict(jobs=720, F1_feasible=282, F2_feasible=274, flips=8, flip_probes=56,
                    node_events=772984, node=15789, task=44384, link=47165,
                    phantoms_removed=87, remote_relabeled=34)
    require(dict(totals) == expected, f"unexpected preflight totals {totals}")
    return dict(passed=True, model="f2", reference="ct.replay", tolerance=EPS,
                panel_sha256=SOURCE_SHA, timing_rows_sha256=TIMINGS_SHA, flips_sha256=FLIPS_SHA,
                totals=totals, cases=sorted(flips), archived_metrics_sha256=content_hash(sorted(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", required=True, action="store_true")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(args.workers >= 1 and not args.out.exists(), "positive workers and new output required")
    report = preflight(args.workers)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["totals"], sort_keys=True))


if __name__ == "__main__":
    main()
