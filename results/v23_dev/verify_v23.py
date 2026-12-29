"""Strict online validation and offline audit of the Task S development panel.

python -B results/v23_dev/verify_v23.py panel.jsonl.gz --out audit.json [--pilot] [--workers 26]

Only selected deployments are archived. Replay their complete fault sets and
reconstruct each budget winner from all recorded ordinary and review events.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __name__ in ("__main__", "__mp_main__"):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
for source in (ROOT, ROOT / "src"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from gcnalns.algorithms.base import topo_node_order
from gcnalns.config import Config, load_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.model import Solution
from gcnalns.core.recovery import estimate_rmax, verify
from gcnalns.core.schedule_eval import (
    check_fault_domain, check_resource_feasibility, compute_schedule,
)
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.utils.provenance import file_hash
from results.v2_dev import panel_run as pr

METHODS = ("V2.2-floor", "V2.3")
RATES = (0.1, 0.5, 2.0)
OFFSETS = (960, 961, 962)
EPS = 1e-9


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def count(value):
    return type(value) is int and value >= 0


def verify_final(inst, sol, cfg):
    """Fail closed. The same full v1 verifier is used for both methods."""
    cfg = Config(dict(cfg.data, verifier_impl="v1", verifier_e1=False))
    nodes, tasks = inst.continuum.nodes, inst.workflow.tasks
    for name in ("placement", "mode"):
        mapping = getattr(sol, name)
        require(isinstance(mapping, dict) and all(type(i) is int for i in mapping)
                and mapping.keys() == tasks.keys(), f"{name} task coverage")
    for i, hosts in sol.placement.items():
        require(isinstance(hosts, list) and 1 <= len(hosts) <= 2
                and all(type(k) is int and k in nodes for k in hosts)
                and len(set(hosts)) == len(hosts), f"invalid placement for task {i}")
        require(sol.mode[i] is (len(hosts) == 2), f"inconsistent mode for task {i}")
    require(check_resource_feasibility(inst, sol), "CPU or memory exceeded")
    require(check_fault_domain(inst, sol), "fault-domain collision")
    # The evaluator computes its own order. Reject contradictory archived orders.
    if sol.order is not None:
        require(isinstance(sol.order, dict) and all(type(k) is int for k in sol.order)
                and all(type(t) is int for seq in sol.order.values() for t in seq)
                and sol.order == topo_node_order(inst, sol, cfg), "node order mismatch")

    factory = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, factory, cfg)
    require(base.feasible and math.isfinite(base.cmax) and base.cmax <= inst.deadline + EPS,
            "base schedule infeasible")
    result = verify(inst, sol, factory, cfg, base, feasibility_only=False)
    effective = min(inst.recovery_window, inst.deadline - base.cmax)
    ends = result.per_fault_cmax
    expected = dict(task=sum(map(len, sol.placement.values())),
                    node=len({k for hosts in sol.placement.values() for k in hosts}),
                    link=sum(base.eff_node[i] != base.eff_node[j] for i, j in inst.workflow.edges))
    require({k: len(v) for k, v in result.by_kind.items()} == expected
            and len(ends) == result.n_faults == sum(expected.values()), "fault coverage")
    require(result.feasible and math.isfinite(result.r_eff)
            and abs(result.r_eff - effective) <= EPS and result.r_max <= effective + EPS
            and all(math.isfinite(t) and t <= inst.deadline + EPS for t in ends.values())
            and abs(max(0.0, max(ends.values()) - base.cmax) - result.r_max) <= EPS,
            "fault schedule or effective recovery budget infeasible")
    price = compute_cost(inst, sol, base, factory, cfg, recovery_cost=result.recovery_cost).total
    require(math.isfinite(price) and price > 0, "invalid total cost")
    return dict(cost=price, c_base=base.cmax, r_max=result.r_max, r_eff=result.r_eff)


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def restore(payload):
    require(set(payload) == {"placement", "mode", "order"}, "deployment fields")
    decoded = {}
    for name, mapping in payload.items():
        require(isinstance(mapping, dict) and all(str(int(k)) == k for k in mapping),
                f"noncanonical {name} keys")
        decoded[name] = {int(k): v for k, v in mapping.items()}
    return Solution(**decoded)


def check_history(record, limit):
    history, reviews, diag = record["history"], record["reviews"], record["diagnostics"]
    require(isinstance(history, list) and history and isinstance(reviews, list), "missing history")
    events = []
    latest = 0
    for k, h in enumerate(history, 1):
        start, end, mode = h["start"], h["end"], h["mode"]
        require(count(h["k"]) and h["k"] == k and number(start) and number(end)
                and latest <= start <= end <= record["cpu"] and start < limit,
                f"round {k} timing")
        require((mode == "ba_heft" if k == 1 else mode in ("find", "hybrid", "passive"))
                and count(h["iterations"]) and len(h["r1"]) == 2 and all(map(count, h["r1"]))
                and h["r1"][0] >= h["r1"][1], f"round {k} metadata")
        previous_cpu, previous_cost = start, math.inf
        for cpu, price, active in h["events"]:
            require(number(cpu) and previous_cpu <= cpu <= min(end, limit)
                    and number(price) and 0 < price < previous_cost
                    and count(active) and active <= record["n"], f"round {k} event")
            events.append((price, cpu, active, k, mode))
            previous_cpu, previous_cost = cpu, price
        latest = end
    require(count(diag["iterations"]) and diag["iterations"] == sum(h["iterations"] for h in history),
            "iteration count")
    if record["job"]["method"] == METHODS[0]:
        require(not reviews, "review on baseline")
    else:
        counts = [diag[key] for key in
                  ("screened", "eligible", "attempted", "completed", "feasible", "improved")]
        require(all(map(count, counts)) and counts == sorted(counts, reverse=True)
                and counts[-1] == len(reviews) and number(diag["cpu"])
                and 0 <= diag["cpu"] <= record["cpu"] + EPS, "review diagnostics")
    previous_cpu, previous_cost = 0, math.inf
    for review in reviews:
        cpu, price, active, k = (review[key] for key in ("cpu", "cost", "active", "k"))
        require(count(k) and 1 < k <= len(history) and number(cpu) and previous_cpu <= cpu <= limit
                and history[k - 1]["start"] <= cpu <= history[k - 1]["end"]
                and number(price) and 0 < price < previous_cost
                and count(active) and active <= record["n"], "review event")
        lower, est, prior, delay, budget = (review[key] for key in
                                           ("lower", "estimate", "prior", "r_max", "r_eff"))
        require(all(map(number, (lower, est, prior, delay, budget)))
                and count(review["step"]) and review["step"] > 0
                and 0 < lower <= price + EPS and price < prior - EPS
                and 0 <= delay <= budget + EPS < est, "review screening or verification")
        # Equal clock ticks can represent later ordinary events on Windows.
        require(any(p == prior for p, t, _, j, _ in events if t <= cpu and j <= k)
                and all(prior <= p for p, t, _, j, mode in events
                        if t < cpu or j < k or mode == "review"), "invalid prior incumbent")
        events.append((price, cpu, active, k, "review"))
        previous_cpu, previous_cost = cpu, price
    return events


def audit_record(record):
    job = record["job"]
    cfg = load_config(pr.V12_CONFIG)
    inst = load_instance(ROOT / job["path"], cfg)
    n, elapsed = record["n"], record["cpu"]
    require(count(n) and n == int(job["n"]) == inst.workflow.num_tasks, "task count")
    require(number(elapsed) and number(record["job_cpu"]) and 0 <= elapsed <= record["job_cpu"],
            "job timing")
    rows, deployments = record["rows"], record["deployments"]
    require(len(rows) == len(RATES) and isinstance(deployments, dict), "budget or deployment fields")
    events = check_history(record, round(RATES[-1] * n, 9))
    checked, feasible, review_wins, last_cpu = {}, 0, 0, 0
    for c, row in zip(RATES, rows):
        limit = round(c * n, 9)
        require(row["c"] == c and row["budget"] == limit and number(row["cpu"])
                and max(last_cpu, min(limit, elapsed)) <= row["cpu"] <= elapsed,
                f"budget c={c}")
        last_cpu = row["cpu"]
        # Python's stable min keeps the earliest ordinary event on exact ties.
        best = min((e for e in events if e[1] <= limit), key=lambda e: e[:2], default=None)
        require(row["feasible"] is (best is not None), f"eligibility c={c}")
        if best is None:
            require(row["cost"] is None and all(row.get(key) is None for key in (
                "solution", "active", "round", "mode", "found_cpu", "c_base", "r_eff", "r_max")),
                f"payload without incumbent c={c}")
            continue
        price, cpu, active, k, mode = best
        require(number(row["cost"]) and abs(row["cost"] - price) <= EPS
                and number(row["found_cpu"]) and row["found_cpu"] == cpu
                and count(row["active"]) and row["active"] == active
                and count(row["round"]) and row["round"] == k and row["mode"] == mode,
                f"winner c={c}")
        key = row["solution"]
        if key not in checked:
            sol = restore(deployments[key])
            require(pr.deployment(sol) == key, f"deployment hash c={c}")
            checked[key] = verify_final(inst, sol, cfg), pr.active_count(sol)
        metrics, observed_active = checked[key]
        require(observed_active == active, f"active count c={c}")
        for metric, value in metrics.items():
            require(number(row[metric]) and abs(value - row[metric]) <= EPS,
                    f"{metric} mismatch c={c}")
        if mode == "review":
            review = next(r for r in record["reviews"] if r["cost"] == price)
            sol = restore(deployments[key])
            factory = get_factory(inst, cfg)
            base = compute_schedule(inst, sol, factory, cfg)
            estimate = estimate_rmax(inst, sol, base, factory, cfg)
            lower = compute_cost(inst, sol, base, factory, cfg).total
            require(abs(review["lower"] - lower) <= EPS and abs(review["estimate"] - estimate) <= EPS
                    and all(abs(review[m] - metrics[m]) <= EPS for m in ("r_max", "r_eff")),
                    f"review replay c={c}")
        feasible += 1
        review_wins += mode == "review"
    require(checked.keys() == deployments.keys(), "unreferenced deployments")
    return Counter(jobs=1, rows=len(rows), feasible_rows=feasible, deployments=len(checked),
                   events=len(events), reviews=len(record["reviews"]), review_wins=review_wins)


def audit_job(record):
    job = record["job"]
    try:
        return job["method"], audit_record(record)
    except Exception as exc:
        raise ValueError(f"{job['iid']} {job['method']} {job['offset']}: {exc}") from exc


def records(path, pilot):
    jobs = [dict(r, method=m, offset=o, rho=None)
            for r in pr.read_panel() for m in METHODS for o in OFFSETS]
    random.Random(2026).shuffle(jobs)
    if pilot:
        jobs = jobs[:26]
    remaining = {(j["iid"], j["method"], j["offset"]): j for j in jobs}
    require(len(remaining) == len(jobs), "duplicate expected key")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line, object_pairs_hook=unique_object)
            job = record["job"]
            key = (job["iid"], job["method"], job["offset"])
            require(count(job["offset"]) and remaining.pop(key, None) == job,
                    f"duplicate or unexpected job {key}")
            yield record
    require(not remaining, f"missing {len(remaining)} jobs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", default=26, type=int)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    require(args.workers > 0 and args.out.resolve() != args.panel.resolve(), "workers or output")
    sha = file_hash(args.panel)
    total, summary = Counter(), {m: Counter() for m in METHODS}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for method, counts in pool.imap_unordered(audit_job, records(args.panel, args.pilot)):
            total.update(counts)
            summary[method].update(counts)
            if total["jobs"] % 100 == 0:
                print(f"Audited {total['jobs']} jobs", flush=True)
    require(total["jobs"] == (26 if args.pilot else 1440), "job count")
    require(file_hash(args.panel) == sha, "panel changed during audit")
    report = dict(passed=True, panel_sha256=sha, pilot=args.pilot, summary=summary,
                  verifier="v1", tolerance=EPS, **total)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
