"""Offline F4.3 pilot audit. Replay every saved final, including unscored diagnostics.

Only the final deployment is retained for each row. For intermediate updates we can
check the journal, timestamps, counters and layout hashes, not replay the layouts.
No scheduler or pruning pass is run here.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as pilot  # sets single-thread environment before importing numerical libraries

from gcnalns.config import load_f43_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.model import Solution
from gcnalns.core.recovery_ct import valid_structure
from gcnalns.core.recovery_f4 import verify_f4
from gcnalns.core.schedule_eval import check_resource_feasibility, compute_schedule
from gcnalns.data.capacity import DEV_TRACE
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.utils.provenance import config_hash, content_hash, file_hash, json_safe


def ra_stats(raw, cutoff):
    """Reconstruct each observation window from the same completed evaluations."""
    pop, local = pilot.RA[raw["method"]]
    records = [r for r in raw["eval_log"] if r[0] <= cutoff]
    generations = [g for g in raw["gen_log"] if g["cpu"] <= cutoff]
    count = len(records)
    cpu = math.fsum(r[1] for r in records)
    return dict(pop_size=pop, intensify_size=local,
                initial_evaluations=min(count, pop),
                initial_complete=count >= pop,
                initial_feasible=any(r[3] for r in records[:pop]),
                generation=max(0, len(generations) - 1),
                evaluations=count, invalid=sum(r[2] for r in records),
                eval_cpu_s=cpu, eval_mean_cpu_s=cpu / count if count else None,
                new_survivors=sum(g["new_survivors"] for g in generations))


def check_ra(raw, branch, job_cpu):
    pop, local = pilot.RA[raw["method"]]
    records = raw["eval_log"]
    previous = 0.
    for end, cpu, invalid, feasible in records:
        assert previous <= end <= raw["cpu_s"] and 0. <= cpu <= end - previous + 1e-9
        assert invalid in (0, 1) and feasible in (0, 1) and not (invalid and feasible)
        previous = end
    previous = 0.
    for index, g in enumerate(raw["gen_log"]):
        n = pop + index * (pop + local)
        assert g["generation"] == index and g["evaluations"] == n <= len(records)
        assert max(previous, records[n - 1][0]) <= g["cpu"] <= raw["cpu_s"]
        assert 0 <= g["feasible"] <= pop and 0 <= g["new_survivors"] <= pop
        if index == 0:
            assert g["feasible"] == sum(r[3] for r in records[:pop]) and not g["new_survivors"]
        previous = g["cpu"]
    step = 0
    for e in raw["log"]:
        assert e["stage"] == "search" and step < e["step"] <= len(records)
        step = e["step"]
        # The incumbent timestamp precedes the end of its observation wrapper.
        end, cpu, _, feasible = records[step - 1]
        assert feasible and end - cpu - 1e-9 <= e["cpu"] <= end

    limit = raw["limit"]
    cut = .9 * limit
    for row, cap in ((raw, limit), (branch, cut)):
        assert row["ra"] == ra_stats(raw, cap)
        assert row["iterations"] == row["ra"]["generation"]
    assert branch["search_limit"] == cut
    stats = branch["r1_stats"]
    assert stats["cpu"] >= 0 and raw["cpu_s"] + stats["cpu"] <= job_cpu + 1e-9
    assert branch["cpu_s"] == min(cut, raw["cpu_s"]) + stats["cpu"]
    prefix = [e for e in raw["log"] if e["cpu"] <= cut]
    assert branch["log"][:len(prefix)] == prefix
    suffix = branch["log"][len(prefix):]
    assert stats["trials"] >= len(suffix)
    if not prefix:
        assert not suffix and stats == dict(cpu=0., trials=0, complete=False)
        assert branch["solution"] is None
        return
    backups = prefix[-1]["backups"]
    for e in suffix:
        assert e["stage"] == "r1" and e["step"] is None
        assert cut <= e["cpu"] <= min(limit, cut + stats["cpu"])
        backups -= 1
        assert e["backups"] == backups
    if prefix == raw["log"]:
        # The parent itself is available only if no later search update replaced it.
        before = raw["solution"]["placement"]
        after = branch["solution"]["placement"]
        assert all(after[i] in (hosts, hosts[:1]) for i, hosts in before.items())


def check_search(row, policy):
    log, meta = row["log"], row["meta"]
    assert not row["timed_out"] and row["feasible"] == bool(log)
    previous = 0.
    rounds = defaultdict(list)
    for e in log:
        assert previous <= e["cpu"] <= row["limit"]
        assert math.isfinite(e["cost"]) and e["cost"] >= 0
        assert len(e["layout"]) == 64 and 0 <= e["backups"] <= row["n"]
        group = rounds[e.get("round", 0)]
        assert not group or e["cost"] < group[-1]["cost"]
        group.append(e)
        previous = e["cpu"]
    if log:
        winner = min(log, key=lambda e: e["cost"])
        assert (winner["layout"], winner["cost"]) == (row["layout"], row["cost"])
        assert winner["backups"] == sum(row["solution"]["mode"].values())
    if row["method"] == "V3.3":
        info = meta["v33"]
        assert info["policy"] == policy
        assert info["search_iterations"] == row["iterations"] == sum(
            r["iterations"] for r in info["rounds"][1:])
        assert info["winning_round"] == (winner["round"] if log else None)
        assert [e["round"] for e in log] == sorted(e["round"] for e in log)
        for i, r in enumerate(info["rounds"]):
            group = rounds[i]
            assert r["number"] == i and r["cost"] == (group[-1]["cost"] if group else None)
            assert r["source"] == (group[-1]["stage"] if group else None)
        assert len(rounds) == len(info["rounds"])
    elif row["method"] == pilot.LongestFirstSearch.name:
        info = meta["longest_first_search"]
        assert info["layouts"] == row["iterations"] and info["best_updates"] == len(log)
        assert all(e["stage"] == "layout" and 1 <= e["step"] <= info["layouts"] for e in log)
        assert info["best_layout"] == (winner["step"] if log else None)
    else:
        assert bool(row["solution"]) == bool(log)  # RA-MOMA has no diagnostic fallback
        return
    assert info["budget_cpu_s"] == row["limit"] and info["cpu_s"] == row["cpu_s"]
    assert previous <= row["cpu_s"] and info["cost"] == row["cost"]
    assert meta["found_feasible"] == row["feasible"]


def check_fixed(row, slow_feasible, nominal_cost):
    method, meta = row["method"], row["meta"]
    event, = row["log"]
    assert event["stage"] == "return" and event["cpu"] == row["cpu_s"]
    assert event["layout"] == content_hash(row["solution"])
    info = meta.get("ba_rules", meta.get("longest_first", {}))
    late = row["cpu_s"] > row["limit"] or info.get("timed_out", False)
    assert row["timed_out"] == late and row["iterations"] == info.get("checks", 1)
    if info:
        assert info["cost"] == event["cost"]
    if "ba_rules" in meta:
        assert info["method"] == method and info["budget_cpu_s"] == row["limit"]
        costs = [b["cost"] for b in info["branches"].values() if b["feasible"]]
        assert info["cost"] == min(costs, default=None)
    if method == "HEFT":
        assert not any(row["solution"]["mode"].values())
    if event["cost"] is not None:
        assert slow_feasible and event["cost"] == nominal_cost


def replay(inst, cfg, j, row, policy):
    raw = row["solution"]
    assert row["layout"] == (content_hash(raw) if raw else None)
    summary = {k: row[k] for k in ("iid", "size", "family", "sla", "n", "method", "seed",
                                   "external_retry", "layout", "feasible", "cost", "cpu_s",
                                   "limit", "iterations", "timed_out")}
    summary.update(job=j, D=inst.deadline, W=inst.recovery_window, log_events=len(row["log"]),
                   slow_feasible=None, nominal_cost=None, c_base=None, c_worst=None, r_max=None,
                   faults=None, events=None, backups=None)
    if raw is not None:
        # Preserve placement insertion order. Floating-point nominal sums depend on it.
        sol = Solution(**{k: {int(i): v for i, v in raw[k].items()}
                          for k in ("placement", "mode", "order")})
        fac = get_factory(inst, cfg)
        r = verify_f4(inst, sol, fac, cfg, fast=False, feasibility_only=False)
        assert not r.screened and r.external_retry == "file"
        assert r.n_faults == len(r.per_fault) == len(r.per_fault_cmax)
        structure = valid_structure(inst, sol, cfg)
        capacity = structure and check_resource_feasibility(inst, sol)
        summary.update(slow_feasible=r.feasible, c_base=r.c_base, c_worst=r.c_worst, r_max=r.r_max,
                       events=r.events, faults=r.n_faults, backups=sum(sol.mode.values()),
                       structure=structure, capacity=capacity)
        if structure:
            base = compute_schedule(inst, sol, fac, cfg)
            bill = compute_cost(inst, sol, base, fac, cfg)
            summary.update(nominal_cost=bill.total, compute=bill.compute,
                           comm=bill.comm, storage=bill.storage)
            if capacity:
                assert r.c_base == base.cmax and r.events > 0
    if row["method"] in pilot.FIXED:
        check_fixed(row, summary["slow_feasible"], summary["nominal_cost"])
    else:
        check_search(row, policy)
    counted = bool(summary["slow_feasible"]) and not row["timed_out"]
    assert row["feasible"] == counted
    assert row["cost"] == (summary["nominal_cost"] if counted else None)
    return summary


def audit_job(args):
    j, job, desc, digest, cfg_hash, policy = args
    try:
        path = pilot.jobfile(j)
        data = path.read_bytes()
        item = json.loads(gzip.decompress(data))
        assert item["job"] == job and item["plan_sha256"] == digest
        cpu = item["job_cpu_s"]
        assert math.isfinite(cpu) and cpu >= 0 and item["job_wall_s"] >= 0
        cfg = load_f43_config()
        source = pilot.ROOT / desc["path"]
        assert config_hash(cfg) == cfg_hash and file_hash(source) == desc["sha"]
        loader = load_f43_config()
        loader["resources"]["trace_path"] = DEV_TRACE
        inst = load_instance(source, loader)
        assert inst.iid == job["iid"] and inst.meta["role"] == "train"
        assert inst.workflow.num_tasks == desc["n"] and inst.meta["f4"]["sla"]["tier"] == desc["sla"]
        records, summaries = item["rows"], []
        assert len(records) == 1 + (job["method"] in pilot.RA)
        for k, row in enumerate(records):
            assert row["method"] == job["method"] + ("+R1" if k else "")
            assert row["iid"] == inst.iid and row["seed"] == job["seed"]
            assert all(row[x] == desc[x] for x in ("size", "family", "sla", "n"))
            assert row["external_retry"] == "file" and row["limit"] == 2. * desc["n"]
            assert 0 <= row["cpu_s"] <= cpu + 1e-9 and row["iterations"] >= 0
            summaries.append(replay(inst, cfg, j, row, policy))
        if job["method"] in pilot.RA:
            check_ra(records[0], records[1], cpu)
        return path.name, hashlib.sha256(data).hexdigest(), summaries
    except Exception as exc:
        raise RuntimeError(f"Audit failed for job {j:03d} {job}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=28, choices=range(1, 30))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    plan = json.loads(pilot.MANIFEST.read_bytes())
    digest = file_hash(pilot.MANIFEST)
    # Rebuild the approved development inputs and shuffled design before following paths.
    spec = pilot.make_plan()
    assert all(plan[k] == v for k, v in spec.items() if k not in ("python", "numpy"))
    assert 1 <= plan["workers"] <= 29 and plan["external_retry"] == "file"
    tasks = [(j, job, spec["inputs"][job["iid"]], digest, spec["config_hash"], spec["v33"])
             for j, job in enumerate(spec["jobs"])]
    assert set((HERE / "raw").iterdir()) == {pilot.jobfile(j) for j in range(len(tasks))}
    hashes, rows = {}, []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for n, (name, sha, results) in enumerate(pool.imap(audit_job, tasks), 1):
            hashes[name] = sha
            rows.extend(results)
            if n % 30 == 0:
                print(f"Audited {n}/{len(tasks)} jobs, {len(rows)} rows", flush=True)
    assert len(hashes) == 390 and len(rows) == len({(r["iid"], r["method"], r["seed"])
                                                  for r in rows}) == 510
    assert file_hash(pilot.MANIFEST) == digest and pilot.versions() == plan["code"]
    assert all(file_hash(HERE / "raw" / name) == sha for name, sha in hashes.items())
    report = dict(model="f4.3", external_retry="file", fast=False, feasibility_only=False,
                  commit=plan["commit"], plan_sha256=digest, config_hash=plan["config_hash"],
                  raw_sha256=hashes, jobs=len(tasks), row_count=len(rows),
                  verified=sum(r["slow_feasible"] is not None for r in rows),
                  feasible=sum(r["feasible"] for r in rows), timed_out=sum(r["timed_out"] for r in rows),
                  log_events=sum(r["log_events"] for r in rows), rows=rows)
    target = HERE / "audit.json"
    payload = json.dumps(json_safe(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if target.exists():
        assert json.loads(target.read_bytes()) == json.loads(payload), "Existing audit differs"
    else:
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(payload, encoding="utf8", newline="\n")
        temporary.replace(target)
    print(f"{target}: {report['verified']} deployments replayed, {report['feasible']} scored")


if __name__ == "__main__":
    main()
