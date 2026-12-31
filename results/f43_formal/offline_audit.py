"""Replay the entire completed panel using full, slow F4.3 fault enumeration."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from results.f43_formal import run
from results.f43_dev.baseline_pilot import offline_audit as checks
from gcnalns.core.model import Solution
from gcnalns.utils.provenance import content_hash, file_hash, json_safe

u = run.u


def checkpoints(row):
    """Use one physical trajectory. Deterministic answers are available on return."""
    table = {}
    for rate in run.RATES:
        limit = rate * row["n"]
        eligible = [e for e in row["log"] if e["cpu"] <= limit and e["cost"] is not None
                    and not row["timed_out"]]
        event = min(eligible, key=lambda e: e["cost"], default=None)
        table[f"{rate:g}"] = dict(feasible=event is not None, cost=event and event["cost"],
                                  cpu=event and event["cpu"], layout=event and event["layout"])
    assert all(table["2"][k] == row[k] for k in ("feasible", "cost"))
    if row["feasible"]:
        assert row["layout"] == table["2"]["layout"]
    return table


def fault_kind(witnesses, key):
    witness = witnesses.get(key)
    return witness["fault"].split("(")[0] if witness else None


def check_logs(row, cfg):
    method = row["method"]
    for e in row["log"] + row.get("internal", []):
        if e["stage"] != "return":
            assert e["layout"] == content_hash(e["solution"])
            assert e["backups"] == sum(e["solution"]["mode"].values())
    if method in run.METHODS:
        solver = run.scheduler(method, cfg, row["seed"])
        assert row["v3"] == json_safe(asdict(solver.v3))
        assert row["policy"] == json_safe(asdict(solver.policy))
        checks.check_search(dict(row, method="V3.3"), row["policy"])
    elif method in run.SEARCH or method.removesuffix("+R1") in u.RA:
        checks.check_search(row, None)
    else:
        assert method in u.FIXED
        prev_cpu, prev_cost = 0., math.inf
        for e in row["internal"]:
            assert prev_cpu <= e["cpu"] and e["cost"] < prev_cost
            prev_cpu, prev_cost = e["cpu"], e["cost"]
        if row["feasible"] and method in u.CONSTRUCT:
            assert row["cost"] == prev_cost


def replay(inst, cfg, j, row):
    info = {k: row[k] for k in ("iid", "method", "seed", "cpu_s", "iterations", "cost",
                                 "feasible", "timed_out", "layout", "limit")}
    info.update(job=j, crashed=row.get("crashed", False), checkpoints=checkpoints(row),
                log_events=len(row["log"]), internal_events=len(row.get("internal", [])),
                slow_feasible=None, nominal_cost=None, backups=None, c_base=None, c_worst=None,
                r_max=None, faults=None, events=None, worst_fault=None, delay_fault=None)
    if info["crashed"]:
        assert not row["feasible"] and row["solution"] is None and not row["log"]
        return info
    check_logs(row, cfg)
    raw = row["solution"]
    if raw is not None:
        # Keep insertion order, including for nominal floating point summation.
        sol = Solution(**{k: {int(i): v for i, v in raw[k].items()}
                          for k in ("placement", "mode", "order")})
        fac = u.get_factory(inst, cfg)
        r = u.verify_f4(inst, sol, fac, cfg, fast=False, feasibility_only=False)
        assert not r.screened and r.external_retry == "file"
        assert r.n_faults == len(r.per_fault) == len(r.per_fault_cmax)
        structure = u.valid_structure(inst, sol, cfg)
        capacity = structure and u.check_resource_feasibility(inst, sol)
        info.update(slow_feasible=r.feasible, c_base=r.c_base, c_worst=r.c_worst, r_max=r.r_max,
                    events=r.events, faults=r.n_faults, backups=sum(sol.mode.values()),
                    structure=structure, capacity=capacity, witnesses=r.witnesses,
                    worst_fault=fault_kind(r.witnesses, "completion"),
                    delay_fault=fault_kind(r.witnesses, "task_delay"))
        if structure:
            base = u.compute_schedule(inst, sol, fac, cfg)
            bill = u.compute_cost(inst, sol, base, fac, cfg)
            info.update(nominal_cost=bill.total, compute=bill.compute, comm=bill.comm, storage=bill.storage)
            if capacity:
                assert r.c_base == base.cmax and r.events > 0
    if row["method"] in u.FIXED:
        checks.check_fixed(row, info["slow_feasible"], info["nominal_cost"])
    counted = bool(info["slow_feasible"]) and not row["timed_out"]
    assert row["feasible"] == counted, ("slow eligibility", j, row["method"])
    assert row["cost"] == (info["nominal_cost"] if counted else None), ("slow cost", j, row["method"])
    return info


def init_worker(panel, digest):
    global PLAN, DIGEST
    assert file_hash(run.manifest(panel)) == digest
    PLAN = json.loads(run.manifest(panel).read_bytes())
    DIGEST = digest


def audit_job(j):
    panel = PLAN["panel"]
    path = run.jobfile(panel, j)
    sha = file_hash(path)
    item = run.read_job(j, PLAN, DIGEST)
    try:
        job = item["job"]
        desc = PLAN["inputs"][job["iid"]]
        cfg = u.load_f43_config()
        source = run.ROOT / desc["path"]
        assert u.config_hash(cfg) == PLAN["config_hash"] and file_hash(source) == desc["sha"]
        inst = u.load_instance(source, cfg)
        assert (inst.iid, inst.meta["role"], inst.workflow.num_tasks, inst.deadline, inst.recovery_window) == (
            job["iid"], "f43" + panel, desc["n"], desc["D"], desc["W"])
        records, summaries = item["rows"], []
        cpu, wall = item["job_cpu_s"], item["job_wall_s"]
        crashed = item.get("crashed", False)
        if crashed:
            assert all((run.folder(panel) / "crashes" / f"{j:04d}-{i}.txt").exists() for i in (1, 2))
        else:
            assert math.isfinite(cpu) and cpu >= 0 and wall >= 0
            if job["method"] in u.RA:
                checks.check_ra(*records, cpu)
        for row in records:
            assert all(row[x] == desc[x] for x in ("size", "family", "sla", "n"))
            assert row["limit"] == 2. * desc["n"] and row.get("crashed", False) == crashed
            if not crashed:
                assert 0 <= row["cpu_s"] <= cpu + 1e-9 and row["iterations"] >= 0
            summaries.append(replay(inst, cfg, j, row))
        return path.name, sha, summaries, cpu, wall
    except Exception as exc:
        raise RuntimeError(f"Check job {j:04d} {path.name}") from exc


def audit(panel, workers):
    plan, digest = run.checked_plan(panel)
    total = len(plan["jobs"])
    folder = run.folder(panel)
    raw = folder / "raw"
    assert set(raw.glob("*.json.gz")) == {run.jobfile(panel, j) for j in range(total)}, "Incomplete run"
    rows, hashes, times = [], {}, {}
    with mp.get_context("spawn").Pool(workers, initializer=init_worker, initargs=(panel, digest)) as pool:
        for i, (name, sha, results, cpu, wall) in enumerate(pool.imap(audit_job, range(total)), 1):
            rows.extend(results)
            hashes[name] = sha
            times[name] = dict(cpu_s=cpu, wall_s=wall)
            if i % 25 == 0 or i == total:
                print(f"checked {i}/{total}", flush=True)
    assert len(rows) == len({(r["iid"], r["method"], r["seed"]) for r in rows}) == (
        240 if panel == "dry" else 7524)
    assert all(file_hash(raw / name) == sha for name, sha in hashes.items())
    assert run.checked_plan(panel)[1] == digest
    report = dict(panel=panel, seeds=plan["seeds"], instances=list(plan["inputs"].values()),
                  plan_sha256=digest, raw_sha256=hashes, job_times=times,
                  jobs=total, row_count=len(rows), fast=False, feasibility_only=False,
                  verified=sum(r["slow_feasible"] is not None for r in rows),
                  timed_out=sum(r["timed_out"] for r in rows), crashed=sum(r["crashed"] for r in rows),
                  log_events=sum(r["log_events"] for r in rows), rows=rows)
    target = folder / "audit.json"
    data = (json.dumps(json_safe(report), ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    if target.exists():
        assert target.read_bytes() == data, "Existing audit differs"
    else:
        tmp = target.with_suffix(".json.part")
        tmp.write_bytes(data)
        tmp.rename(target)
    print(f"{len(rows)} rows, {report['verified']} final deployments verified, {report['crashed']} crashed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, choices=run.SEEDS)
    parser.add_argument("--workers", type=int, default=29, choices=range(1, 30))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    audit(args.panel, args.workers)
