"""Shuffled RC-ALNS-B development replay with per-machine CPU calibration."""
from __future__ import annotations

import csv
import json
import os
from itertools import groupby

from ..algorithms.rc_alns_b import RCALNSBudget, best_at
from ..config import REPO_ROOT
from ..utils.provenance import content_hash, file_hash
from .budget_panel import OUT as OLD, RATES, STEP, check, exact, fresh, panel

OUT = REPO_ROOT / "results/budget_v2b_dev"
MANIFEST = "71327dea9d9bb247752601c3a024c9c7441f75942029193f1d31985573646d75"


def verify_inputs():
    manifest = OLD / "SHA256SUMS"
    check(file_hash(manifest) == MANIFEST, "3096d5ec manifest")
    for line in manifest.read_text(encoding="utf8").splitlines():
        sha, name = line.split("  ")
        check(file_hash(REPO_ROOT / name) == sha, name)


def evaluate(inst, cfg, event, fallback=None):
    if event is None and fallback is None:
        return dict(feasible=False, cost=None, solution=None, r_max=None, extra=None,
                    c_base=None, final_cpu=0., final_wall=0.)
    result = exact(inst, event[3] if event else fallback, cfg)
    check(result["feasible"] == (event is not None), "independent feasibility")
    if event:
        check(result["cost"].hex() == float(event[2]).hex(), "independent cost")
    return result


def audit(record, inst, cfg, ref, old, ticks, log):
    rep = int(ref["rep"])
    events = record.events
    historic = old["curves"][rep]
    check(historic["rep"] == rep, "curve rep")
    log.update(first_cpu_end=record.end, old_cpu_end=historic["end"],
               old_events=[[t, cost] for t, _, cost in historic["events"]],
               new_events=[[t, cost] for t, _, cost, _ in events],
               matched_cutoffs=[], matched_ticks=0)
    if record.final is not None:
        dep = {k: getattr(record.final, k) for k in ("placement", "mode", "order", "meta")}
        check(content_hash(dep) == ref["solution"], "frozen final deployment")
    for c in RATES:
        row, = [r for r in old["rows"] if r["rep"] == rep and r["c"] == c]
        check(row["offset"] == record.seed, "seed offset")
        t = row["budget"]
        got = evaluate(inst, cfg, record.at(t), record.final if record.end <= t else None)
        for key in ("solution", "cost", "feasible"):
            check(content_hash(got[key]) == content_hash(row[key]),
                  "first round", c, key, "historical", row[key], "actual", got[key])
        log["matched_cutoffs"].append(c)
    check(len(ticks) == round(old["n"] * RATES[-1] / STEP) + 1, "checkpoint count")
    for j, row in enumerate(ticks):
        cpu = round(j * STEP, 9)
        check(float(row["cpu"]) == cpu, "CPU grid", j)
        event = record.at(cpu)
        before = [bool(int(row["feasible"])), float(row["best_cost"]) if row["best_cost"] else None]
        after = [event is not None, event[2] if event else None]
        if content_hash(before) != content_hash(after):
            log.update(checkpoint_cpu=cpu, historical=before, actual=after)
            raise RuntimeError("first-round anytime checkpoint", cpu, "historical", before, "actual", after)
        log["matched_ticks"] += 1


def jobs():
    import random
    cases = {case["iid"]: case for case in panel()}
    with (OLD / "rc.jsonl").open(encoding="utf8") as f:
        reference = {row["iid"]: row for row in map(json.loads, f)}
    todo = []
    with (OLD / "anytime.csv").open(encoding="utf8") as f:
        for (iid, rep), ticks in groupby(csv.DictReader(f), lambda x: (x["iid"], int(x["rep"]))):
            case, old = cases[iid], reference[iid]
            check(old["sha"] == case["sha"], iid)
            todo.append((case, rep, old, list(ticks)))
    check(len(todo) == len({(x["iid"], r) for x, r, _, _ in todo}) == 585, "coverage")
    random.Random(2026).shuffle(todo)
    return todo


def run_one(job):
    from bisect import bisect_right
    case, rep, old, ticks = job
    ref = case["reference"][rep]
    log = dict(iid=case["iid"], rep=rep, offset=int(ref["offset"]))
    try:
        inst = fresh(case)
        solver = RCALNSBudget(seed=log["offset"])
        solver.schedule(inst, audit_first=lambda r: audit(r, inst, solver.cfg, ref, old, ticks, log))
        info = {k: case[k] for k in ("iid", "sha", "group", "sla", "workflow", "n")}
        history = []
        for r in solver.rounds:
            history.append(dict(k=r.k, seed=r.seed, start=r.start, end=r.end,
                                complete=r.final is not None, feasible=bool(r.events),
                                iterations=r.iterations, hits=r.hits, misses=r.misses,
                                events=[e[:3] for e in r.events]))
        rows = []
        for c, t in zip(RATES, solver.clock.limits):
            k, event = best_at(solver.rounds, t)
            cpu, wall = solver.clock.times[t]
            result = evaluate(inst, solver.cfg, event)
            rows.append(dict(info, method=solver.name, rep=rep, offset=solver.seed, c=c,
                             budget=t, cpu=cpu, wall=wall, rounds=sum(r.start < t for r in solver.rounds),
                             iterations=bisect_right(solver.iterations, t),
                             full_verifications=bisect_right(solver.misses, t),
                             cache_hits=bisect_right(solver.hits, t),
                             final_verifications=int(event is not None),
                             best_round=k, **result))
        return dict(log, rounds=history, rows=rows)
    except Exception as exc:
        return dict(log, error=str(exc))


def batch(folder, items, workers):
    import multiprocessing as mp
    from contextlib import nullcontext
    folder.mkdir()
    with (folder / "runs.csv").open("x", encoding="utf8", newline="") as dest, \
            (folder / "rounds.jsonl").open("x", encoding="utf8", newline="\n") as journal, \
            (mp.Pool(workers) if workers > 1 else nullcontext()) as pool:
        writer, observations = None, {}
        stream = pool.imap_unordered(run_one, items) if pool else map(run_one, items)
        for result in stream:
            if "error" in result:
                raise RuntimeError(dict(result, stage=folder.name, workers=workers,
                                        completed=len(observations)))
            rows = result.pop("rows")
            for row in rows:
                row["workers"] = workers
                if writer is None:
                    writer = csv.DictWriter(dest, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            observations[result["iid"], result["rep"]] = rows
            journal.write(json.dumps(result, allow_nan=False) + "\n")
            journal.flush()
            dest.flush()
            print(folder.name, len(observations), result["iid"], result["rep"], flush=True)
    return observations


def deviations(serial, parallel):
    from statistics import mean
    check(serial.keys() == parallel.keys(), "calibration pairs")
    # One full CPU budget per trajectory. Report each intermediate cutoff too.
    stats = []
    for j, c in enumerate(RATES):
        per_step, counts = [], []
        for key, runs in serial.items():
            a, b = runs[j], parallel[key][j]
            i, k = a["iterations"], b["iterations"]
            check(min(i, k) > 0, "no completed iteration", key, c)
            counts.append(abs(k/i - 1))
            per_step.append(abs((b["cpu"]/k)/(a["cpu"]/i) - 1))
        stats.append(dict(c=c, cpu_per_iter=mean(per_step), iterations=mean(counts)))
    return stats


def physical_cores():
    try:
        import psutil
    except ImportError:
        # The Windows dev environment and the base interpreter share the host.
        import shutil
        import subprocess
        return int(subprocess.check_output([shutil.which("python"), "-c",
                   "import psutil;print(psutil.cpu_count(logical=False))"]))
    return psutil.cpu_count(logical=False)


def write_json(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, allow_nan=False, ensure_ascii=False)


def calibrate(root, items, machine):
    import socket
    key = content_hash([socket.gethostname(), machine["physical_cores"]])
    saved = REPO_ROOT / "results" / ("budget_cpu_" + key[:16] + ".json")
    if saved.exists():
        calibration = json.loads(saved.read_bytes())
        check(calibration["machine"] == key, "wrong calibration machine")
        return calibration
    sample = items[:24]  # RC-ALNS-B is the only eligible method in this development run.
    report = dict(machine, machine=key, attempts=[], sample=[[x["iid"], r] for x, r, _, _ in sample])
    write_json(root / "sample.json", report)
    serial = batch(root / "serial", sample, 1)
    workers = machine["target"]
    while workers > 1:
        parallel = batch(root / f"workers_{workers}", sample, workers)
        stats = deviations(serial, parallel)
        report["attempts"].append(dict(workers=workers, active=min(workers, len(sample)), stats=stats))
        if all(max(s["cpu_per_iter"], s["iterations"]) <= .1 for s in stats):
            break
        workers = max(workers-4, 1)
    report.update(workers=workers)
    write_json(saved, report)
    return report


def main():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        check(os.environ.get(var) == "1", var)
    verify_inputs()
    check(not (OUT / "STOP.json").exists(), "previous mismatch")
    cores = physical_cores()
    machine = dict(physical_cores=cores, target=max(cores-2, 1), shuffle=2026)
    root = OUT / "shuffled"
    root.mkdir(parents=True)
    print(machine, flush=True)
    try:
        items = jobs()
        calibration = calibrate(root, items, machine)
        write_json(root / "calibration.json", calibration)
        batch(root / "panel", items, calibration["workers"])
    except Exception as exc:
        details = exc.args[0] if exc.args and isinstance(exc.args[0], dict) else dict(error=str(exc))
        log = dict(machine, **details)
        write_json(OUT / "STOP.json", log)
        print(json.dumps(log, allow_nan=False), flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
