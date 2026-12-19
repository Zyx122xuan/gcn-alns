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

OUT = REPO_ROOT / "results/budget_v2b_dev/state_audit"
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


def check_final(inst, sol, cfg, ref):
    from ..core.cost import compute_cost
    from ..core.recovery import verify
    from ..core.schedule_eval import compute_schedule, exec_time
    from ..data.links import get_factory

    dep = {k: getattr(sol, k) for k in ("placement", "mode", "order", "meta")}
    check(content_hash(dep) == ref["solution"], "frozen final deployment")
    factory = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, factory, cfg)
    res = verify(inst, sol, factory, cfg, base)
    check(str(bool(res.feasible)) == ref["feasible"], "frozen final feasibility")
    bd = compute_cost(inst, sol, base, factory, cfg, recovery_cost=res.recovery_cost)
    # Match scripts/verify_frozen.py: independent left-to-right sums by replica position.
    primary = backup = 0.
    for task, nodes in sol.placement.items():
        for pos, node in enumerate(nodes):
            price = inst.continuum.nodes[node].cost_coef * exec_time(inst, task, node)
            if pos:
                backup += price
            else:
                primary += price
    parts = dict(primary=primary, backup=backup, comm=bd.comm, reserve=bd.reserve,
                 recovery=bd.recovery, cost=bd.total)
    for key, value in parts.items():
        check(float(value).hex() == float(ref[key]).hex(), "frozen final", key, ref[key], value)
    return dict(parts, feasible=bool(res.feasible), solution=ref["solution"])


def prefix_length(old, new, old_complete, new_complete):
    # Only a censored run may end before the other one's last improvement.
    n = min(len(old), len(new))
    check((not old_complete or len(old) >= len(new)) and
          (not new_complete or len(new) >= len(old)), "event count", len(old), len(new))
    return n


def compare_events(log, old, new):
    from statistics import median
    log.update(old_events=old, new_events=new, crossings=[], matched_cutoffs=[], matched_ticks=0)
    log["common"] = prefix_length(old, new, log.get("old_complete", True),
                                  log.get("first_complete", True))
    deltas = []
    for index, (a, b) in enumerate(zip(old, new), 1):
        check(float(a[1]).hex() == float(b[1]).hex(), "event cost", index, a[1], b[1])
        deltas.append(b[0] - a[0])
    log["deltas"] = deltas
    log["event_timing"] = dict(median=median(deltas), maximum=max(deltas),
                               median_abs=median(map(abs, deltas)),
                               max_abs=max(map(abs, deltas))) if deltas else None
    log["cpu_relative"] = log["first_cpu_end"] / log["old_cpu_end"] - 1
    log["flag_cpu"] = abs(log["cpu_relative"]) > .10


def sequence(events):
    return [(float(cost).hex(), step) for _, cost, step in events]


def compare_steps(reference, log):
    old, complete = reference
    new = log["new_events"]
    n = prefix_length(old, new, complete, log["first_complete"])
    check(sequence(old[:n]) == sequence(new[:n]), "first-round cost or step sequence",
          sequence(old[:n]), sequence(new[:n]))
    log["step_check"] = dict(previous=len(old), current=len(new), common=n,
                             last_delta=new[n-1][0]-old[n-1][0] if n else None)


def state(states, feasible, cost, previous, t, source):
    # An infeasible natural fallback is also state zero, even if it has a price.
    number = states.get(float(cost).hex()) if feasible and cost is not None else (
        0 if not feasible else None)
    check(number is not None, "unknown state", source, t, feasible, cost)
    check(number >= previous, "state regression", source, t, previous, number)
    return number


def sample_states(log, samples):
    costs = [None] + [e[1] for e in log["old_events"][:log["common"]]]
    states = {float(cost).hex(): j for j, cost in enumerate(costs[1:], 1)}
    check(len(states) == len(costs)-1 and all(a > b for a, b in zip(costs[1:], costs[2:])),
          "invalid improvement sequence")
    left = right = 0
    for t, kind, before, after in sorted(samples, key=lambda s: s[0]):
        left = state(states, *before, left, t, "v2")
        right = state(states, *after, right, t, "v2b")
        if left != right:
            log["crossings"].append(dict(kind=kind, cpu=t, historical_state=left,
                                         current_state=right, historical_cost=costs[left],
                                         current_cost=costs[right], feasibility_changed=bool(left)!=bool(right),
                                         cost_changed=costs[left] != costs[right]))
        elif kind == "tick":
            log["matched_ticks"] += 1
        else:
            log["matched_cutoffs"].append(t)


def audit(record, inst, cfg, ref, old, ticks, log, expected_steps=None):
    rep = int(ref["rep"])
    historic = old["curves"][rep]
    check(historic["rep"] == rep, "curve rep")
    log.update(first_cpu_end=record.end, old_cpu_end=historic["end"],
               old_complete=historic["completed"], first_complete=record.final is not None,
               iterations=record.iterations, full_verifications=record.misses, cache_hits=record.hits)
    if record.final is not None:
        log["final"] = check_final(inst, record.final, cfg, ref)
    compare_events(log, [[e[0], e[2]] for e in historic["events"]],
                   [[e[0], e[2], e[4]] for e in record.events])
    if expected_steps is not None:
        compare_steps(expected_steps, log)
    samples = []
    deployments = {float(e[2]).hex(): content_hash({k: getattr(e[3], k)
                   for k in ("placement", "mode", "order")}) for e in record.events}
    for c in RATES:
        row, = [r for r in old["rows"] if r["rep"] == rep and r["c"] == c]
        check(row["offset"] == record.seed, "seed offset")
        t = row["budget"]
        got = evaluate(inst, cfg, record.at(t), record.final if record.end <= t else None)
        for point in (row, got):
            if point["feasible"]:
                check(deployments.get(float(point["cost"]).hex()) == point["solution"],
                      "unknown deployment state", c, point["cost"])
        samples.append((t, "cutoff", (row["feasible"], row["cost"]), (got["feasible"], got["cost"])))
    check(len(ticks) == round(old["n"] * RATES[-1] / STEP) + 1, "checkpoint count")
    for j, row in enumerate(ticks):
        cpu = round(j * STEP, 9)
        check(float(row["cpu"]) == cpu, "CPU grid", j)
        event = record.at(cpu)
        before = (bool(int(row["feasible"])), float(row["best_cost"]) if row["best_cost"] else None)
        after = (event is not None, event[2] if event else None)
        samples.append((cpu, "tick", before, after))
    sample_states(log, samples)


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
    case, rep, old, ticks, expected = job
    ref = case["reference"][rep]
    log = dict(iid=case["iid"], rep=rep, offset=int(ref["offset"]))
    try:
        inst = fresh(case)
        solver = RCALNSBudget(seed=log["offset"])
        solver.schedule(inst, audit_first=lambda r: audit(
            r, inst, solver.cfg, ref, old, ticks, log, expected))
        info = {k: case[k] for k in ("iid", "sha", "group", "sla", "workflow", "n")}
        history = []
        for r in solver.rounds:
            history.append(dict(k=r.k, seed=r.seed, start=r.start, end=r.end,
                                complete=r.final is not None, feasible=bool(r.events),
                                iterations=r.iterations, hits=r.hits, misses=r.misses,
                                events=[dict(cpu=e[0], wall=e[1], cost=e[2], step=e[4])
                                        for e in r.events]))
        rows = []
        global_events = []
        for r in solver.rounds:
            for e in r.events:
                if not global_events or e[2] < global_events[-1][2]:
                    global_events.append(e)
        states = {float(e[2]).hex(): i for i, e in enumerate(global_events, 1)}
        previous = 0
        for c, t in zip(RATES, solver.clock.limits):
            k, event = best_at(solver.rounds, t)
            cpu, wall = solver.clock.times[t]
            result = evaluate(inst, solver.cfg, event)
            previous = state(states, result["feasible"], result["cost"], previous, t, "RC-ALNS-B")
            rows.append(dict(info, method=solver.name, rep=rep, offset=solver.seed, c=c,
                             budget=t, cpu=cpu, wall=wall, rounds=sum(r.start < t for r in solver.rounds),
                             iterations=bisect_right(solver.iterations, t),
                             full_verifications=bisect_right(solver.misses, t),
                             cache_hits=bisect_right(solver.hits, t),
                             final_verifications=int(event is not None),
                             best_round=k, state=previous, **result))
        return dict(log, rounds=history, rows=rows)
    except Exception as exc:
        return dict(log, error=str(exc))


def batch(folder, items, workers, references):
    import multiprocessing as mp
    from contextlib import nullcontext
    folder.mkdir()
    with (folder / "runs.csv").open("x", encoding="utf8", newline="") as dest, \
            (folder / "rounds.jsonl").open("x", encoding="utf8", newline="\n") as journal, \
            (mp.Pool(workers) if workers > 1 else nullcontext()) as pool:
        writer, observations = None, {}
        tasks = [(*job, references.get((job[0]["iid"], job[1]))) for job in items]
        stream = pool.imap_unordered(run_one, tasks) if pool else map(run_one, tasks)
        for result in stream:
            if "error" in result:
                raise RuntimeError(dict(result, stage=folder.name, workers=workers,
                                        completed=len(observations)))
            rows = result.pop("rows")
            references[result["iid"], result["rep"]] = (result["new_events"], result["first_complete"])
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


def calibrate(root, items, machine, references):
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
    serial = batch(root / "serial", sample, 1, references)
    workers = machine["target"]
    while workers > 1:
        parallel = batch(root / f"workers_{workers}", sample, workers, references)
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
        references = {}
        prior = OUT.parent / "event_audit_v2"
        for path in (prior / "shuffled/serial/rounds.jsonl", prior / "STOP.json"):
            if path.exists():
                with path.open(encoding="utf8") as f:
                    for obs in ([json.load(f)] if path.suffix == ".json" else map(json.loads, f)):
                        if "new_events" in obs:
                            references[obs["iid"], obs["rep"]] = (obs["new_events"], obs["first_complete"])
        calibration = calibrate(root, items, machine, references)
        write_json(root / "calibration.json", calibration)
        batch(root / "panel", items, calibration["workers"], references)
    except Exception as exc:
        details = exc.args[0] if exc.args and isinstance(exc.args[0], dict) else dict(error=str(exc))
        log = dict(machine, **details)
        write_json(OUT / "STOP.json", log)
        print(json.dumps({k: v for k, v in log.items() if k not in
                          ("old_events", "new_events", "deltas", "crossings")}, allow_nan=False),
              flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
