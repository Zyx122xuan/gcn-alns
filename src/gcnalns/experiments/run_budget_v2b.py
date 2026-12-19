"""Serial RC-ALNS-B development replay. No baseline solver is instantiated."""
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


def replay(out, log):
    cases = panel()
    with (OLD / "rc.jsonl").open(encoding="utf8") as f:
        reference = {row["iid"]: row for row in map(json.loads, f)}
    with (OLD / "anytime.csv").open(encoding="utf8") as f, \
            (out / "runs.csv").open("x", encoding="utf8", newline="") as dest, \
            (out / "rounds.jsonl").open("x", encoding="utf8", newline="\n") as journal:
        groups = groupby(csv.DictReader(f), lambda x: (x["iid"], int(x["rep"])))
        writer = None
        for case in cases:
            iid = case["iid"]
            old = reference[iid]
            check(old["sha"] == case["sha"], iid)
            for rep, ref in sorted(case["reference"].items()):
                log.clear()
                log.update(iid=iid, rep=rep, offset=int(ref["offset"]))
                key, group = next(groups)
                check(key == (iid, rep), "checkpoint identity", key)
                ticks = list(group)
                inst = fresh(case)
                solver = RCALNSBudget(seed=log["offset"])
                solver.schedule(inst, audit_first=lambda r: audit(
                    r, inst, solver.cfg, ref, old, ticks, log))
                info = {k: case[k] for k in ("iid", "sha", "group", "sla", "workflow", "n")}
                history = []
                for r in solver.rounds:
                    history.append(dict(k=r.k, seed=r.seed, start=r.start, end=r.end,
                                        complete=r.final is not None, feasible=bool(r.events),
                                        hits=r.hits, misses=r.misses, events=[e[:3] for e in r.events]))
                for c, t in zip(RATES, solver.clock.limits):
                    k, event = best_at(solver.rounds, t)
                    cpu, wall = solver.clock.times[t]
                    row = dict(info, method=solver.name, rep=rep, offset=solver.seed, c=c,
                               budget=t, cpu=cpu, wall=wall, rounds=sum(r.start < t for r in solver.rounds),
                               best_round=k, **evaluate(inst, solver.cfg, event))
                    if writer is None:
                        writer = csv.DictWriter(dest, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                journal.write(json.dumps(dict(log, rounds=history), allow_nan=False) + "\n")
                journal.flush()
                dest.flush()
                print(iid, rep, len(history), flush=True)
        check(next(groups, None) is None, "extra checkpoints")


def main():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        check(os.environ.get(var) == "1", var)
    verify_inputs()
    OUT.mkdir(exist_ok=False)
    log = {}
    try:
        replay(OUT, log)
    except Exception as exc:
        log.update(error=str(exc))
        with (OUT / "STOP.json").open("x", encoding="utf8") as f:
            json.dump(log, f, indent=2, allow_nan=False)
        print(json.dumps(log, allow_nan=False), flush=True)
        raise


if __name__ == "__main__":
    main()
