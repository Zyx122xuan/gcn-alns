"""Only the unmodified real-medium training-window instances from both v5 studies."""
from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import random
import socket
import time
import traceback
from bisect import bisect_right
from collections import defaultdict

from ..algorithms.rc_alns_b import RCALNSBudget, best_at
from ..algorithms.registry import get_scheduler
from ..config import FROZEN_CONFIG_PATH, REPO_ROOT, load_config
from ..utils.provenance import content_hash, file_hash, json_safe
from .budget_panel import CONFIG_SHA, RATES, check, exact, fresh
from .run_budget_v2 import TimedExact, search
from .run_budget_v2b import evaluate, physical_cores

DEST = REPO_ROOT / "results/budget_v2c_real_medium_dev"
V5 = REPO_ROOT / "results/real_v1/v5"
OLD = REPO_ROOT / "results/budget_v2b_dev"
BASE = V5 / "supplement/real_medium"
CAL = OLD / "state_audit/shuffled/calibration.json"
INPUTS = {
    FROZEN_CONFIG_PATH: CONFIG_SHA,
    BASE / "inputs.json": "b57d616e4be916bd610a5e4ff43745b5aa0546dbdf2d3f5fb04ed0937d25b4d9",
    V5 / "ccr/inputs.json": "2406a64ef299a5150b99f7301122a73ef2d504f85b53c3ac4c45c57335b31436",
    V5 / "removal/runs.csv": "dc778b379ea20e4fc9990c0b69dd73f79d8226a4631d41ccc580b5a7772e2f53",
    OLD / "combined.csv": "197d3c2331a3f6b356f5500c48431e87fbf0671f8550af8a72e6f6859d664f2b",
    CAL: "c51d8435c593c6d767c7e83518caba8fcf1cd140bc888fc84a6c50c81aca719f",
}
RC, EXACT, RA = METHODS = ("RC-ALNS-B", "RA-MOMA-exact", "Reactive-Only+RA")
SLAS = ("tight", "medium", "loose")
WORKERS = 26
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def write_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(json_safe(obj), f, indent=2, ensure_ascii=False, allow_nan=False)


def verify_inputs():
    for path, sha in INPUTS.items():
        check(file_hash(path) == sha, "input hash", path)


def sample(pool):
    strata = defaultdict(list)
    for entry in pool:
        strata[entry["workflow"], entry["sla"]].append(entry)
    check(len(strata) == 15 and {s for _, s in strata} == set(SLAS)
          and all(len(s) == 9 for s in strata.values()), "strata")
    rng = random.Random(2026)
    return [r for key in sorted(strata)
            for r in rng.sample(sorted(strata[key], key=lambda x: x["iid"]), 3)]


def panel():
    def raw(r):
        return r["group"] == "real_medium" and r["tag"] == "raw"
    ccr = {r["iid"]: r for r in json.loads((V5/"ccr/inputs.json").read_bytes())["entries"] if raw(r)}
    with (V5/"removal/runs.csv").open(encoding="utf8") as f:
        removal = {(r["iid"], r["sha"], r["workflow"], r["sla"]) for r in csv.DictReader(f) if raw(r)}
    pool = json.loads((BASE/"inputs.json").read_bytes())["entries"]
    check(len(ccr) == len(removal) == len(pool) == len({x["iid"] for x in pool}) == 135, "sources")
    for r in pool:
        iid = r["iid"]
        check(iid.startswith("dev100_") and iid.endswith("_real") and r["group"] == "real_medium"
              and all(ccr[iid][key] == val for key, val in r.items())
              and (iid, r["sha"], r["workflow"], r["sla"]) in removal, "identity", iid)
        path = (BASE / "instances" / (iid+".json")).resolve()
        check(path.parent == (BASE/"instances").resolve() and
              path.relative_to(REPO_ROOT).as_posix() == r["path"] and
              file_hash(path) == r["sha"], "allowlist", iid)
        data = json.loads(path.read_bytes())
        m = data["meta"]
        check(m["role"] == "train" and m["purpose"] == "supplement_development"
              and m["scale"] == "medium" and m["seed"] == r["seed"] and 3100000 <= m["seed"] <= 3100044
              and m["workflow_type"] == r["workflow"] and m["sla_scenario"] == r["sla"]
              and data["iid"] == iid and len(data["tasks"]) == r["tasks"]
              and content_hash([m["window"], m["machine_ids"]]) == r["snapshot"], "training role", iid)
    return pool, sample(pool)


class CountedExact(TimedExact):
    """Read-only snapshots of the exact verifier counters at individual boundaries."""
    def _eval(self, ind):
        value = super()._eval(ind)
        self.counts.append((time.process_time()-self.clock.start, self.verifier.verification_hits,
                            self.verifier.verification_misses))
        return value


def rc_rows(inst, cfg, seed):
    solver = RCALNSBudget(cfg, seed)
    solver.schedule(inst)
    rounds = [dict(k=r.k, seed=r.seed, start=r.start, end=r.end, iterations=r.iterations,
                   hits=r.hits, misses=r.misses, completed=r.final is not None, feasible=bool(r.events),
                   events=[dict(cpu=e[0], wall=e[1], cost=e[2], step=e[4]) for e in r.events])
              for r in solver.rounds]
    rows = []
    for c, limit in zip(RATES, solver.clock.limits):
        k, event = best_at(solver.rounds, limit)
        cpu, wall = solver.clock.times[limit]
        result = evaluate(inst, cfg, event)
        rows.append(dict(c=c, budget=limit, cpu=cpu, wall=wall, best_round=k,
                         rounds=sum(r.start < limit for r in solver.rounds),
                         iterations=bisect_right(solver.iterations, limit),
                         cache_hits=bisect_right(solver.hits, limit),
                         full_verifications=bisect_right(solver.misses, limit), **result))
    return rows, dict(rounds=rounds)


def exact_rows(inst, cfg, seed):
    solver = CountedExact(cfg, seed=seed)
    solver.counts = []
    rows, events = [], []
    for sol, timing in search(inst, solver, events):
        post = exact(inst, sol, cfg)
        if timing["completed"]:
            check(post["feasible"] == sol.meta["found_feasible"], "exact final")
        _, hits, misses = next((v for v in reversed(solver.counts) if v[0] <= timing["budget"]),
                              (0., 0, 0))
        rows.append(dict(timing, cpu=timing["search_cpu"], wall=timing["search_wall"],
                         iterations=max(0, timing["generation"]), cache_hits=hits,
                         full_verifications=misses, **post))
    check(solver.verifier._verification_cache is None, "cache lifetime")
    return rows, dict(events=events)


def reactive_rows(inst, cfg, seed):
    solver = get_scheduler(RA)(cfg, seed=seed)
    tc, tw = time.process_time(), time.perf_counter()
    sol = solver.schedule(inst)
    cpu, wall = time.process_time()-tc, time.perf_counter()-tw
    repair, post = solver.repair, exact(inst, sol, cfg)
    check((repair.feasible, repair.cost, repair.r_max, repair.c_base) ==
          (post["feasible"], post["cost"], post["r_max"], post["c_base"]), "RA final")
    return [dict(c=c, budget=None, cpu=cpu, wall=wall, iterations=0, cache_hits=0,
                 full_verifications=repair.verify_calls, ra_reason=repair.reason,
                 ra_accepted=repair.accepted, **post) for c in RATES], {}


def job(task):
    entry, method, rep = task
    iid, offset = entry["iid"], 300+rep
    check(all(os.environ[k] == "1" for k in THREADS), "thread count")
    info = dict(iid=iid, sha=entry["sha"], workflow=entry["workflow"], sla=entry["sla"],
                n=entry["tasks"], method=method, rep=rep, offset=offset, workers=WORKERS)
    try:
        inst = fresh(dict(entry, path=REPO_ROOT / entry["path"]))
        cfg = load_config(FROZEN_CONFIG_PATH)
        rows, history = {RC: rc_rows, EXACT: exact_rows, RA: reactive_rows}[method](inst, cfg, offset)
        return dict(info, rows=rows, **history)
    except Exception:
        return dict(info, error=traceback.format_exc())


def main():
    verify_inputs()
    calibration = json.loads(CAL.read_bytes())
    check(calibration["machine"] == content_hash([socket.gethostname(), physical_cores()])
          and calibration["workers"] == WORKERS, "calibrated machine")
    for k in THREADS:
        os.environ[k] = "1"
    pool, selected = panel()
    todo = [(e, m, r) for e in selected for m in METHODS for r in range(3)]
    random.Random(2026).shuffle(todo)
    DEST.mkdir(exist_ok=False)
    write_csv(DEST/"panel.csv", selected)
    write_csv(DEST/"exclude_real_medium.csv", pool)
    write_csv(DEST/"dispatch.csv", [dict(iid=e["iid"], method=m, rep=r, offset=300+r)
                                    for e, m, r in todo])
    sha = file_hash(DEST/"panel.csv")
    print("panel", sha, "jobs", len(todo), "workers", WORKERS, flush=True)
    start = time.perf_counter()
    with (DEST/"journal.jsonl").open("x", encoding="utf8", newline="\n") as f, mp.Pool(WORKERS) as workers:
        for i, output in enumerate(workers.imap_unordered(job, todo), 1):
            if "error" in output:
                write_json(DEST/"STOP.json", output)
                raise RuntimeError(output)
            f.write(json.dumps(json_safe(output), allow_nan=False, separators=(",", ":"))+"\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(i, output["iid"], round(time.perf_counter()-start, 1), flush=True)
    write_json(DEST/"execution.json", dict(wall=time.perf_counter()-start, panel_sha=sha,
                                          jobs=len(todo), workers=WORKERS, threads=1, seed=2026))


if __name__ == "__main__":
    main()
