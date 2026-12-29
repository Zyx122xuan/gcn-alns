"""Independent T1 journal and selected-deployment audit, without search.

python -B results/v3_dev/audit_t1.py <run-directory> --workers 26
An optional --out path can be used on a checkout with an existing audit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if __name__ in ("__main__", "__mp_main__"):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from gcnalns.algorithms.rc_alns_b_v12 import round_seed
from gcnalns.core.recovery_ct import with_f2
from gcnalns.data.instance_builder import load_instance
from gcnalns.utils.provenance import file_hash
from results.v2_dev.panel_run import active_count, deployment
from results.v23_dev.verify_v23 import (
    count, number, require, restore, unique_object, verify_final as verify_old,
)
from results.v3_dev.verify_f2 import verify_final as verify_f2

BA = "BA-HEFT"
RA = ("RA-MOMA-F50", "RA-MOMA-F150")
SEARCH = ("V3", "V2.2-floor")
MODELS = {"main": "f2", "cross": "first_start"}
RATES = (0.1, 0.5, 2.)
EPS = 1e-9


def reject_constant(value):
    raise ValueError(f"non-finite JSON token {value}")


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)


def best(events, limit):
    """Input is chronological. Stable min retains the first event at equal price."""
    return min((e for e in events if e[0] <= limit), key=lambda e: e[1], default=None)


def check_events(events, end, *, strict=False, after=None):
    require(isinstance(events, list), "invalid event history")
    last, price = 0., math.inf
    for index, e in enumerate(events):
        require(isinstance(e, list) and len(e) == 3, "malformed event")
        t, cost, key = e
        require(number(t) and last <= t <= end and number(cost) and cost > 0
                and isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key), "event time, price or key")
        require(not strict or cost < price, "non-improving event")
        if after is not None and index:
            require(t >= after, "R1 before its start")
        last, price = t, cost


def check_rounds(record, limit):
    job = record["job"]
    method, rounds, history = job["method"], record["rounds"], record["history"]
    require(isinstance(rounds, list) and rounds and (len(rounds) == 1 or method != BA),
            "invalid round count")
    pos, previous, finding, j = 0, 0., True, 1
    for k, r in enumerate(rounds, 1):
        mode, seed = "ba_heft", job["offset"]
        if k > 1:
            seed = round_seed(job["iid"], job["offset"], j)
            mode = ("search" if method == "V3" else "find" if finding else
                    "hybrid" if j % 2 else "passive")
            j += 1
        require(all(count(r[name]) for name in ("k", "events", "iterations", "hits", "misses", "seed"))
                and (r["k"], r["mode"], r["seed"]) == (k, mode, seed), "round metadata")
        require(isinstance(r["r1"], list) and len(r["r1"]) == 2 and all(map(count, r["r1"]))
                and r["r1"][0] >= r["r1"][1], "round deletion counters")
        require(number(r["start"]) and number(r["end"]) and r["start"] < limit
                and previous <= r["start"] <= r["end"] <= record["cpu"], "round timing")
        batch = history[pos:pos+r["events"]]
        require(not batch or batch[0][0] >= r["start"], "event predates round")
        check_events(batch, r["end"], strict=True)
        if mode == "find" and batch:
            finding, j = False, 1
        previous, pos = r["end"], pos+r["events"]
    require(pos == len(history), "round event coverage")


def journal(record, n):
    """Validate times and reconstruct every winner, including both R1 protocols."""
    method = record["job"]["method"]
    limits = [round(c*n, 9) for c in RATES]
    elapsed, job_cpu = record["cpu"], record["job_cpu"]
    require(number(elapsed) and number(job_cpu) and 0 <= elapsed <= job_cpu
            and number(record["wall"]) and record["wall"] >= 0, "CPU accounting")
    history = record["history"]
    check_events(history, min(elapsed, limits[-1]), strict=method not in SEARCH)
    if method in RA:
        require(count(record["evaluations"]) and record["evaluations"] >= len(history)
                and count(record["generation"]) and "rounds" not in record, "evolution counters")
    else:
        check_rounds(record, limits[-1])
    require(isinstance(record["rows"], list) and len(record["rows"]) == 3, "raw observations")
    main = history[:1] if method == BA else history
    results = [(r, c, limit, best(main, limit))
               for r, c, limit in zip(record["rows"], RATES, limits)]
    streams = [history]
    if method in SEARCH:
        require(not any(k in record for k in ("r1_rows", "r1_history", "bonus_row")),
                "unexpected external R1")
        return results, streams
    require(isinstance(record["r1_rows"], list) and len(record["r1_rows"]) == 3, "R1 observations")
    if method == BA:
        require("r1_history" not in record and "bonus_row" not in record, "unexpected BA protocol")
        for r, c, limit in zip(record["r1_rows"], RATES, limits):
            results.append((r, c, limit, best(history, limit)))
    else:
        require(method in RA and isinstance(record["r1_history"], list)
                and isinstance(record["r1_stats"], list)
                and len(record["r1_history"]) == len(record["r1_stats"]) == 4, "RA protocol")
        extra = 0.
        for i, (row, events) in enumerate(zip([*record["r1_rows"], record["bonus_row"]],
                                                record["r1_history"])):
            free = i == 3
            c, limit = RATES[min(i, 2)], limits[min(i, 2)]
            start = limit if free else .9*limit
            cutoff = math.inf if free else limit
            check_events(events, cutoff, after=start, strict=True)
            require((events[0] if events else None) == best(history, start), "wrong R1 seed")
            stats = record["r1_stats"][i]
            require(count(stats["trials"]) and stats["trials"] >= len(events)-1
                    and type(stats["complete"]) is bool and number(stats["cpu"]) and stats["cpu"] >= 0,
                    "R1 branch accounting")
            if not events:
                require(not stats["complete"] and not stats["trials"] and stats["cpu"] == 0,
                        "R1 without a seed")
            else:
                require(events[-1][0] <= start + stats["cpu"] + EPS
                        and (stats["complete"] or start + stats["cpu"] + EPS >= cutoff),
                        "R1 elapsed CPU")
            extra += stats["cpu"]
            results.append((row, c, limit, best(events, cutoff)))
            streams.append(events)
        require(elapsed + extra <= job_cpu + EPS, "R1 outside job clock")
    return results, streams


def audit_record(record, inst, cfg):
    job = record["job"]
    n, model = record["n"], record["model"]
    require(type(n) is int and n > 0 and n == int(job["n"]) == inst.workflow.num_tasks
            and job["iid"] == inst.iid, "instance metadata")
    require(model in MODELS.values() and cfg.get("recovery.model", "first_start") == model,
            "wrong recovery model")
    require(job["method"] in SEARCH or model == "f2", "unexpected cross method")
    winners, streams = journal(record, n)
    archive = record["deployments"]
    require(isinstance(archive, dict), "invalid deployment archive")
    saved, prices = {}, {}
    verify = verify_f2 if model == "f2" else verify_old
    totals = Counter(jobs=1, rows=len(winners), deployments=len(archive), feasible_rows=0,
                     events=len(streams[0]), r1_improvements=0, r1_pairs_replayed=0)
    for row, c, limit, event in winners:
        require(number(row["c"]) and number(row["budget"]) and row["c"] == c
                and row["budget"] == limit and row["feasible"] is (event is not None),
                "cutoff or feasibility")
        if event is None:
            require(row["cost"] is None and all(row.get(k) is None for k in
                    ("solution", "found_cpu", "active")), "payload without a feasible winner")
            continue
        t, price, key = event
        require(number(row["found_cpu"]) and row["found_cpu"] == t and row["solution"] == key
                and number(row["cost"]) and abs(row["cost"]-price) <= EPS and key in archive,
                "winner mismatch")
        if key not in saved:
            sol = restore(archive[key])
            require(deployment(sol) == key, "deployment hash")
            saved[key] = sol
            prices[key] = verify(inst, sol, cfg)["cost"]
        require(type(row["active"]) is int and row["active"] == active_count(saved[key]),
                "active replica count")
        require(abs(row["cost"]-prices[key]) <= EPS, "replayed price")
        totals["feasible_rows"] += 1
    require(saved.keys() == archive.keys(), "unexpected deployment")
    for j, stream in enumerate(streams):
        previous = None
        for _, price, key in stream:
            sol = saved.get(key)
            if sol is not None:
                require(abs(price-prices[key]) <= EPS, "event price differs from replay")
            if j or job["method"] == BA:
                if sol is not None and previous is not None:
                    # Non-selected intermediates have identities but no payload.
                    require(all(previous.placement[i][:len(v)] == v for i, v in sol.placement.items())
                            and active_count(sol) < active_count(previous), "not a backup deletion")
                    totals["r1_pairs_replayed"] += 1
                if sol is not None:
                    previous = sol
        if j or job["method"] == BA:
            totals["r1_improvements"] += max(0, len(stream)-1)

    reassessment = None
    if model == "first_start":
        event = winners[2][-1]
        reassessment = dict(iid=job["iid"], method=job["method"], offset=job["offset"],
                            feasible=False, cost=None)
        if event is not None:
            f2 = verify_f2(inst, saved[event[2]], with_f2(cfg), allow_infeasible=True)
            if f2["feasible"]:
                reassessment.update(feasible=True, cost=f2["cost"])
    return totals, reassessment


def audit_job(item):
    from results.v3_dev.run_t1 import configs
    phase, record = item
    j = record["job"]
    try:
        _, cfg = configs(phase)
        inst = load_instance(ROOT / j["path"], cfg)
        totals, reassessment = audit_record(record, inst, cfg)
        return j["method"], totals, reassessment, record["job_cpu"]
    except Exception as exc:
        raise ValueError(f"{j['iid']} {j['method']} {j['offset']}: {exc}") from exc


def key(job):
    return job["iid"], job["method"], job["offset"]


def records(path, phase, jobs):
    expected = {key(j): j for j in jobs}
    require(len(expected) == len(jobs), "duplicated expected jobs")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            record = parse(line)
            j = record["job"]
            require(type(j["offset"]) is int and expected.pop(key(j), None) == j,
                    f"duplicate, unregistered or mismatched job {key(j)}")
            require(record["model"] == MODELS[phase], "incorrect run phase")
            yield phase, record
    require(not expected, f"missing {len(expected)} jobs")


def audit(directory, workers):
    from results.v3_dev.run_t1 import make_jobs, provenance
    path, meta_path = directory/"panel.jsonl.gz", directory/"execution.json"
    before = meta_path.read_bytes()
    meta = parse(before)
    sha = file_hash(path)
    phase, pilot = meta["phase"], meta["pilot"]
    require(phase in MODELS and type(pilot) is bool and meta["model"] == MODELS[phase],
            "invalid execution mode")
    require(sha == meta["panel_sha256"], "panel checksum")
    head = meta["provenance"]["head"]
    require(isinstance(head, str) and re.fullmatch("[0-9a-f]{40}", head)
            and provenance(head) == meta["provenance"], "unrecognized source provenance")
    jobs = make_jobs(phase)
    if pilot:
        jobs = jobs[:26]
    expected = 26 if pilot else (3120 if phase == "main" else 1440)
    require(type(meta["jobs"]) is int and meta["jobs"] == len(jobs) == expected
            and type(meta["workers"]) is int and meta["workers"] > 0, "invalid execution counts")
    counts, summary, old, cpu = Counter(), defaultdict(Counter), [], []
    with mp.get_context("spawn").Pool(workers) as pool:
        for method, totals, reassessment, seconds in pool.imap_unordered(
                audit_job, records(path, phase, jobs)):
            counts.update(totals)
            summary[method].update(totals)
            cpu.append(seconds)
            if reassessment is not None:
                old.append(reassessment)
            if counts["jobs"] % 100 == 0:
                print(f"Audited {counts['jobs']}/{expected}", flush=True)
    require(counts["jobs"] == expected and len(old) == (expected if phase == "cross" else 0),
            "incomplete audit")
    if not pilot:
        require(counts["rows"] == (15840 if phase == "main" else 4320), "observation count")
    require(number(meta["job_cpu_hours"]) and abs(math.fsum(cpu)/3600-meta["job_cpu_hours"]) <= EPS,
            "incorrect aggregate CPU hours")
    require(file_hash(path) == sha and meta_path.read_bytes() == before, "run changed during audit")
    report = dict(passed=True, model=MODELS[phase], phase=phase, pilot=pilot, panel_sha256=sha,
                  head=head, summary=summary, tolerance=EPS, **counts)
    if phase == "cross":
        report["reassessed"] = sorted(old, key=key)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=26)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("positive workers required")
    destination = args.out or args.directory/"audit.json"
    report = audit(args.directory, args.workers)
    if destination.exists():
        require(parse(destination.read_bytes()) == report, "existing report disagrees with recomputation")
    else:
        with destination.open("x", encoding="utf8", newline="\n") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("summary", "reassessed")}))


if __name__ == "__main__":
    main()
