"""Audit the T2 development ablation without repeating any search.

python -B results/v3_dev/ablation/audit.py <run-directory> --workers 26
Re-running the command compares the entire report against an existing audit.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import gzip
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
if __name__ in ("__main__", "__mp_main__"):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from gcnalns.algorithms.rc_alns_b_v12 import round_seed
from gcnalns.data.instance_builder import load_instance
from gcnalns.utils.provenance import file_hash
from results.v2_dev.panel_run import active_count, deployment
from results.v23_dev.verify_v23 import count, number, require, restore
from results.v3_dev.analyze_t1 import inputs
from results.v3_dev.audit_t1 import EPS, RATES, best, check_events, key, parse
from results.v3_dev.run_t1 import configs
from results.v3_dev.verify_f2 import verify_final

METHODS = ("Full", "no_exact", "no_joint", "no_few", "no_feedback", "no_guide",
           "no_seed", "no_restart", "passive_only", "no_r1")
OFFSETS = (973, 974, 975)
COUNTERS = {"quick", "estimated", "pooled", "positive", "penalized", "few", "violated",
            "joint", "promote", "joint_rejections", "inner_restarts", "r1_started",
            "pool_simulations", "steps"}


def controls(method):
    """Construct the intended intervention independently of the runner."""
    require(method in METHODS, "unknown method")
    flags = {name: method != "no_"+name for name in
             ("exact", "joint", "few", "feedback", "guide", "restart", "r1")}
    return dict(flags, model="f2", seed=method not in ("no_seed", "passive_only"),
                m_max=1 if method == "passive_only" else 2,
                inner_limit=0 if method == "no_restart" else 2)


def check_controls(r, expected):
    observed = r["switches"]
    require(observed == expected and all(type(observed[k]) is type(v) for k, v in expected.items()),
            "round switches")
    c = r["counters"]
    require(isinstance(c, dict) and c.keys() == COUNTERS and all(map(count, c.values())),
            "round counters")
    require(c["r1_started"] <= int(expected["r1"]), "unexpected R1 start")
    attempts = r["r1"][0]
    require(not attempts or (c["r1_started"] and expected["m_max"] == 2 and r["events"]),
            "unexpected R1 attempt")
    require(c["inner_restarts"] <= expected["inner_limit"], "too many inner restarts")
    if r["mode"] == "ba_heft":
        require(not r["iterations"] and not any(c[k] for k in COUNTERS - {"r1_started"}),
                "search in BA round")
        require(expected["r1"] or r["events"] <= 1, "multiple unpruned BA events")
    else:
        require(c["steps"] in (r["iterations"], r["iterations"]+1) and c["steps"] <= 1000,
                "iteration accounting")
        require(c["few"] + c["violated"] <= c["steps"] and
                c["joint"] + c["promote"] <= c["steps"] and
                c["joint_rejections"] <= c["joint"], "operator counts")
        require((expected["few"] or not c["few"]) and (expected["joint"] or not c["joint"])
                and (expected["guide"] or not (c["violated"] + c["promote"])), "disabled operator")
        require(c["quick"] >= 1+c["steps"]-c["joint_rejections"]+c["inner_restarts"],
                "missing evaluations")
        require(c["estimated"] == (0 if expected["exact"] else c["quick"]), "estimation gate")
        require(c["positive"] <= c["pooled"] and
                c["penalized"] == (c["positive"] if expected["feedback"] else 0),
                "feedback accounting")


def journal(record, expected):
    """Recover each cutoff winner using the chronological log, including ties."""
    limit = round(RATES[-1]*record["n"], 9)
    job = record["job"]
    elapsed, cpu = record["cpu"], record["job_cpu"]
    require(number(elapsed) and number(cpu) and 0 <= elapsed <= cpu
            and number(record["wall"]) and record["wall"] >= 0, "CPU accounting")
    history, rounds = record["history"], record["rounds"]
    require(isinstance(rounds, list) and rounds, "missing rounds")
    require(not any(k in record for k in ("r1_rows", "r1_history", "bonus_row")), "external R1")
    check_events(history, min(elapsed, limit))
    searches = len(rounds)-int(expected["seed"])
    require(expected["restart"] or searches <= 1, "outer restart disabled")
    require(elapsed >= limit or (not expected["restart"] and searches == 1), "early termination")
    pos, previous = 0, 0.
    tally = Counter()
    for k, r in enumerate(rounds, 1):
        seeded = k == 1 and expected["seed"]
        mode = "ba_heft" if seeded else "search"
        seed = (job["offset"] if seeded else
                round_seed(job["iid"], job["offset"], k-int(expected["seed"])))
        require(all(count(r[name]) for name in ("k", "events", "iterations", "hits", "misses", "seed"))
                and (r["k"], r["mode"], r["seed"]) == (k, mode, seed), "round metadata")
        require(isinstance(r["r1"], list) and len(r["r1"]) == 2 and all(map(count, r["r1"]))
                and r["r1"][0] >= r["r1"][1], "round deletion counts")
        require(number(r["start"]) and number(r["end"]) and r["start"] < limit
                and previous <= r["start"] <= r["end"] <= elapsed, "round timing")
        check_controls(r, expected)
        tally.update(r["counters"])
        batch = history[pos:pos+r["events"]]
        require(not batch or batch[0][0] >= r["start"], "event predates round")
        check_events(batch, r["end"], strict=True)
        if seeded and batch:
            # At the inclusive cutoff an event may have been stored immediately
            # before Cutoff prevented the caller incrementing its deletion count.
            delta = len(batch)-1-r["r1"][1]
            require(delta == 0 or (delta == 1 and batch[-1][0] == limit), "BA deletion history")
        previous, pos = r["end"], pos+r["events"]
    require(pos == len(history), "round event coverage")
    rows = record["rows"]
    require(isinstance(rows, list) and len(rows) == len(RATES), "missing budgets")
    limits = [round(c*record["n"], 9) for c in RATES]
    return tally, [(row, c, cap, best(history, cap)) for row, c, cap in zip(rows, RATES, limits)]


def audit_record(record, inst, cfg):
    j, n = record["job"], record["n"]
    require(type(n) is int and n > 0 and n == int(j["n"]) == inst.workflow.num_tasks
            and j["iid"] == inst.iid and type(j["offset"]) is int and j["offset"] in OFFSETS,
            "instance metadata")
    require(cfg.get("recovery.model") == record["model"] == "f2", "wrong model")
    expected = controls(j["method"])
    counters, winners = journal(record, expected)
    archive = record["deployments"]
    require(isinstance(archive, dict), "deployment archive")
    totals = Counter(jobs=1, rows=len(winners), deployments=len(archive), feasible_rows=0,
                     events=len(record["history"]), rounds=len(record["rounds"]))
    saved, prices = {}, {}
    for row, c, limit, event in winners:
        require(number(row["c"]) and number(row["budget"]) and row["c"] == c
                and row["budget"] == limit and row["feasible"] is (event is not None),
                "cutoff or feasibility")
        if event is None:
            require(row["cost"] is None and all(row.get(k) is None for k in
                    ("solution", "found_cpu", "active")), "payload without a feasible winner")
            continue
        t, price, digest = event
        require(number(row["found_cpu"]) and row["found_cpu"] == t and row["solution"] == digest
                and number(row["cost"]) and abs(row["cost"]-price) <= EPS and digest in archive,
                "winner mismatch")
        if digest not in saved:
            sol = restore(archive[digest])
            require(deployment(sol) == digest, "deployment hash")
            if expected["m_max"] == 1:
                require(all(len(ks) == 1 for ks in sol.placement.values()) and not active_count(sol),
                        "passive_only backup")
            saved[digest] = sol
            prices[digest] = verify_final(inst, sol, cfg)["cost"]
        require(count(row["active"]) and row["active"] == active_count(saved[digest]), "active count")
        require(abs(prices[digest]-row["cost"]) <= EPS, "replayed price")
        totals["feasible_rows"] += 1
    require(saved.keys() == archive.keys(), "unexpected deployment")
    for _, price, digest in record["history"]:
        if digest in prices:
            require(abs(prices[digest]-price) <= EPS, "event price differs from replay")
    return totals, counters


def audit_job(record):
    j = record["job"]
    try:
        _, cfg = configs("main")
        inst = load_instance(ROOT / j["path"], cfg)
        counts, counters = audit_record(record, inst, cfg)
        return j["method"], counts, counters, record["job_cpu"]
    except Exception as exc:
        raise ValueError(f"{j['iid']} {j['method']} {j['offset']}: {exc}") from exc


def records(path, jobs):
    expected = {key(j): j for j in jobs}
    require(len(expected) == len(jobs), "duplicated expected jobs")
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for line in stream:
            r = parse(line)
            j = r["job"]
            require(type(j["offset"]) is int and expected.pop(key(j), None) == j,
                    f"duplicate, unregistered or mismatched job {key(j)}")
            yield r
    require(not expected, f"missing {len(expected)} jobs")


def expected_jobs(pilot):
    from results.v3_dev.ablation.run import make_jobs, pilot_jobs
    registered = {key(j): j for j in
                  (dict(row, method=m, offset=o) for row in inputs()["full"].values()
                   for m in METHODS for o in OFFSETS)}
    jobs = make_jobs()
    require(len(jobs) == len(registered) == 7200 and {key(j): j for j in jobs} == registered,
            "expected full panel")
    if not pilot:
        return jobs
    sample = pilot_jobs(jobs)
    freq = Counter(x["method"] for x in sample)
    require(len(sample) == 26 and all(freq[m] >= 2 for m in METHODS)
            and all(registered[key(j)] == j for j in sample), "pilot coverage")
    return sample


def audit(directory, workers):
    from results.v3_dev.ablation.run import provenance
    path, meta_path = directory/"panel.jsonl.gz", directory/"execution.json"
    before = meta_path.read_bytes()
    meta = parse(before)
    sha = file_hash(path)
    pilot = meta["pilot"]
    require(type(pilot) is bool and meta["model"] == "f2", "invalid execution mode")
    require(sha == meta["panel_sha256"], "panel checksum")
    require(meta["methods"] == list(METHODS) and meta["offsets"] == list(OFFSETS)
            and meta["rates"] == list(RATES), "execution design")
    head = meta["provenance"]["head"]
    require(isinstance(head, str) and re.fullmatch("[0-9a-f]{40}", head)
            and provenance(head) == meta["provenance"], "unrecognized source provenance")
    jobs = expected_jobs(pilot)
    expected = 26 if pilot else 7200
    require(count(meta["jobs"]) and meta["jobs"] == len(jobs) == expected
            and count(meta["workers"]) and meta["workers"] > 0, "invalid execution counts")
    require(number(meta["wall_seconds"]) and meta["wall_seconds"] > 0
            and datetime.fromisoformat(meta["started_utc"]) <= datetime.fromisoformat(meta["finished_utc"]),
            "execution timing")
    totals, summary, counters = Counter(), defaultdict(Counter), defaultdict(Counter)
    cpu = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for method, counts, observed, seconds in pool.imap_unordered(audit_job, records(path, jobs)):
            totals.update(counts)
            summary[method].update(counts)
            counters[method].update(observed)
            cpu.append(seconds)
            if totals["jobs"] % 100 == 0:
                print(f"Audited {totals['jobs']}/{expected}", flush=True)
    require(totals["jobs"] == expected and totals["rows"] == expected*3, "incomplete audit")
    require(number(meta["job_cpu_hours"]) and abs(math.fsum(cpu)/3600-meta["job_cpu_hours"]) <= EPS,
            "aggregate CPU hours")
    require(file_hash(path) == sha and meta_path.read_bytes() == before, "run changed during audit")
    return dict(passed=True, model="f2", pilot=pilot, panel_sha256=sha, head=head,
                summary=summary, counters=counters, tolerance=EPS, **totals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=26)
    args = p.parse_args()
    if args.workers < 1:
        p.error("positive workers required")
    target = args.out or args.directory/"audit.json"
    result = audit(args.directory, args.workers)
    if target.exists():
        require(parse(target.read_bytes()) == result, "existing report disagrees with recomputation")
    else:
        with target.open("x", encoding="utf8", newline="\n") as f:
            json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps({k:v for k, v in result.items() if k not in ("summary", "counters")}))


if __name__ == "__main__":
    main()
