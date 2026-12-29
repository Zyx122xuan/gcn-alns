"""Paired audit of full F2, exact pruning and first-violation rejection.

python -B results/v3_dev/bench_f2.py

The sample, offset and ordering are exactly those of T0 overhead.json.
Single process. Runs no search. The only output is preflight/speed.json.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from results.v3_dev.verify_f2 import (archive_jobs, require, same, T0, dev, restore,
                                     load_config, load_instance, get_factory, ct)
from gcnalns.core.recovery import verify
from gcnalns.core.verify_v11 import priority
from gcnalns.utils.provenance import file_hash

CFG = ct.with_f2(load_config(dev.V12_CONFIG))
KINDS = ("unpruned", "layered", "early")
SAMPLE_SHA = "2409c8a9b8e080d5f0b052ea33c17f0b95facfe118ff77d56ab37c524a2c99bc"
MIN_CPU_NS = 62_500_000  # four 15.625 ms Windows clock ticks, per pass


def sample():
    raw = (T0 / "overhead.json").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == SAMPLE_SHA, "T0 timing sample checksum")
    source = json.loads(raw)
    ids = source["ids"]
    require(len(set(ids)) == len(ids) == 45 and source["offset"] == 960, "sample size")
    cases = {j["iid"]: (j, payload, row) for j, payload, row, _ in archive_jobs()
             if j["offset"] == 960 and j["iid"] in ids}
    require(len({(j["group"], j["sla"], j["workflow"]) for j, _, _ in cases.values()})
            == len(cases) == 45, "strata")
    for iid in ids:
        j, payload, row = cases[iid]
        sol = restore(payload)
        require(dev.deployment(sol) == row["deployment"], "deployment digest")
        yield load_instance(ROOT / j["path"], CFG), sol, row


def unpruned(inst, sol, base, factory, cfg, faults, pool, r_eff, *, reference=False):
    """Change only the event enumeration. All three paths use replay_fast."""
    require(pool is None and not reference, "wrong exhaustive verifier")
    c = ct.Context(inst, sol, base, factory, cfg)
    ends = [None]*len(faults)
    for pos in priority(sol, faults, None):
        f = faults[pos]
        ends[pos] = (ct.simulate_all_times(c, f.k, ct.replay_fast) if f.kind == "node"
                     else ct.simulate(c, f, ct.replay_fast))
    return ends


def engine(kind):
    return patch.object(ct, "all_ends", unpruned) if kind == "unpruned" else nullcontext()


def run(inst, sol, kind):
    # New factory, base schedule, context and an empty priority pool per call.
    return verify(inst, sol, get_factory(inst, CFG), CFG, feasibility_only=(kind == "early"))


def check(result, expected, kind):
    require(result.feasible == expected.feasible, "eligibility mismatch")
    if kind == "early" and not expected.feasible:
        require(getattr(result, "feasibility_only", False), "expected a negative certificate")
        return
    require(result.n_faults == expected.n_faults
            and result.per_fault_cmax.keys() == expected.per_fault_cmax.keys(),
            "incomplete fault map")
    for label, value in expected.per_fault_cmax.items():
        same(result.per_fault_cmax[label], value, label)
        same(result.per_fault[label], expected.per_fault[label], label)
    for name in ("c_base", "c_worst", "r_eff", "r_max", "recovery_cost"):
        same(getattr(result, name), getattr(expected, name), name)


def trace(inst, sol, kind):
    """Collect the actual event set once, with instrumentation outside timings."""
    visits = {}
    kernel = ct.replay_fast

    def record(c, t, **kw):
        name = next(x for x in ("node", "copy", "link") if kw.get(x) is not None)
        key = (name, kw[name], t)
        require(key not in visits, "duplicate event")
        visits[key] = kernel(c, t, **kw)
        return visits[key]

    # The optional replay argument of simulate is bound at definition time.
    # Wrap that binding too, so calls for copies and links are counted.
    require(ct.simulate.__defaults__ == (kernel,), "unexpected replay default")
    with engine(kind), patch.object(ct, "replay_fast", record), \
            patch.object(ct.simulate, "__defaults__", (record,)):
        result = run(inst, sol, kind)
    return result, visits


def warmup(inst, sol, row):
    expected, visits = trace(inst, sol, "unpruned")
    same(expected.c_worst, row["worst_cmax"]["F2"], "T0 peak")
    require(expected.feasible == row["ok"]["F2"], "T0 eligibility")
    counts = {}
    for kind in KINDS:
        if kind == "unpruned":
            observed = visits
        else:
            result, observed = trace(inst, sol, kind)
            check(result, expected, kind)
            require(observed.keys() <= visits.keys(), "unexpected probe")
            for key, value in observed.items():
                same(value, visits[key], key)
        sums = Counter(key[0] for key in observed)
        counts[kind] = dict(node=sums["node"], task=sums["copy"], link=sums["link"],
                            total=len(observed), skipped=len(visits)-len(observed))
    require(counts["unpruned"]["node"] == row["counts"]["F2_points"]
            and counts["unpruned"]["link"] == len(expected.by_kind["link"])
            and counts["unpruned"]["task"] == len(expected.by_kind["task"]),
            "incomplete event tracking")
    if expected.feasible:
        require(counts["early"] == counts["layered"], "early exit on a feasible case")
    return expected, counts


def measure(inst, sol, expected, kind):
    gc.collect()
    results = []
    with engine(kind):
        wall0 = perf_counter_ns()
        cpu0 = process_time_ns()
        while True:
            results.append(run(inst, sol, kind))
            used = process_time_ns()-cpu0
            if used >= MIN_CPU_NS:
                break
        wall = perf_counter_ns()-wall0
    for result in results:
        check(result, expected, kind)
    return dict(calls=len(results), cpu_ns=used, wall_ns=wall)


def paired(inst, sol, row, number):
    expected, visits = warmup(inst, sol, row)
    passes = defaultdict(list)
    # Two opposite sequences, rotating the first method across strata.
    k = number % len(KINDS)
    first = KINDS[k:] + KINDS[:k]
    for kind in (*first, *reversed(first)):
        passes[kind].append(measure(inst, sol, expected, kind))
    means = {}
    for kind, calls in passes.items():
        n = sum(v["calls"] for v in calls)
        means[kind] = {unit: sum(v[unit+"_ns"] for v in calls)/n/1e9
                       for unit in ("cpu", "wall")}
    return dict(iid=inst.iid, group=row["group"], sla=row["sla"], deployment=row["deployment"],
                feasible=bool(expected.feasible), events=visits, first_pass=first, passes=passes,
                seconds_per_call=means)


def summary(rows):
    if not rows:
        return None
    out = dict(n=len(rows), feasible=sum(r["feasible"] for r in rows))
    for kind in KINDS:
        times = [r["seconds_per_call"][kind] for r in rows]
        cpu = [t["cpu"] for t in times]
        reference = [r["seconds_per_call"]["unpruned"]["cpu"] for r in rows]
        events = Counter()
        for r in rows:
            events.update(r["events"][kind])
        out[kind] = dict(cpu_seconds_median=median(cpu),
                         wall_seconds_median=median(t["wall"] for t in times),
                         paired_cpu_speedup_median=median(a/b for a, b in zip(reference, cpu)),
                         sum_of_case_means_cpu_speedup=sum(reference)/sum(cpu),
                         timed_calls=sum(p["calls"] for r in rows for p in r["passes"][kind]),
                         events_per_single_sweep=dict(events))
    return out


def main():
    require(CFG["verifier_impl"] == "v1.1" and CFG.get("recovery.model") == "f2",
            "wrong verifier configuration")
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "preflight/speed.json")
    output = parser.parse_args().out
    require(not output.exists(), "speed report already exists")
    src = ROOT / "src/gcnalns/core"
    hashes = {name:file_hash(src / name) for name in
              ("recovery.py", "recovery_ct.py", "schedule_eval.py", "fault_set.py")}
    rows = []
    for n, (inst, sol, row) in enumerate(sample(), 1):
        rows.append(paired(inst, sol, row, n-1))
        if n % 5 == 0:
            print(f"Verified and timed {n}/45", flush=True)
    require(all(file_hash(src / name) == h for name, h in hashes.items()), "source changed")
    data = dict(sample="T0 overhead.json", sample_sha256=SAMPLE_SHA, offset=960,
                source_sha256=hashes, workers=1, min_cpu_ns_per_pass=MIN_CPU_NS,
                description="Fresh complete verify calls. Same replay_fast. Two mirrored passes "
                            "per deployment. Event logging in a separate untimed sweep. "
                            "Early exits provide feasibility only on rejected deployments. "
                            "Speedup ratios use unpruned F2 CPU time as numerator.",
                all=summary(rows), by_decision={str(v): summary([r for r in rows if r["feasible"] == v])
                                               for v in (True, False)},
                by_group={g: summary([r for r in rows if r["group"] == g])
                          for g in sorted({r["group"] for r in rows})},
                deployments=rows)
    output.parent.mkdir(exist_ok=True)
    with output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(json.dumps(data["all"]))


if __name__ == "__main__":
    main()
