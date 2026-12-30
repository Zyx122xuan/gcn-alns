"""Reconstruct pilot winners and replay saved F4.2 deployments without running a search."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import platform
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = ROOT / "results/v32_dev/pilot_f42_01"
METHODS = {"v32": "RC-ALNS-v3.2", "v33": "RC-ALNS-v3.3", "v33_refresh": "RC-ALNS-v3.3 (refresh)"}
sys.path.insert(0, str(ROOT / "src"))

from gcnalns.config import load_f42_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.fault_set import build_fault_set
from gcnalns.core.model import Solution
from gcnalns.core.recovery_f4 import EPS, verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import instance_to_dict, load_instance
from gcnalns.data.links import get_factory
from gcnalns.utils.provenance import content_hash, file_hash, json_safe, write_manifest


def read(path):
    return json.loads(path.read_bytes())


def manifest():
    plan = read(HERE / "manifest.json")
    old = read(PRIOR / "manifest.json")
    assert plan["previous_sha"] == file_hash(PRIOR / "manifest.json")
    assert plan["prior_runs_sha"] == file_hash(PRIOR / "runs.csv")
    assert plan["config_hash"] == old["config_hash"] == content_hash(load_f42_config().data)
    assert plan["rates"] == old["rates"] == [.1, .5, 2.] and plan["methods"] == METHODS
    assert plan["python"] == platform.python_version()
    files = [*sorted((ROOT / "src/gcnalns").rglob("*.py")), ROOT / "config/dev/rc_alns_v2.yaml",
             HERE / "run_pilot.py"]
    assert plan["code"] == {p.relative_to(ROOT).as_posix(): file_hash(p) for p in files}
    with (PRIOR / "runs.csv").open(encoding="utf-8-sig", newline="") as f:
        ref = {r["iid"]: float(r["cost"]) for r in csv.DictReader(f)
               if (r["method"], r["seed"], r["tier"], r["feasible"]) == (METHODS["v32"], "970", "tight", "True")}
    inputs = plan["inputs"]
    assert ref == plan["prior_v32_cost_970"] and inputs == {i: old["inputs"][i] for i in ref}
    assert Counter(d["size"] for d in inputs.values()) == {"medium60": 5, "small": 12}
    assert all(d["sla"] == "tight" and (d["size"] == "medium60") == (d["n"] == 100) for d in inputs.values())
    expected = {(i, s, m) for i, d in inputs.items()
                for s in ([970, 973] if d["size"] == "medium60" else [970]) for m in METHODS}
    assert len(plan["jobs"]) == len(expected) == 66
    assert {(j["iid"], j["seed"], j["method"]) for j in plan["jobs"]} == expected
    opts = plan["options"]
    assert opts["v33"] == dict(opts["v32"], enabled=True, refresh=False, early_r1=True,
                               penalty_factor=1.05, penalty_max=1e4, reset_after=50, refresh_after=25)
    assert opts["v33_refresh"] == dict(opts["v33"], refresh=True)
    return plan


def timeline(row, policy):
    """Validate the per-round journals, then reselect both prefix minima including tied prices."""
    key, n = row["method"], row["n"]
    meta = row["meta"]
    tag = "v32" if key == "v32" else "v33"
    info = meta[tag]
    log, rounds = row["log"], row["rounds"]
    assert info["policy"] == policy and row["cpu_s"] == info["cpu_s"]
    assert row["limit"] == info["budget_cpu_s"] == 2 * n
    assert len(rounds) == len(info["rounds"]) > 0
    assert log and info["first_feasible_round"] == log[0]["round"] == 0
    assert row["iterations"] == info["search_iterations"] == sum(r["iterations"] for r in info["rounds"][1:])
    by_round = defaultdict(list)
    for event in log:
        i, t = event["round"], event["cpu"]
        assert 0 <= i < len(rounds) and math.isfinite(event["cost"]) and event["cost"] > 0
        assert rounds[i]["start"] <= t <= min(rounds[i]["end"], row["limit"], row["cpu_s"])
        by_round[i].append(event)
    for a, b in zip(log, log[1:]):
        assert a["cpu"] <= b["cpu"] and a["round"] <= b["round"]
        assert a["round"] != b["round"] or a["cost"] > b["cost"]
    best = None
    misses = inherited = gains = 0
    for i, (timing, detail) in enumerate(zip(rounds, info["rounds"])):
        records = by_round[i]
        assert i == timing["index"] == detail["number"] and len(records) == timing["records"]
        assert timing["closed"] == detail["completed"]
        assert 0 <= timing["start"] <= timing["end"] <= row["cpu_s"]
        assert timing["mode"] == ("search" if i else "ba_heft")
        assert detail["cost"] == (records[-1]["cost"] if records else None)
        assert detail["source"] == (records[-1]["source"] if records else None)
        if i:
            assert rounds[i - 1]["end"] <= timing["start"] and rounds[i - 1]["closed"]
            warm = i % 2 == 1 or (tag == "v33" and misses >= 2)
            assert detail["start"] == ("warm" if warm else "independent")
            assert detail["warm_from"] == (best["round"] if warm else None)
            if tag == "v33":
                assert detail["regression"] == (warm and inherited % 2 == 1)
                assert 0 <= detail["refresh_completed"] <= detail["refresh_calls"]
                if not detail["regression"] or not policy["refresh"]:
                    assert detail["refresh_calls"] == 0
            inherited += int(warm)
            if not warm:
                misses = 0 if records else misses + 1
        improved = bool(best and records and records[-1]["cost"] < best["cost"])
        assert detail["improved"] == improved
        gains += int(improved)
        if not i or improved:
            best = records[-1]
    assert gains == info["search_improvements"] and best["round"] == info["winning_round"]
    assert row["final"]["cost"] == info["cost"] == best["cost"]
    assert meta["found_feasible"] and row["final"]["feasible"]
    first = by_round[0][-1]
    assert row["initial"]["cost"] == info["seed_cost"] == first["cost"]
    assert all(row["initial"][k] == first[k] for k in ("layout", "backups"))
    assert set(row["checkpoints"]) == {"0.5", "2.0"}
    for rate, stamp in row["checkpoints"].items():
        winner = min((e for e in log if e["cpu"] <= float(rate) * n), key=lambda e: e["cost"], default=None)
        if winner is None:
            assert rate == "0.5" and stamp is None and "quarter_solution" not in row
            continue
        assert stamp["feasible"] and stamp["best_round"] == winner["round"]
        assert all(stamp[k] == winner[k] for k in ("cpu", "step", "cost", "layout", "backups"))
        if rate == "2.0":
            assert stamp == dict(row["final"], best_round=best["round"], cpu=best["cpu"], step=best["step"])


def replay(inst, cfg, fac, raw):
    """Use the entire two-sided fault grid, with no screening or solver caches."""
    assert set(raw) == {"placement", "mode", "order"}
    sol = Solution(**{k: {int(i): v for i, v in data.items()} for k, data in raw.items()})
    layout = content_hash({k: getattr(sol, k) for k in raw})
    assert layout == content_hash(raw)
    result = verify_f4(inst, sol, fac, cfg, feasibility_only=False, fast=True)
    base = compute_schedule(inst, sol, fac, cfg)
    assert result.feasible and not result.screened and base.cmax == result.c_base
    labels = {fault.label() for fault in build_fault_set(inst, sol, base)}
    assert len(labels) == result.n_faults and labels == result.per_fault.keys() == result.per_fault_cmax.keys()
    assert result.c_worst == max([base.cmax, *result.per_fault_cmax.values()]) <= inst.deadline + EPS
    assert result.r_max == max(result.per_fault.values(), default=0.) <= inst.recovery_window + EPS
    price = compute_cost(inst, sol, base, fac, cfg)
    return dict(layout=layout, feasible=result.feasible, nominal=base.cmax, cmax=result.c_worst,
                delay=result.r_max, objects=result.n_faults, events=result.events, backups=sum(sol.mode.values()),
                cost=price.total, compute=price.compute, comm=price.comm, storage=price.storage)


def audit_case(args):
    iid, desc, jobs, options, prior, config_hash = args
    cfg = load_f42_config()
    path = ROOT / desc["path"]
    assert file_hash(path) == desc["sha"] and content_hash(cfg.data) == config_hash
    inst = load_instance(path, cfg)
    fac = get_factory(inst, cfg)
    doc = instance_to_dict(inst)
    model = doc["meta"]["f4"]
    digest = content_hash(doc)
    assert (inst.iid, inst.meta["role"], model["revision"], model["sla"]["tier"],
            inst.workflow.num_tasks) == (iid, "train", "4.2", "tight", desc["n"])
    assert prior["data_hash_excluding_sla"] == content_hash(
        [doc[k] for k in ("nodes", "tasks", "edges", "data")] +
        [model[k] for k in ("external", "resident_mem", "output_mb")])
    origin, = [a for a in prior["audits"] if (a["method"], a["seed"], a["phase"]) == ("v32", 970, "initial")]
    verified, proofs = {}, []
    for j, job in jobs:
        file = HERE / "raw" / f"{j:03d}.json"
        row, = read(file)
        try:
            key = job["method"]
            assert all(row[k] == v for k, v in job.items()) and row["name"] == METHODS[key]
            assert row["f42_sha256"] == digest and row["n"] == desc["n"]
            assert row["sla"] == model["sla"] and row["input_kind"] == model["provenance"]["files"]
            timeline(row, options[key])
            assert all(row["initial"][k] == origin[k] for k in ("cost", "layout", "events", "objects"))
            saved = {"initial": (row["initial"], row["initial_solution"]),
                     "final": (row["final"], row["solution"])}
            if row["checkpoints"]["0.5"] is not None:
                quarter = dict(row["checkpoints"]["0.5"])
                for field in ("cpu", "step", "best_round"):
                    quarter.pop(field)
                saved["quarter"] = (quarter, row["quarter_solution"])
            for phase, (stamp, raw) in saved.items():
                layout = content_hash(raw)
                if layout not in verified:
                    verified[layout] = replay(inst, cfg, fac, raw)
                assert verified[layout] == stamp, (phase, verified[layout], stamp)
            proofs.append(dict(index=j, method=key, seed=job["seed"], raw_sha256=file_hash(file),
                               journal_entries=len(row["log"]), layouts={p: v[0]["layout"] for p, v in saved.items()}))
        except (AssertionError, KeyError, ValueError) as exc:
            raise ValueError(f"Audit failure in {file.name}, {job}") from exc
    return iid, dict(f42_sha256=digest, initial_cost=origin["cost"], initial_layout=origin["layout"],
                     jobs=proofs, deployments=verified)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable audit checks")
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    plan = manifest()
    expected = {f"{j:03d}.json" for j in range(len(plan["jobs"]))}
    actual = {p.name for p in (HERE / "raw").glob("*.json")}
    assert expected == actual, ("missing", sorted(expected - actual), "extra", sorted(actual - expected))
    prior = read(PRIOR / "audit.json")
    groups = defaultdict(list)
    for j, job in enumerate(plan["jobs"]):
        groups[job["iid"]].append((j, job))
    tasks = [(i, plan["inputs"][i], jobs, plan["options"], prior[i], plan["config_hash"])
             for i, jobs in groups.items()]
    if args.workers == 1:
        cases = dict(map(audit_case, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            cases = dict(pool.map(audit_case, tasks))
    proofs = [row for case in cases.values() for row in case["jobs"]]
    phases = Counter(phase for p in proofs for phase in p["layouts"])
    assert len(cases) == 17 and phases["initial"] == phases["final"] == len(proofs) == 66
    summary = dict(inputs=len(cases), jobs=len(proofs), matched_groups=len({(j["iid"], j["seed"]) for j in plan["jobs"]}),
                   journal_entries=sum(p["journal_entries"] for p in proofs), checkpoints=2 * len(proofs),
                   saved_phases=dict(phases), unique_replays=sum(len(case["deployments"]) for case in cases.values()))
    result = dict(summary=summary, manifest_sha256=file_hash(HERE / "manifest.json"),
                  previous_audit_sha256=file_hash(PRIOR / "audit.json"), cases=cases)
    out = HERE / "audit.json"
    if out.exists():
        assert read(out) == json_safe(result), "Saved audit differs"
    else:
        write_manifest(result, out)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
