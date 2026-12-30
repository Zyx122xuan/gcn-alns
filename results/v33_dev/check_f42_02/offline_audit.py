"""Check the frozen 3-method comparison using only archived jobs and F4.2 replay."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import traceback

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PILOT = HERE.parent / "pilot_f42_01/manifest.json"
METHODS = {"v32": "RC-ALNS-v3.2", "v33": "RC-ALNS-v3.3", "v33_noearly": "RC-ALNS-v3.3 (early_r1=False)"}
sys.path.insert(0, str(ROOT / "src"))

from gcnalns.config import load_f42_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.fault_set import build_fault_set
from gcnalns.core.model import Solution
from gcnalns.core.recovery_f4 import EPS, verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import instance_to_dict, load_instance
from gcnalns.data.links import get_factory
from gcnalns.experiments.budget_panel import panel
from gcnalns.utils.provenance import content_hash, file_hash, json_safe


def validate_plan(plan):
    """Derive the required case/seed/method triples independently of the run driver."""
    import numpy as np
    assert plan["previous_sha"] == file_hash(PILOT)
    pilot = json.loads(PILOT.read_bytes())
    assert plan["config_hash"] == pilot["config_hash"] == content_hash(load_f42_config().data)
    assert plan["methods"] == METHODS and plan["rates"] == pilot["rates"] == [.1, .5, 2.]
    assert plan["python"] == platform.python_version() and plan["numpy"] == np.__version__
    assert plan["solver_commit"] == "99da5addf05a97d18f2a9def2fba79d1e709f0cd"
    files = [*sorted((ROOT / "src/gcnalns").rglob("*.py")), ROOT / "config/dev/rc_alns_v2.yaml",
             HERE / "run.py", HERE / "decide.py", HERE / "PLAN_ZH.md"]
    versions = {p.relative_to(ROOT).as_posix(): hashlib.sha256(
        p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}
    assert plan["code"] == versions, "Manifest code or protocol hash mismatch"
    # LF-normalized sources and YAML from the solver commit, independent of the check driver.
    sources = {k: sha for k, sha in versions.items() if k.startswith(("src/", "config/"))}
    assert content_hash(sources) == "d100582cb78258ce38b8424ffac5d7728cc552fdfcda955533f84562dc38d817"
    base = pilot["options"]["v33"]
    assert plan["options"] == dict(v32=pilot["options"]["v32"], v33=base, v33_noearly=dict(base, early_r1=False))
    diagnostic = {i for i, d in pilot["inputs"].items() if d["size"] == "medium60"}
    guard = {i for i, d in pilot["inputs"].items() if d["size"] == "small"}
    assert len(diagnostic) == 5 and plan["diagnostic_only"] == sorted(diagnostic)
    chosen = {r["iid"]: r for r in panel() if r["sla"] == "tight" and
              ((r["group"] == "medium60" and r["iid"] not in diagnostic) or r["iid"] in guard)}
    assert chosen.keys() == plan["inputs"].keys()
    assert Counter(r["group"] for r in chosen.values()) == {"small": 12, "medium60": 15}
    assert plan["seeds"] == {"medium60": list(range(1101, 1111)), "small": list(range(1101, 1106))}
    for iid, case in chosen.items():
        d = plan["inputs"][iid]
        meta = json.loads(case["path"].read_bytes())["meta"]
        assert (ROOT / d["path"]).resolve() == case["path"]
        assert (d["family"], d["size"], d["n"], d["sha"], d["sla"], d["window"], d["load"]) == (
            case["workflow"], case["group"], case["n"], case["sha"], "tight", meta["window"], meta["load"]), iid
        if iid in guard:
            assert d["sha"] == pilot["inputs"][iid]["sha"]
    rng = random.Random(20261231)
    expected = []
    for group in ("medium60", "small"):
        pairs = [(i, s) for i in sorted(chosen) if chosen[i]["group"] == group for s in plan["seeds"][group]]
        rng.shuffle(pairs)
        for iid, s in pairs:
            methods = list(METHODS)
            rng.shuffle(methods)
            expected.extend(dict(iid=iid, seed=s, method=m) for m in methods)
    assert plan["jobs"] == expected and len(expected) == 630
    assert sum(2 * chosen[j["iid"]]["n"] for j in expected) == plan["total_cpu_s"] == 99720


def timeline(row, policy):
    """Reconstruct the incumbent and schedule in physical round order, including empty rounds."""
    key, n = row["method"], row["n"]
    v33 = key != "v32"
    info = row["meta"]["v33" if v33 else "v32"]
    final, log, rounds = row["final"], row["log"], row["rounds"]
    assert policy == info["policy"] and row["cpu_s"] == info["cpu_s"]
    assert row["limit"] == info["budget_cpu_s"] == 2 * n
    assert len(rounds) == len(info["rounds"]) > 0
    assert info["first_feasible_round"] == (log[0]["round"] if log else None)
    assert info["search_iterations"] == row["iterations"] == sum(r["iterations"] for r in info["rounds"][1:])
    by_round = defaultdict(list)
    for event in log:
        i, t = event["round"], event["cpu"]
        assert 0 <= i < len(rounds) and math.isfinite(event["cost"]) and event["cost"] > 0
        assert rounds[i]["start"] <= t <= min(rounds[i]["end"], row["limit"], row["cpu_s"])
        assert 0 <= event["backups"] <= n and len(event["layout"]) == 64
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
        assert timing["start"] < row["limit"] and 0 <= detail["iterations"] <= timing["steps"]
        if timing["closed"]:
            assert timing["end"] <= row["limit"] and detail["iterations"] == timing["steps"]
        assert timing["mode"] == ("search" if i else "ba_heft")
        seed = row["seed"]
        if i >= 2:
            seed = int(content_hash(["rc-alns-b-v1", row["iid"], seed, i])[-16:], 16)
        assert timing["seed"] == seed, ("physical round seed", i)
        assert detail["cost"] == (records[-1]["cost"] if records else None)
        assert detail["source"] == (records[-1]["source"] if records else None)
        if not i:
            assert detail["start"] == "ba_heft" and detail["warm_from"] is None
        else:
            assert rounds[i - 1]["closed"] and rounds[i - 1]["end"] <= timing["start"]
            warm = best is not None and (i % 2 == 1 or (v33 and misses >= 2))
            assert detail["start"] == ("warm" if warm else "independent")
            assert detail["warm_from"] == (best["round"] if warm else None)
            if warm and records:
                assert all(records[0][k] == best[k] for k in ("layout", "cost", "backups"))
            if warm and timing["closed"]:
                assert records, "A completed warm start must reverify the incumbent"
            if v33:
                assert detail["regression"] == (warm and inherited % 2 == 1)
                assert detail["refresh_completed"] == detail["refresh_calls"] == 0
                if not detail["regression"] or not policy["early_r1"]:
                    assert detail["early_r1_calls"] == detail["early_r1_deleted"] == 0
                assert detail["early_r1_deleted"] == sum(e["source"] == "early_r1" for e in records)
            inherited += int(warm)
            # Never count a failed attempt before a first feasible record exists.
            if not warm and best is not None:
                misses = 0 if records else misses + 1
        better = bool(best and records and records[-1]["cost"] < best["cost"])
        assert detail["improved"] == better
        gains += int(better)
        if records and (best is None or better):
            best = records[-1]

    assert gains == info["search_improvements"]
    assert info["winning_round"] == (best["round"] if best else None)
    assert final["cost"] == info["cost"] == (best["cost"] if best else None)
    assert row["meta"]["found_feasible"] == final["feasible"] == bool(log)
    assert (row.get("initial") is not None) == (row.get("initial_solution") is not None) == bool(by_round[0])
    assert info["seed_cost"] == (by_round[0][-1]["cost"] if by_round[0] else None)
    if by_round[0]:
        assert row["initial"]["feasible"]
        assert all(row["initial"][k] == by_round[0][-1][k] for k in ("cost", "layout", "backups"))
    assert set(row["checkpoints"]) == {"0.5", "2.0"}
    for rate, stamp in row["checkpoints"].items():
        first_min = min((e for e in log if e["cpu"] <= float(rate) * n), key=lambda e: e["cost"], default=None)
        if rate == "0.5":
            assert (row.get("quarter_solution") is not None) == bool(first_min)
        if not first_min:
            assert stamp is None
            continue
        assert stamp["feasible"] and stamp["best_round"] == first_min["round"]
        assert all(stamp[k] == first_min[k] for k in ("cpu", "step", "cost", "layout", "backups"))
        if rate == "2.0":
            assert stamp == dict(final, best_round=best["round"], cpu=best["cpu"], step=best["step"])


def replay(inst, cfg, fac, raw):
    """Rebuild the schedule and both sides of each fault boundary from the deployment alone."""
    assert set(raw) == {"placement", "mode", "order"}
    sol = Solution(**{k: {int(i): v for i, v in data.items()} for k, data in raw.items()})
    layout = content_hash({k: getattr(sol, k) for k in raw})
    assert layout == content_hash(raw)
    r = verify_f4(inst, sol, fac, cfg, feasibility_only=False, fast=True)
    assert not r.screened
    rec = dict(layout=layout, feasible=r.feasible, nominal=r.c_base, cmax=r.c_worst,
               delay=r.r_max, objects=r.n_faults, events=r.events, backups=sum(sol.mode.values()), cost=None)
    if not math.isfinite(r.c_base):
        assert not r.feasible and not r.n_faults and not r.events
        return json_safe(rec)
    base = compute_schedule(inst, sol, fac, cfg)
    assert base.cmax == r.c_base
    labels = {fault.label() for fault in build_fault_set(inst, sol, base)}
    assert len(labels) == r.n_faults and labels == r.per_fault.keys() == r.per_fault_cmax.keys()
    assert r.c_worst == max([base.cmax, *r.per_fault_cmax.values()])
    assert r.r_max == max(r.per_fault.values(), default=0.)
    assert r.feasible == (base.feasible and r.c_worst <= inst.deadline + EPS and r.r_max <= inst.recovery_window + EPS)
    if r.feasible:
        price = compute_cost(inst, sol, base, fac, cfg)
        rec.update(cost=price.total, compute=price.compute, comm=price.comm, storage=price.storage)
    return json_safe(rec)


def check_deployments(row, verified, evaluate):
    """Only saved layouts are replayable. A missing return has no fault grid or comparable price."""
    saved = {}
    if row.get("solution") is None:
        assert row["final"] == dict(feasible=False, cost=None, layout=None)
    else:
        saved["final"] = row["final"], row["solution"]
    if row.get("initial") is not None:
        saved["initial"] = row["initial"], row["initial_solution"]
    if row["checkpoints"]["0.5"] is not None:
        quarter = {k: v for k, v in row["checkpoints"]["0.5"].items() if k not in ("cpu", "step", "best_round")}
        saved["quarter"] = quarter, row["quarter_solution"]
    for phase, (stamp, raw) in saved.items():
        layout = content_hash(raw)
        # The journal layout digest sorts mapping keys. Billing sums floating
        # point terms in iteration order, so replay every distinct ordering.
        replay_id = hashlib.sha256(json.dumps(raw, sort_keys=False, separators=(",", ":"),
                                              allow_nan=False).encode("utf8")).hexdigest()
        if replay_id not in verified:
            verified[replay_id] = evaluate(raw)
        assert verified[replay_id] == stamp, (phase, verified[replay_id], stamp)
        assert stamp["layout"] == layout
    return {phase: stamp["layout"] for phase, (stamp, _) in saved.items()}


def failure(exc):
    line = traceback.extract_tb(exc.__traceback__)[-1]
    return f"{type(exc).__name__} at line {line.lineno}: {line.line} {exc}"


def audit_case(args):
    iid, desc, jobs, options, config_hash, manifest_hash = args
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
    verified, proofs, errors = {}, [], []
    starts = defaultdict(list)
    for j, job in jobs:
        file = HERE / "raw" / f"{j:03d}.json.gz"
        try:
            data = file.read_bytes()
            row, = json.loads(gzip.decompress(data))
            key = job["method"]
            assert row["plan_sha256"] == manifest_hash
            assert all(row[k] == v for k, v in job.items()) and row["name"] == METHODS[key]
            assert row["f42_sha256"] == digest and row["n"] == desc["n"]
            assert row["sla"] == model["sla"] and row["input_kind"] == model["provenance"]["files"]
            timeline(row, options[key])
            layouts = check_deployments(row, verified, lambda raw: replay(inst, cfg, fac, raw))
            if row["rounds"][0]["closed"]:
                starts[layouts.get("initial")].append(j)
            proofs.append(dict(index=j, method=key, seed=job["seed"], raw_sha256=hashlib.sha256(data).hexdigest(),
                               journal_entries=len(row["log"]), feasible=row["final"]["feasible"], layouts=layouts))
        except Exception as exc:
            errors.append(f"{file.name} {job}: {failure(exc)}")
    if len(starts) > 1:
        errors.append(f"{iid}: completed round-0 layouts disagree across jobs {dict(starts)}")
    return iid, dict(f42_sha256=digest, jobs=proofs, deployments=verified), errors


def audit_group(args):
    try:
        return audit_case(args)
    except Exception as exc:
        return args[0], None, [f"{args[0]} jobs {[j for j, _ in args[2]]}: {failure(exc)}"]


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable audit checks")
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    manifest = HERE / "manifest.json"
    sha = file_hash(manifest)
    plan = json.loads(manifest.read_bytes())
    validate_plan(plan)
    groups = defaultdict(list)
    for j, job in enumerate(plan["jobs"]):
        groups[job["iid"]].append((j, job))
    expected = {f"{j:03d}.json.gz" for j in range(len(plan["jobs"]))}
    actual = {p.name for p in (HERE / "raw").glob("*.json.gz")}
    if expected != actual:
        raise SystemExit(f"Missing jobs {sorted(expected - actual)}, unexpected jobs {sorted(actual - expected)}")
    tasks = [(i, plan["inputs"][i], jobs, plan["options"], plan["config_hash"], sha)
             for i, jobs in sorted(groups.items(), key=lambda item: -len(item[1]))]
    if args.workers == 1:
        results = list(map(audit_group, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(audit_group, tasks))
    errors = [e for _, _, err in results for e in err]
    if errors:
        raise SystemExit("\n".join(errors))
    assert file_hash(manifest) == sha
    cases = {i: case for i, case, _ in results}
    proofs = [row for case in cases.values() for row in case["jobs"]]
    phases = Counter(phase for p in proofs for phase in p["layouts"])
    assert len(cases) == 27 and len(proofs) == 630
    summary = dict(inputs=len(cases), jobs=len(proofs), matched_groups=len({(j["iid"], j["seed"]) for j in plan["jobs"]}),
                   journal_entries=sum(p["journal_entries"] for p in proofs), checkpoints=2 * len(proofs),
                   feasible=sum(p["feasible"] for p in proofs), empty_returns=len(proofs) - phases["final"],
                   diagnostic_returns=sum(not p["feasible"] and "final" in p["layouts"] for p in proofs),
                   saved_phases=dict(phases), unique_replays=sum(len(c["deployments"]) for c in cases.values()))
    raw_sha256 = {f"{p['index']:03d}.json.gz": p["raw_sha256"] for p in proofs}
    assert set(raw_sha256) == expected
    result = dict(summary=summary, manifest_sha256=sha, raw_sha256=raw_sha256, cases=cases)
    out = HERE / "audit.json"
    if out.exists():
        assert json.loads(out.read_bytes()) == result, "Saved audit differs. Existing results left unchanged."
    else:
        with out.open("x", encoding="utf8", newline="\n") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
