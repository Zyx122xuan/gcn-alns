"""Fail-fast, development-only RC-ALNS replay. Run from the repository root."""
import argparse
import csv
import multiprocessing as mp
import os
import statistics
import struct
import sys
import time
import traceback
from collections import Counter
from copy import deepcopy
from pathlib import Path

from gcnalns.algorithms.registry import get_scheduler
from gcnalns.config import load_config
from gcnalns.core.model import Solution
from gcnalns.core.schedule_eval import compute_schedule, exec_time
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.eval.metrics import evaluate
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import code_version, content_hash, file_hash, json_safe, write_manifest

ROOT = Path("results/real_v1")
V5 = ROOT / "v5"
PRUNE = V5 / "prune"
FIXED = ROOT / "p6/v3/fixed.yaml"
CONFIG = Path("config/frozen")
MAIN = CONFIG / "rc_alns_v1.yaml"
VARIANTS = {"no_r1": ("r1", False), "no_cache": ("verification_cache", False),
            "no_recpen": ("recovery_penalty_weight", 0)}
PANELS = {
    "small": (ROOT / "v4/cost/inputs.json", Path("data/protocols/real_v1_gcn3/train"), 0),
    "medium60": (V5 / "medium60/inputs.json", V5 / "medium60/instances", 100),
}
NUMBERS = ("cost", "primary", "backup", "comm", "reserve", "recovery", "rmax")
TIMES = {"runtime", "verify_time", "gcn_infer_time"}


def require(ok, *detail):
    if not ok:
        raise ValueError(*detail)


def variant(name):
    return CONFIG / f"rc_alns_v1_{name}.yaml"


def check_configs():
    main = load_config(MAIN)
    for key, value in load_config(FIXED)["alns"].items():
        require(main["alns"][key] == value, key)
    diffs = {}
    for name, (key, value) in VARIANTS.items():
        expected = deepcopy(main.data)
        before = expected["alns"][key]
        expected["alns"][key] = value
        require(before != value and content_hash(load_config(variant(name)).data)
                == content_hash(expected), name)
        diffs[name] = {f"alns.{key}": [before, value]}
    return diffs


def bits(x):
    return struct.pack("!d", float(x))


def compare(label, expected, actual):
    for k, v in expected.items():
        same = bits(v) == bits(actual[k]) if k in (*NUMBERS, "c_base") else v == actual[k]
        require(same, label, k, v, actual[k])


def panel():
    manifest = load_json(PRUNE / "complete_R1.json")
    spec = manifest["spec"]
    entries = load_json(V5 / "entries/complete_regression.json")["spec"]
    require(entries["r1"] == file_hash(PRUNE / "complete_R1.json"), "R1 manifest")
    require(entries["config"] == spec["config"] == file_hash(FIXED), "v5 config")
    inputs = []
    for group, (index, folder, _) in PANELS.items():
        for row in load_json(index)["entries"]:
            if row["group"] != group:
                continue
            path = Path(row["path"]).resolve()
            require(path.parent == folder.resolve() and path.name == row["iid"] + ".json"
                    and "sealed" not in path.name.lower() and "test2" not in path.name.lower(), path)
            require(file_hash(path) == row["sha"] and load_json(path)["meta"]["role"] == "train", path)
            inputs.append(row)
    require(content_hash(inputs) == spec["inputs"] == entries["inputs"], "development panel")
    require(Counter(e["group"] for e in inputs) == {"small": 135, "medium60": 60}
            and len({e["iid"] for e in inputs}) == 195, "panel size")
    with (V5 / "entries/runs.csv").open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == "ALNS+R1"]
    by_key = {(r["iid"], int(r["rep"])): r for r in rows}
    require(len(by_key) == len(rows) == 975, "entries coverage")
    jobs = []
    for e in inputs:
        for rep in range(5):
            iid, offset = e["iid"], PANELS[e["group"]][2] + rep
            r = by_key[iid, rep]
            path = PRUNE / "runs" / f"{iid}_ALNS+R1_{rep}.json"
            require(file_hash(path) == manifest["files"][path.name], path)
            old = load_json(path)
            compare(path, {**e, "rep": rep, "offset": offset, "method": "ALNS+R1",
                           "solution": content_hash(old["deployment"])}, old)
            compare(path, {k: old[k] for k in NUMBERS}, r)
            require(r["solution"] == old["solution"] and r["sha"] == e["sha"]
                    and int(r["offset"]) == offset and r["feasible"] == str(old["feasible"]), path)
            jobs.append(old)
    # Schedule long pairs early. Each rep-0 pair runs serially on one worker.
    jobs.sort(key=lambda x: -x["seconds"] * (2 if x["rep"] == 0 else 1))
    return jobs, spec["inputs"]


def historical_c_base(old):
    cfg = load_config(FIXED)
    inst = load_instance(old["path"], cfg)
    dep = old["deployment"]
    sol = Solution(**{k: {int(i): v for i, v in dep[k].items()}
                      for k in ("placement", "mode", "order")}, meta=dep["meta"])
    return compute_schedule(inst, sol, get_factory(inst, cfg), cfg).cmax


def solve(old, cached):
    cfg = load_config(MAIN if cached else variant("no_cache"))
    inst = load_instance(old["path"], cfg)
    name = "RC-ALNS" if cached else "ALNS"
    s = get_scheduler(name)(cfg, seed=old["offset"])
    t = time.perf_counter()
    sol = s.schedule(inst)
    result = evaluate(inst, sol, cfg, "RC-ALNS", scheduler=s, rep=old["offset"])
    seconds = time.perf_counter() - t
    require(s._verification_cache is None and not s.use_gcn, "cache scope or guidance")
    require(not any(m.split(".")[0] in ("torch", "torch_geometric")
                    or m.split(".")[:2] == ["gcnalns", "gcn"] for m in sys.modules), "GCN import")
    # v5 splits compute by replica position, with separate left-to-right sums.
    primary = backup = 0.0
    for i, replicas in sol.placement.items():
        for pos, k in enumerate(replicas):
            cost = inst.continuum.nodes[k].cost_coef * exec_time(inst, i, k)
            if pos:
                backup += cost
            else:
                primary += cost
    dep = json_safe(dict(placement=sol.placement, mode=sol.mode, order=sol.order, meta=sol.meta))
    values = dict(solution=content_hash(dep), feasible=result["feasible"], cost=result["cost_total"],
                  primary=primary, backup=backup, comm=result["cost_comm"], reserve=result["cost_reserve"],
                  recovery=result["cost_recovery"], rmax=result["r_max"], c_base=result["c_base"])
    stable = {k: v for k, v in result.items() if k not in TIMES}
    return values, dep, stable, seconds


def verify(old):
    key = old["iid"], old["rep"]
    try:
        expected = {k: old[k] for k in ("solution", "feasible", *NUMBERS)}
        expected["c_base"] = historical_c_base(old)
        a, dep, metrics, ta = solve(old, True)
        compare(("A", key), expected, a)
        require(dep == old["deployment"], "A deployment", key)
        row = {k: old[k] for k in ("group", "iid", "sha", "rep", "offset")}
        row.update(a, A=True, A_seconds=ta, B=None, B_seconds=None, speedup=None,
                   v5_c_base=expected["c_base"], v5_solution=old["solution"], B_solution=None)
        if old["rep"] == 0:
            b, other, other_metrics, tb = solve(old, False)
            compare(("B", key), a, b)
            require(dep == other and content_hash(metrics) == content_hash(other_metrics),
                    "B deployment or non-time metrics", key, metrics, other_metrics)
            row.update(B=True, B_seconds=tb, speedup=tb / ta, B_solution=b["solution"])
        return row
    except Exception as exc:
        raise RuntimeError(key, str(exc)) from exc


def main(out, workers):
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    try:
        version = code_version()
        diffs = check_configs()
        jobs, digest = panel()
        sources = [MAIN, *(variant(n) for n in VARIANTS), FIXED, Path("scripts/verify_frozen.py"),
                   PRUNE / "complete_R1.json", V5 / "entries/complete_regression.json",
                   V5 / "entries/runs.csv", *(p[0] for p in PANELS.values())]
        hashes = {p.as_posix(): file_hash(p) for p in sources}
        rows = []
        print("Preflight passed", len(jobs), workers, version["sha256"], flush=True)
        with (out / "runs.csv").open("x", encoding="utf8", newline="") as f, mp.Pool(workers) as pool:
            for row in pool.imap_unordered(verify, jobs, chunksize=1):
                if not rows:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                rows.append(row)
                if len(rows) % 25 == 0 or len(rows) == 1:
                    print(len(rows), "pairs", sum(bool(x["B"]) for x in rows),
                          "elapsed", round(time.perf_counter()-start), flush=True)
        paired = [x for x in rows if x["B"]]
        require(len(rows) == 975 and len(paired) == 195, "coverage")
        require(version == code_version() and all(file_hash(k) == v for k, v in hashes.items()),
                "source or inputs changed during replay")
        ta = sum(x["A_seconds"] for x in paired)
        tb = sum(x["B_seconds"] for x in paired)
        summary = dict(code=version, workers=workers, python=sys.version, inputs=digest,
                       ablation_diffs=diffs, A=len(rows), B=len(paired),
                       A_groups=Counter(x["group"] for x in rows),
                       B_groups=Counter(x["group"] for x in paired),
                       C=dict(paired_A_seconds=ta, paired_B_seconds=tb, total_ratio=tb / ta,
                              median_ratio=statistics.median(x["speedup"] for x in paired)),
                       c_base_reference="compute_schedule on saved v5 deployment with p6/v3/fixed.yaml",
                       elapsed_seconds=time.perf_counter()-start)
        write_manifest(summary, out / "summary.json")
        for p in (out / "runs.csv", out / "summary.json"):
            hashes[p.as_posix()] = file_hash(p)
        (out / "SHA256SUMS").write_bytes("".join(f"{h}  {p}\n" for p, h in hashes.items()).encode())
        print(summary["C"], flush=True)
    except BaseException:
        write_manifest({"error": traceback.format_exc(), "code": code_version()}, out / "STOP.json")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/frozen_v1"))
    parser.add_argument("--workers", type=int, default=28)
    args = parser.parse_args()
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    main(args.out, args.workers)
