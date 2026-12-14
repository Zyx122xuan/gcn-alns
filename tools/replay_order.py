"""Read-only paired replay of frozen independent_v1 deployments. No training or search."""
import argparse
import math
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

from gcnalns.config import Config, _coerce_inf, load_config
from gcnalns.core.model import Solution
from gcnalns.core.recovery import verify
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.data.sla import generate_sla
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import code_version, content_hash, file_hash, write_manifest


ROOT = Path("results/independent_v1/test")
PROTOCOL = Path("data/protocols/independent_v1")
OUT = Path("results/real_v1/order_fix/synthetic_replay")
METHODS = ("HEFT", "ALNS", "GCN-ALNS")


def inputs(scale, seed):
    tag = "main_" + scale
    plan = load_json(ROOT / "manifests" / (tag + ".json"))
    if plan["config_sha256"] != content_hash(plan["config"]):
        raise ValueError("Invalid historical configuration")
    rng = random.Random(seed)
    scenarios = ["tight", "medium", "loose"]
    selected = {}
    # Two distinct SLA tiers per family. Choose replicas without reading outcomes.
    for i, family in enumerate(plan["config"]["workflow_types"]):
        for shift in (0, 1):
            tier = scenarios[(i + shift) % 3]
            prefix = f"heldout_{family}_{scale}_medium_{tier}_"
            choices = sorted((x for x in plan["instances"] if x["iid"].startswith(prefix)),
                             key=lambda x: x["iid"])
            entry = rng.choice(choices)
            selected[entry["iid"]] = entry["sha256"]
    rows = load_json(ROOT / "raw_json" / (tag + ".json"))
    for iid, digest in selected.items():
        subset = [r for r in rows if r["tag"] == tag and r["iid"] == iid and r["algorithm"] in METHODS]
        keys = {(a, i) for a in METHODS for i in range(1 if a == "HEFT" else plan["repeats"])}
        if len(subset) != len(keys) or {(r["algorithm"], r["rep"]) for r in subset} != keys:
            raise ValueError(f"Missing or duplicate runs: {iid}")
        for r in subset:
            if (r["instance_sha256"] != digest or r["experiment_id"] != plan["experiment_id"]
                    or r["config_sha256"] != plan["config_sha256"]):
                raise ValueError(f"Manifest mismatch: {iid}")
        yield scale, iid, digest, plan["config"], subset


def replay(item):
    scale, iid, digest, config, rows = item
    path = PROTOCOL / "test" / scale / (iid + ".json")
    if file_hash(path) != digest:
        raise ValueError(f"Changed instance {iid}")
    cfg = _coerce_inf(config)
    topo, rank = [Config({**cfg, "schedule": {"order": mode}}) for mode in ("topo", "ranku")]
    inst = load_instance(path, topo)
    scenario = inst.meta["sla_scenario"]
    old_ref = inst.meta["t_ref"]
    new_ref, deadline, budget = generate_sla(inst, rank, scenario)
    adjusted = replace(inst, deadline=deadline, recovery_window=budget)
    ft, fr = get_factory(inst, topo), get_factory(inst, rank)
    results, cached = [], {}
    for row in rows:
        source = ROOT / row["solution_path"]
        if file_hash(source) != row["solution_sha256"]:
            raise ValueError(f"Changed deployment {source}")
        saved = load_json(source)
        if any(saved[k] != row[k] for k in ("iid", "algorithm", "rep", "experiment_id", "tag")):
            raise ValueError(f"Run identity mismatch {source}")
        key = content_hash([saved["placement"], saved["mode"]])
        if key not in cached:
            sol = Solution(**{k: {int(i): v for i, v in saved[k].items()}
                              for k in ("placement", "mode", "order")}, meta=saved["meta"])
            cached[key] = (verify(inst, sol, ft, topo), verify(inst, sol, fr, rank),
                           verify(adjusted, sol, fr, rank))
        old, fixed, moved = cached[key]
        if (old.feasible != row["feasible"] or abs(old.c_base - row["c_base"]) > 1e-9
                or not math.isclose(old.r_max, row["r_max"], abs_tol=1e-9)
                or (row["algorithm"] == "HEFT" and abs(old_ref-old.c_base) > 1e-9)):
            raise ValueError(f"Historical replay mismatch {source}: {old.c_base}, {old.r_max}")
        results.append(dict(scale=scale, iid=iid, algorithm=row["algorithm"], rep=row["rep"],
                            sla=scenario, topo_ref=old_ref, ranku_ref=new_ref,
                            topo_cmax=old.c_base, ranku_cmax=fixed.c_base,
                            topo_ok=int(old.feasible), ranku_fixed_sla_ok=int(fixed.feasible),
                            ranku_new_sla_ok=int(moved.feasible), source=row["solution_path"],
                            solution_sha256=row["solution_sha256"], instance_sha256=digest))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    workers = parser.parse_args().workers
    seed = load_config().get("seeds.global")
    items = [item for scale in ["small", "medium"] for item in inputs(scale, seed)]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"workers={workers}, instances={len(items)}, seed={seed}", flush=True)
    all_rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(replay, item) for item in items]
        for future in as_completed(futures):
            batch = future.result()
            all_rows.extend(batch)
            print(len(all_rows), batch[0]["iid"], flush=True)
    import pandas as pd
    runs = pd.DataFrame(all_rows).sort_values(["scale", "iid", "algorithm", "rep"])
    runs.to_csv(OUT / "runs.csv", index=False)
    metrics = ["topo_ref", "ranku_ref", "topo_cmax", "ranku_cmax", "topo_ok",
               "ranku_fixed_sla_ok", "ranku_new_sla_ok"]
    per_instance = runs.groupby(["scale", "algorithm", "iid"])[metrics].mean()
    per_instance.to_csv(OUT / "instances.csv")
    result = per_instance.groupby(level=["scale", "algorithm"]).mean()
    result.to_csv(OUT / "summary.csv")
    write_manifest(dict(workers=workers, seed=seed, code_sha256=code_version()["sha256"],
                        script_sha256=file_hash(__file__), source=str(ROOT),
                        input_manifests={s: file_hash(ROOT / "manifests" / f"main_{s}.json")
                                         for s in ("small", "medium")}), OUT / "manifest.json")
    print(result.to_string())


if __name__ == "__main__":
    main()
