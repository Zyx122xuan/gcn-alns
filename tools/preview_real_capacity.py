"""Report A diagnostics only. Do not publish solver instances or change layering defaults."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from gcnalns.algorithms.heft import HEFT
from gcnalns.config import load_config
from gcnalns.core.model import Instance
from gcnalns.core.schedule_eval import check_resource_feasibility, compute_schedule
from gcnalns.data.dax_parser import parse_with_metadata
from gcnalns.data.instance_builder import build_workflow
from gcnalns.data.layering import _minmax, build_nodes
from gcnalns.data.links import build_continuum
from gcnalns.utils.provenance import file_hash, write_manifest


def global_reference(cache, cfg):
    """One equally weighted observation per eligible machine-hour, across all roles."""
    rows = pd.read_parquet(cache, columns=["cpu_util", "mem_util"],
                           filters=[("reason", "==", "eligible")])
    weights = cfg["layering"]["cap_weights"]
    cap = weights["cpu"] * (1 - rows.cpu_util) + weights["mem"] * (1 - rows.mem_util)
    if not len(cap) or not cap.between(0, 1).all() or cap.median() <= 0:
        raise ValueError("Invalid global remaining capacity")
    return float(cap.median()), len(cap)


def preview_nodes(frame, cfg, method, cap_ref=None):
    """Vary only the layer and speed used by no-fault HEFT. Keep raw capacities intact."""
    layer = cfg["layering"]
    nodes = build_nodes(frame.to_dict("records"), cfg)
    if method == "original":
        return nodes
    cpu = 1 - frame.cpu_util.to_numpy()
    mem = 1 - frame.mem_util.to_numpy()
    if method == "relative":
        cpu = _minmax(cpu * frame.cpu_cap.to_numpy())
        mem = _minmax(mem * frame.mem_cap.to_numpy())
    elif method == "tiers":
        cpu = mem = np.zeros(len(frame))
    elif method not in ("absolute", "hybrid"):
        raise ValueError(method)
    if method == "hybrid" and (cap_ref is None or not np.isfinite(cap_ref) or cap_ref <= 0):
        raise ValueError("Hybrid mapping needs a positive global cap_ref")
    weights = layer["cap_weights"]
    cap = weights["cpu"] * cpu + weights["mem"] * mem
    load = np.array([n.load for n in nodes.values()])
    var = np.array([n.load_var for n in nodes.values()])
    q = layer["q_weights"]
    quality = q["cap"] * cap + q["load"] * (1-load) + q["var"] * (1-var)
    order = np.argsort(-quality)
    cloud = round(layer["split"]["cloud"] * len(nodes))
    edge = round(layer["split"]["edge"] * len(nodes))
    labels = np.full(len(nodes), "device", dtype=object)
    labels[order[:cloud]] = "cloud"
    labels[order[cloud:cloud+edge]] = "edge"
    labels[(labels == "cloud") & (var >= np.quantile(var, .8))] = "edge"
    if method != "tiers":
        labels[cap <= np.quantile(cap, .2)] = "device"
    for k, node in nodes.items():
        node.layer = labels[k]
        if method in ("tiers", "hybrid"):
            factor = cfg["real_v1"]["preview"]["tier_factors"][node.layer]
            if method == "hybrid":
                bounds = cfg["real_v1"]["preview"]["hybrid_multiplier_bounds"]
                factor *= np.clip(cap[k] / cap_ref, *bounds)
        else:
            factor = layer["fk_base"] + layer["fk_scale"] * cap[k]
        node.compute = float(cfg["f_std"] * factor)
    return nodes


def preview_cases(legacy=False):
    cfg = load_config()
    opts = cfg["real_v1"]["preview"]
    root = Path("data/real")
    manifest = json.loads((root / "alibaba_manifest.json").read_text(encoding="utf8"))
    cache = root / manifest["cache"]
    if file_hash(cache) != manifest["cache_sha256"] or manifest["config"] != cfg["real_v1"]["trace"]:
        raise ValueError("Snapshot or configuration changed")
    cap_ref, hours = global_reference(cache, cfg)
    previews = pd.read_parquet(cache, filters=[("role", "==", "preview"), ("reason", "==", "eligible")])
    workflows = [parse_with_metadata(Path("data/raw/pegasus_dax") / p) for p in opts["small_files"]]
    n = cfg["scales"]["resource_nodes"]["small"]
    for tier in ("low", "medium", "high"):
        pool = previews[previews.tier == tier].sort_values("machine_id")
        if pool.window.nunique() != 1:
            raise ValueError("Expected a single held-out preview window per tier")
        window = int(pool.window.iloc[0])
        seed = opts["seed"] + window
        sample = pool.iloc[np.random.default_rng(seed).choice(len(pool), size=n, replace=False)]
        methods = ("relative", "tiers", "absolute")
        for method in (("original",) + methods if legacy else methods + ("hybrid",)):
            nodes = preview_nodes(sample, cfg, method, cap_ref)
            key = dict(tier=tier, window=window, seed=seed, method=method)
            yield cfg, key, sample, nodes, workflows, manifest, cap_ref, hours


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--legacy", action="store_true", help="Reproduce the initial report A tables")
    legacy = cli.parse_args().legacy
    out = Path("results/real_v1")
    if not legacy:
        out /= "preview_v2"
    out.mkdir(parents=True, exist_ok=True)
    stats, runs, samples = [], [], []
    for cfg, key, sample, nodes, workflows, manifest, cap_ref, hours in preview_cases(legacy):
        for k, node in nodes.items():
            row = sample.iloc[k]
            samples.append(dict(**key, node=k, machine_id=row.machine_id, layer=node.layer,
                                compute=node.compute, load=node.load, var_norm=node.load_var,
                                remaining=1-node.load))
        counts = Counter(node.layer for node in nodes.values())
        f = [node.compute for node in nodes.values()]
        stats.append(dict(**key, cloud=counts["cloud"], edge=counts["edge"], device=counts["device"],
                          mean=np.mean(f), **{f"p{p}": np.percentile(f, p) for p in (0, 10, 50, 90, 100)}))
        continuum, factory = build_continuum(nodes, cfg, materialize=True)
        for raw, meta in workflows:
            iid = f"preview_{raw['name']}_{key['tier']}_{key['method']}_real"
            instance = Instance(iid, build_workflow(raw, cfg), continuum, 0, 0,
                                {**meta, **key, "data_source": "pegasus_dax+alibaba_v2018",
                                 "raw": manifest["raw"], "start_s": int(sample.start_s.iloc[0]),
                                 "end_s": int(sample.end_s.iloc[0])})
            solution = HEFT(cfg).schedule(instance)
            schedule = compute_schedule(instance, solution, factory, cfg)
            runs.append(dict(**key, iid=iid, workflow=raw["name"], file=meta["file"],
                             sha256=meta["sha256"], tasks=meta["tasks"], makespan_s=schedule.cmax,
                             resource_ok=check_resource_feasibility(instance, solution)))
    if legacy:
        cols = ["tier", "window", "seed", "node", "machine_id"]
        pd.DataFrame(samples)[cols].drop_duplicates().to_csv(out / "preview_machines.csv", index=False)
    else:
        write_manifest(dict(cap_ref=cap_ref, eligible_hours=hours, cache_sha256=manifest["cache_sha256"],
                            settings=cfg["real_v1"]["preview"], f_std=cfg["f_std"],
                            script_sha256=file_hash(__file__)), out / "settings.json")
        pd.DataFrame(samples).to_csv(out / "nodes.csv", index=False)
    for suffix, rows in (("capacity", stats), ("heft", runs)):
        pd.DataFrame(rows).to_csv(out / (("preview_" if legacy else "") + suffix + ".csv"), index=False)
    print(pd.DataFrame(stats).round(2).to_string(index=False))
    print(pd.DataFrame(runs).pivot(index=["tier", "method"], columns="workflow", values="makespan_s").round(2))


if __name__ == "__main__":
    main()
