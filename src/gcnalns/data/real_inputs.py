"""Resource sampling and training-only calibration for real_v1."""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.io import load_json
from ..utils.provenance import file_hash
from .layering import build_nodes


CACHE = Path("data/real/alibaba_v2018_machine_windows.parquet")
DAX = Path("data/raw/pegasus_dax")
LAYERS = ("cloud", "edge", "device")


def partition(cfg, cache=CACHE):
    summary = pd.read_csv(Path(cache).with_name("alibaba_windows.csv"))
    result = {}
    for tier in cfg["scales"]["load_levels"]:
        windows = sorted(summary.loc[(summary.role == "selected") & (summary.tier == tier), "window"])
        i = 0
        for role, count in cfg.get("real_v1.protocol.windows").items():
            result.setdefault(role, {})[tier] = windows[i:i+count]
            i += count
        if i != len(windows):
            raise ValueError("Window plan does not match P3")
    flat = [w for tiers in result.values() for ws in tiers.values() for w in ws]
    if len(flat) != len(set(flat)):
        raise ValueError("Duplicate window")
    return result


def read_pools(cfg, windows, cache=CACHE):
    cache = Path(cache)
    manifest = load_json(cache.with_name("alibaba_manifest.json"))
    if manifest["cache_sha256"] != file_hash(cache) or manifest["config"] != cfg.get("real_v1.trace"):
        raise ValueError("P3 inputs changed")
    flat = [w for ws in windows.values() for w in ws]
    rows = pd.read_parquet(cache, filters=[("window", "in", flat), ("reason", "==", "eligible")])
    pools = {int(w): g.sort_values("machine_id").reset_index(drop=True) for w, g in rows.groupby("window")}
    for tier, ws in windows.items():
        for w in ws:
            if (not pools[w].tier.eq(tier).all() or pools[w].machine_id.duplicated().any()
                    or not pools[w].role.eq("selected").all()):
                raise ValueError(f"Invalid machine pool {w}")
    return pools, manifest


def sample_pool(pool, size, seed, sampling="cluster", c=5):
    """Uniform ordering of distinct first-level domains, then machines within domain."""
    rng = np.random.default_rng(seed)
    if sampling == "random":
        indices = rng.choice(len(pool), size, replace=False)
    elif sampling == "cluster":
        if c <= 0 or pool.failure_domain_1.isna().any():
            raise ValueError("Cluster sampling requires a positive cap and complete first-level domains")
        groups = list(pool.groupby("failure_domain_1", sort=True).indices.values())
        indices = []
        for j in rng.permutation(len(groups)):
            members = groups[j]
            n = min(c, len(members), size-len(indices))
            indices.extend(rng.choice(members, n, replace=False))
            if len(indices) == size:
                break
        if len(indices) != size:
            raise ValueError("Insufficient machines under the domain cap")
    else:
        raise ValueError(f"Unknown sampling method {sampling}")
    return pool.iloc[indices].to_dict("records")


def layer_references(cfg, training_pools):
    """Each eligible machine-hour enters once. No sampled or validation data."""
    values = {layer: [] for layer in LAYERS}
    for pool in training_pools.values():
        nodes = build_nodes(pool.to_dict("records"), cfg, capacity_mode="absolute")
        for node in nodes.values():
            values[node.layer].append(1-node.load)
    refs = {k: float(np.median(v)) for k, v in values.items()}
    return refs, {k: len(v) for k, v in values.items()}


def draw(cfg, pool, size, seed, sampling=None):
    plan = cfg.get("real_v1.protocol")
    return sample_pool(pool, size, seed, sampling or plan["sampling"], plan["cluster_cap"])


def cases(cfg, role, windows):
    plan = cfg.get("real_v1.protocol")
    index = 0
    for tier, ws in windows.items():
        counts = plan["test_reps"][tier] if role == "test" else {"small": len(ws)}
        for scale, count in counts.items():
            files = plan["files"][scale if role == "test" else role]
            for j, file in enumerate(files):
                for rep in range(count):
                    w = ws[(rep+j) % len(ws)]
                    seed = plan["seed"] + {"train": 0, "val": 10000, "test": 20000}[role] + index
                    index += 1
                    yield dict(role=role, scale=scale, load=tier, file=file, window=w, seed=seed, rep=rep)


def case_meta(key, machines, manifest, options, sampling):
    return {**key, "data_source": "pegasus_dax+alibaba_v2018", "raw": manifest["raw"],
            "start_s": int(machines[0]["start_s"]), "end_s": int(machines[0]["end_s"]),
            "machine_ids": [m["machine_id"] for m in machines], "sampling": sampling,
            "node_options": options, "schedule_order": "ranku"}


@lru_cache(maxsize=32)
def workflow(path):
    from .dax_parser import parse_with_metadata
    return parse_with_metadata(path)


def base_case(cfg, key, pools, manifest, refs, bounds, *, sampling=None, fd_source=None,
              capacity_mode=None, dax_dir=DAX):
    from .instance_builder import build_instance
    plan = cfg.get("real_v1.protocol")
    size = cfg["scales"]["resource_nodes"][key["scale"]]
    sampling = sampling or plan["sampling"]
    machines = draw(cfg, pools[key["window"]], size, key["seed"], sampling)
    raw, dax = workflow(Path(dax_dir) / key["file"])
    options = dict(cap_ref=refs, bounds=bounds, fd_source=fd_source or cfg.get("layering.fd_source"),
                   capacity_mode=capacity_mode or cfg.get("layering.capacity_mode"))
    meta = {**dax, **case_meta(key, machines, manifest, options, sampling),
            "cluster_cap": plan["cluster_cap"] if sampling == "cluster" else None}
    ident = "_".join([key["role"], raw["name"], key["scale"], key["load"], f"r{key['rep']}"])
    return build_instance(raw, machines, cfg, ident+"_real", meta=meta, node_options=options)


def apply_scenario(base, scenario, lock):
    if "f4" in base.meta:
        raise ValueError("Use apply_f4_sla for F4 profiles instead of legacy beta/floor locks")
    selected = lock["selection"][scenario]
    t = base.meta["t_ref"]
    return replace(base, iid=base.iid.removesuffix("_real")+f"_{scenario}_real",
                   deadline=t*selected["alpha"], recovery_window=max(lock["floor"],t*selected["beta"]),
                   meta={**base.meta, "sla_scenario": scenario, "alpha": selected["alpha"],
                         "beta": selected["beta"], "r_floor": lock["floor"]})


def generate_batch(cfg, out, scale, n, load, seed, scenarios, iid_prefix, overwrite,
                   wf_source, dax_dir, res_source, alibaba_cache, fd_source, sampling,
                   cluster_cap, capacity_mode):
    """Standalone controls. Protocol publication uses prepare_real_protocol instead."""
    from copy import deepcopy
    from ..config import Config, load_config
    from ..utils.io import save_json
    from . import pegasus_parser, synthetic
    from .instance_builder import build_instance, instance_to_dict

    if wf_source not in {"dax","wfcommons","synthetic"} or res_source not in {"alibaba","synthetic"}:
        raise ValueError("Unsupported data source")
    cfg = Config(deepcopy(cfg.data))
    if res_source == "alibaba" and cfg.get("real_v1.frozen_mapping") is None:
        frozen = load_config("results/real_v1/p5/real_config.yaml")
        cfg["real_v1"]["frozen_mapping"] = frozen.get("real_v1.frozen_mapping")
        if cfg.get("recovery.model") != "f4":
            cfg.data["sla"] = frozen["sla"]
    cfg.data["schedule"] = dict(cfg["real_v1"]["schedule"])
    plan = cfg.get("real_v1.protocol")
    if cluster_cap is not None:
        plan["cluster_cap"] = cluster_cap
    root = Path(dax_dir or DAX)
    if cfg.get("recovery.model") == "f4" and wf_source == "dax":
        cfg["f4"]["inputs"]["dax_dir"] = str(root)
    sources = (sorted(root.glob("*.json")) if wf_source == "wfcommons" else
               [root/file for file in plan["files"][scale]] if wf_source == "dax"
               else cfg["workflow_types"])
    if not sources or n < 1:
        raise ValueError("Expected a positive size and at least one workflow")
    tiers = scenarios or ["tight","medium","loose"]
    if res_source == "alibaba":
        cache = Path(alibaba_cache or CACHE)
        windows = partition(cfg, cache)["test"][load]
        pools, manifest = read_pools(cfg, {load:windows}, cache)
    base_seed = seed if seed is not None else plan["seed"]+40000
    paths = []
    size = cfg["scales"]["resource_nodes"][scale]
    for i in range(n):
        index, scenario = divmod(i,len(tiers))
        src = sources[index % len(sources)]
        run_seed = base_seed + index
        if wf_source == "dax":
            raw, details = workflow(src)
        elif wf_source == "wfcommons":
            raw = pegasus_parser.parse(src)
            details = dict(file=src.name, sha256=file_hash(src))
        else:
            raw = synthetic.generate_raw_workflow(src,cfg["scales"]["workflow_tasks"][scale],run_seed)
            details = {}
        meta = dict(**details, scale=scale,load=load,seed=run_seed,schedule_order="ranku")
        if res_source == "alibaba":
            w = windows[index % len(windows)]
            mode = sampling or plan["sampling"]
            machines = draw(cfg,pools[w],size,run_seed,mode)
            opts = dict(**cfg.get("real_v1.frozen_mapping"),
                        fd_source=fd_source or cfg.get("real_v1.mapping.fd_source"),
                        capacity_mode=capacity_mode or cfg.get("real_v1.mapping.capacity_mode"))
            meta.update(case_meta({"window":w},machines,manifest,opts,mode))
            meta["cluster_cap"] = plan["cluster_cap"] if mode=="cluster" else None
        else:
            machines = synthetic.generate_raw_machines(size,cfg["scales"]["load_levels"][load],run_seed+10000)
            opts = dict(capacity_mode="synthetic",fd_source="hash")
        meta["data_source"] = {"dax":"pegasus_dax"}.get(wf_source,wf_source)+"+"+(
            "alibaba_v2018" if res_source=="alibaba" else res_source)
        iid = f"{iid_prefix or 'sample'}_{Path(src).stem}_{scale}_{load}_{tiers[scenario]}_{run_seed}_real"
        path = out/(iid+".json")
        if path.exists() and not overwrite:
            raise ValueError(f"Refusing to replace {path}")
        inst = build_instance(raw,machines,cfg,iid,tiers[scenario],meta,node_options=opts)
        save_json(instance_to_dict(inst,materialize_links=size<=60,cfg=cfg),path)
        paths.append(path)
    return paths
