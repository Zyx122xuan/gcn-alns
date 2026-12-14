"""Build once after P5 calibration. Verify all files and split boundaries on reload."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import yaml

from gcnalns.config import load_real_config
from gcnalns.data.instance_builder import instance_to_dict
from gcnalns.data.protocol import ROLES, load_protocol, write_protocol
from gcnalns.data.real_inputs import apply_scenario, base_case, cases, partition, read_pools
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import collect_instances, content_hash, file_hash, write_manifest

P5 = Path("results/real_v1/p5")
ROOT = Path("data/protocols/real_v1")


def checked_lock(cfg):
    lock = load_json(P5/"frozen.json")
    reg = load_json(P5/"registered.json")
    if (lock["registration"] != content_hash(reg) or reg["config_sha256"] != content_hash(cfg.data)
            or reg["plan_sha256"] != file_hash(P5/"PLAN_ZH.md") or reg["windows"] != partition(cfg)
            or lock["grid_sha256"] != file_hash(P5/"grid.csv")
            or lock["baseline_sha256"] != file_hash(P5/"baseline.csv")
            or lock["structural"] != file_hash(P5/"structural.csv")):
        raise ValueError("Frozen calibration mismatch")
    return lock


def validate_boundaries(splits):
    result = {}
    for role, records in splits.items():
        docs = [load_json(r["path"])["meta"] for r in records]
        if any(m["role"] != role or m["schedule_order"] != "ranku" for m in docs):
            raise ValueError("Incorrect split or execution order")
        result[role] = dict(count=len(records), windows=sorted({m["window"] for m in docs}),
                            seeds=sorted({m["seed"] for m in docs}),
                            workflows=sorted({r["workflow_sha256"] for r in records}),
                            resources=len({r["resource_sha256"] for r in records}))
    for a,b in combinations(result,2):
        for key in ("windows","seeds","workflows"):
            if set(result[a][key]) & set(result[b][key]):
                raise ValueError(f"Leakage across {a}/{b}: {key}")
    return result


def save_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Changed frozen input {path}")
    else:
        with path.open("xb") as f:
            f.write(data)


def prepare_real_protocol():
    cfg = load_real_config()
    lock = checked_lock(cfg)
    path = ROOT/"protocol.json"
    if path.exists():
        raise ValueError("Protocol already frozen. Use --check")
    windows = partition(cfg)
    splits, vocab = {}, set()
    for role in ROLES:
        pools, manifest = read_pools(cfg, windows[role])
        if manifest["cache_sha256"] != lock["cache"]:
            raise ValueError("Resource cache changed")
        paths = []
        for key in cases(cfg, role, windows[role]):
            base = base_case(cfg, key, pools, manifest, lock["references"], lock["bounds"])
            if role != "test" and lock["dax"][key["file"]] != base.meta["sha256"]:
                raise ValueError("Learning DAG changed")
            if role == "train":
                vocab.update(n.fault_domain for n in base.continuum.nodes.values())
            for scenario in lock["selection"]:
                inst = apply_scenario(base, scenario, lock)
                item = ROOT/role/key["scale"]/(inst.iid+".json")
                save_once(item,json.dumps(instance_to_dict(inst), ensure_ascii=False,
                                          separators=(",",":"), allow_nan=False).encode())
                paths.append(item)
        splits[role] = collect_instances(paths)
        print(role, len(paths), flush=True)
    cfg["fault_domain"]["vocabulary"] = sorted(vocab)
    for scenario, spec in lock["selection"].items():
        cfg["sla"]["scenarios"][scenario] = {k:spec[k] for k in ("alpha","beta")}
    cfg["sla"]["r_floor"] = lock["floor"]
    cfg["real_v1"]["frozen_mapping"] = dict(cap_ref=lock["references"],bounds=lock["bounds"])
    config_path = P5/"real_config.yaml"
    save_once(config_path, yaml.safe_dump(cfg.data,sort_keys=False).encode())
    boundaries = validate_boundaries(splits)
    write_protocol(path, splits, dict(name="real_v1", windows=windows, boundaries=boundaries,
                   schedule_order="ranku", config_sha256=content_hash(cfg.data),
                   frozen_sha256=content_hash(lock), preregistered_plan=cfg.get("real_v1.protocol"),
                   generalization="Disjoint DAGs and time windows across scales. No feasibility filter."))


def check():
    from gcnalns.config import load_config
    protocol = load_protocol(ROOT/"protocol.json")
    cfg = load_config(P5/"real_config.yaml")
    metadata = protocol["manifest"]["metadata"]
    result = validate_boundaries(protocol["splits"])
    if (metadata["boundaries"] != result or metadata["config_sha256"] != content_hash(cfg.data)
            or metadata["frozen_sha256"] != content_hash(checked_lock(load_real_config()))):
        raise ValueError("Boundary or config mismatch")
    write_manifest(dict(sha256=protocol["sha256"], splits=result), P5/"boundaries.json")
    print(protocol["sha256"], {k:v["count"] for k,v in result.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    if not parser.parse_args().check:
        prepare_real_protocol()
    check()
