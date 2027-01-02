"""Task X small instances. Build with the supplied constructor, or audit without HEFT."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from gcnalns.config import load_f43_config
from gcnalns.data.instance_builder import instance_to_dict
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import config_hash, content_hash, file_hash
from results.f43_followup import small_opt_reference as reference

SLAS = ("tight", "medium", "loose")
PREREG = "327665ce3f2730528bfd97ed2b84c817bcc53f1e20e23c7530f6450e9c6b8ab5"
CONSTRUCTOR = "ff29017aba5319f1a27c2ee0a4bf0cd66f37d74d24a93c2d5b6a44ae610c543f"
PARENT_LOCK = {"dry": "6d6ff90cff22d9ee2ef43d73cec0621272aeb11032846c9b9f6446bdecc43e75",
               "formal": "0f8e88f650334b06d53850fe96f7eb1bf89a78650fdabfb01e44bfa49fbf4b6d"}


def require(ok, *message):
    if not ok:
        raise ValueError(*message)


def panel(kind):
    require(kind in PARENT_LOCK, "Unregistered panel", kind)
    require(file_hash(HERE / "PREREG_ZH.md") == PREREG
            and file_hash(reference.__file__) == CONSTRUCTOR, "Task X registration changed")
    suffix = "dry" if kind == "dry" else ""
    source = ROOT / "results/f43_formal" / suffix / "lock.json"
    require(file_hash(source) == PARENT_LOCK[kind], "W lock changed", kind)
    old = load_json(source)
    require(old["kind"] == kind and content_hash(old["cases"]) == old["cases_sha256"]
            and config_hash(load_f43_config()) == old["config_hash"], "W configuration or cases")
    eligible = [row for row in old["cases"] if row["load"] == "medium" and row["sla"] == "tight"]
    if kind == "dry":
        plan = [(eligible[0], 6, 0, 139000000), (eligible[1], 8, 1, 139000001)]
    else:
        selected = [row for row in eligible if row["g"] == 0]
        require([row["w"] for row in selected] == list(range(13)), "W g=0 coverage")
        plan = [(row, n, r, None) for row in selected for n in (6, 8) for r in (0, 1)]
    graphs = {(g["w"], g["g"]): g for g in old["graphs"]}
    for row, _, _, _ in plan:
        graph = graphs[row["w"], row["g"]]
        path = ROOT / row["path"]
        require(path.parent == source.parent / "instances" and file_hash(path) == row["sha"],
                "W parent snapshot changed", path)
        meta = load_json(path)["meta"]
        require(meta["file"] == graph["file"] and meta["graph"] == graph["path"] == row["graph"]
                and meta["sha256"] == graph["sha256"]
                and file_hash(ROOT / "data/wfinstances" / graph["file"]) == graph["sha256"],
                "W source graph changed", path)
    return HERE / suffix / "small", plan


def put(path, data):
    payload = (json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
               + "\n").encode("utf8")
    if path.exists():
        require(path.read_bytes() == payload, "Refusing to overwrite", path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(payload)


def case(parent, n, r, sla, doc, path):
    meta, sample = doc["meta"], doc["meta"]["sample"]
    fields = {k: parent[k] for k in ("family", "graph", "w", "g", "load", "window")}
    return dict(**fields, iid=doc["iid"], path=path.relative_to(ROOT).as_posix(), sha=file_hash(path),
                n=n, e=len(doc["edges"]), r=r, size="small", sla=sla, D=doc["deadline"],
                W=doc["recovery_window"], t_ref=meta["t_ref"], external_retry="file",
                source_path=parent["path"], source_iid=parent["iid"], source_sha256=parent["sha"],
                graph_sha256=sample["graph_sha256"], first_seed=sample["first_seed"],
                seed=sample["seed"], sample=sample)


def build(kind):
    out, plan = panel(kind)
    cfg, rows = load_f43_config(), []
    for parent, n, r, first in plan:
        kwargs = {} if first is None else {"first_seed": first}
        try:
            variants = reference.small_triplet(ROOT / parent["path"], n, r, cfg, **kwargs)
        except reference.SmallDrawError as exc:
            put(out / "failed_draw.json", dict(source=parent["iid"], n=n, r=r, attempts=exc.attempts))
            raise
        for sla in SLAS:
            doc = instance_to_dict(variants[sla])
            path = out / "instances" / (doc["iid"] + ".json")
            put(path, doc)
            rows.append(case(parent, n, r, sla, doc, path))
    lock = dict(kind=kind, prereg_sha256=PREREG, reference_sha256=CONSTRUCTOR,
                parent_lock_sha256=PARENT_LOCK[kind], config_hash=config_hash(cfg),
                cases_sha256=content_hash(rows), cases=rows)
    check_rows(out, plan, rows)
    put(out / "lock.json", lock)
    return lock


def check_seeds(sample, first):
    history = sample["attempts"]
    require(1 <= len(history) <= 21 and sample["first_seed"] == first,
            "Invalid first seed or attempt count")
    for k, attempt in enumerate(history):
        require(attempt["seed"] == first + 1000*k, "Retry seed", k)
        if k == len(history)-1:
            require(attempt == {"seed": sample["seed"], "error": None}, "Final attempt")
        else:
            error = attempt["error"]
            require(isinstance(error, str) and (
                error in ("no connected part of this size",
                          "F4 reference HEFT could not construct a capacity-feasible placement")
                or re.fullmatch(r"no capacity for F4 HEFT task [0-9]+", error)),
                "Unregistered retry", k)


def check_sla(doc, tier, cfg):
    meta = doc["meta"]
    sc = cfg["sla"]["scenarios"][tier]
    t, a, b = meta["t_ref"], sc["alpha"], sc["beta"]
    d, w = a*t, b*t
    require(math.isfinite(t) and t > 0 and meta["sla_scenario"] == tier
            and (meta["alpha"], meta["beta"], doc["deadline"], doc["recovery_window"]) == (a, b, d, w)
            and meta["f4"]["original_sla"] == dict(t_ref=t, alpha=a, beta=b, deadline=d, recovery_window=w)
            and meta["f4"]["sla"] == dict(mode="reference", tier=tier, t_ref=t, alpha=a, beta=b,
                                          deadline_s=d, task_delay_s=w), "SLA mismatch", doc["iid"])


def check_bytes(spec, source, doc):
    """Rebuild per-parent file sets, then order boundary deliveries by declaration."""
    tasks = spec["tasks"]
    ids = {task["id"]: i for i, task in enumerate(tasks)}
    sizes = {f["id"]: f["sizeInBytes"] for f in spec["files"]}
    require(len(ids) == len(tasks) and len(sizes) == len(spec["files"])
            and all(type(b) is int and b >= 0 for b in sizes.values()), "Invalid source table")
    outputs = [set(task.get("outputFiles") or []) for task in tasks]
    written = set().union(*outputs)
    sample, f4 = doc["meta"]["sample"], doc["meta"]["f4"]
    selected = sample["task_indices"]
    positions = {old: new for new, old in enumerate(selected)}
    require(sample["task_ids"] == [tasks[i]["id"] for i in selected], "Task IDs")
    require(sample["external_sources"].keys() == f4["external"].keys() == doc["tasks"].keys(),
            "External input keys")
    for new, old in enumerate(selected):
        task, key = tasks[old], str(new)
        read = task.get("inputFiles") or []
        first = {f: j for j, f in reversed(list(enumerate(read)))}
        events = [(j, -1, None, f, sizes[f]) for j, f in enumerate(read)
                  if f not in written and sizes[f] > 0]
        native = [e[-1] for e in events]
        before = sum(native)
        native_cloud = [dict(layer="cloud", mb=before/1e6)] if native else []
        if len(native) > 1:
            native_cloud[0]["files_bytes"] = native
        require(source["meta"]["f4"]["external"][str(old)] == native_cloud, "Parent native files", old)
        inside = 0
        parents = list(dict.fromkeys(ids[p] for p in task.get("parents") or []))
        require(set(parents) == {a for a, b in source["edges"] if b == old}, "Parent edges", old)
        for rank, p in enumerate(parents):
            shared = outputs[p].intersection(first)
            amount = sum(sizes[f] for f in shared)
            require(source["data"][f"{p},{old}"] == amount/1e6, "Parent edge bytes", p, old)
            before += amount
            if p in positions:
                inside += amount
                require(doc["data"][f"{positions[p]},{new}"] == amount/1e6, "Retained edge bytes", p, old)
            else:
                events.extend((first[f], rank, p, f, sizes[f]) for f in shared if sizes[f] > 0)
        ordered = [dict(parent=p, file=f, bytes=b) for _, _, p, f, b in sorted(events)]
        require(sample["external_sources"][key] == ordered, "External file provenance", old)
        parts = [item["bytes"] for item in ordered]
        require(before == inside + sum(parts), "Input bytes not conserved", old)
        cloud = [dict(layer="cloud", mb=sum(parts)/1e6)] if parts else []
        if len(parts) > 1:
            cloud[0]["files_bytes"] = parts
        require(f4["external"][key] == cloud, "Cloud file boundaries", old)
        require(f4["output_mb"][key] == sum(sizes[f] for f in outputs[old])/1e6, "Output bytes", old)


def check_sample(parent, n, r, first, doc):
    source = load_json(ROOT / parent["path"])
    old, meta = source["meta"], doc["meta"]
    sample, f4 = meta["sample"], meta["f4"]
    require(all(old[k] == meta[k] for k in ("family", "graph", "file", "sha256", "w", "g", "load", "window"))
            and source["workflow_name"] == doc["workflow_name"]
            and sample["source_iid"] == source["iid"] == parent["iid"]
            and sample["source_sha256"] == parent["sha"] and sample["graph_sha256"] == old["sha256"]
            and sample["r"] == r and sample["per_layer"] == 2 and meta["seed"] == sample["seed"]
            and meta["external_retry"] == "file", "Source identity or settings")
    check_seeds(sample, 130000000 + 100*parent["w"] + 10*n + r if first is None else first)
    selected, nodes = sample["task_indices"], sample["node_indices"]
    require(len(selected) == n and selected == sorted(set(selected)), "Task indices")
    require(len(nodes) == len(set(nodes)) == 6
            and sample["machine_ids"] == meta["machine_ids"] == [old["machine_ids"][i] for i in nodes],
            "Machine IDs")
    require(doc["nodes"] == {str(j): source["nodes"][str(i)] for j, i in enumerate(nodes)}, "Node attributes")
    for layer in ("cloud", "edge", "device"):
        domains = [v["fault_domain"] for v in doc["nodes"].values() if v["layer"] == layer]
        require(len(domains) == len(set(domains)) == 2, "Fault domains", layer)
    pos = {i: j for j, i in enumerate(selected)}
    require(doc["tasks"] == {str(j): source["tasks"][str(i)] for i, j in pos.items()}, "Task attributes")
    for field in ("output_mb", "resident_mem"):
        require(f4[field] == {str(j): old["f4"][field][str(i)] for i, j in pos.items()}, field)
    provenance = dict(old["f4"]["provenance"])
    provenance["proxy_tasks"] = [pos[i] for i in provenance["proxy_tasks"] if i in pos]
    require(f4["provenance"] == provenance and all(f4[k] == old["f4"][k] for k in ("schema", "revision")),
            "F4 metadata")
    edges = [[pos[a], pos[b]] for a, b in source["edges"] if a in pos and b in pos]
    require(doc["edges"] == edges and doc["data"].keys() == {f"{a},{b}" for a, b in edges},
            "Induced graph edges")
    reached = {0}
    for _ in range(n-1):
        for a, b in edges:
            if a in reached or b in reached:
                reached.update((a, b))
    require(len(reached) == n, "Disconnected sample")
    spec = load_json(ROOT / "data/wfinstances" / old["file"])["workflow"]["specification"]
    check_bytes(spec, source, doc)


def check_rows(out, plan, rows):
    cfg = load_f43_config()
    require(len(rows) == 3 * len(plan), "SLA count")
    for key in ("iid", "path", "sha"):
        require(len({r[key] for r in rows}) == len(rows), "Duplicate", key)
    require(len({(r["w"], r["g"], r["n"], r["r"], r["sla"]) for r in rows}) == len(rows),
            "Duplicate sample key")
    require({ROOT / r["path"] for r in rows} == set((out / "instances").glob("*.json")),
            "Extra or missing snapshot")
    for index, (parent, n, r, first) in enumerate(plan):
        triplet = rows[3*index:3*index+3]
        seed, used = triplet[0]["first_seed"], triplet[0]["seed"]
        stem = (f"small_w{parent['w']:02d}g{parent['g']}_{parent['sha'][:16]}"
                f"_n{n}_p2_r{r}_{seed}_{used}")
        base = None
        for sla, row in zip(SLAS, triplet, strict=True):
            path = ROOT / row["path"]
            require(row["iid"] == f"{stem}_{sla}" and path == out / "instances" / (row["iid"] + ".json"),
                    "Unexpected identifier or path", path)
            doc = load_json(path)
            require(case(parent, n, r, sla, doc, path) == row, "Row mismatch", path)
            check_sla(doc, sla, cfg)
            if base is None:
                check_sample(parent, n, r, first, doc)
            # All data except the tier, limits and their bookkeeping must match.
            for k in ("iid", "deadline", "recovery_window"):
                doc.pop(k)
            for k in ("sla_scenario", "alpha", "beta"):
                doc["meta"].pop(k)
            for k in ("original_sla", "sla"):
                doc["meta"]["f4"].pop(k)
            require(base is None or base == doc, "SLA variant mismatch", path)
            base = doc


def audit(kind):
    out, plan = panel(kind)
    lock = load_json(out / "lock.json")
    require(lock["kind"] == kind and lock["reference_sha256"] == CONSTRUCTOR
            and lock["prereg_sha256"] == PREREG and lock["parent_lock_sha256"] == PARENT_LOCK[kind]
            and config_hash(load_f43_config()) == lock["config_hash"]
            and content_hash(lock["cases"]) == lock["cases_sha256"], "Changed small lock", kind)
    check_rows(out, plan, lock["cases"])
    return lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("dry", "formal"))
    parser.add_argument("--check", action="store_true", help="verify locked inputs without scheduling")
    args = parser.parse_args()
    result = (audit if args.check else build)(args.kind)
    print(args.kind, len(result["cases"]), "cases", result["cases_sha256"])
