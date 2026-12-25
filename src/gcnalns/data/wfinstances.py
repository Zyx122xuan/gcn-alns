"""WfInstances (WfFormat 1.5) execution traces as raw workflows for build_instance.

Same conventions as dax_parser: runtime in seconds, one core and one memory unit per task,
edge volume = bytes of the files the parent writes and the child reads, zero for a pure
control dependency. Nothing is resampled. Every replacement is listed in the metadata.
"""
import hashlib
import json
import math
from collections import Counter, defaultdict
from graphlib import TopologicalSorter
from pathlib import Path
from statistics import median


def _kind(name):
    """Task type: the name without its trailing instance number."""
    for mark in ("_ID", "-ID"):
        if mark in name:
            return name.rsplit(mark, 1)[0]
    return name.rstrip("0123456789").rstrip("_-") or name


def parse_with_metadata(path, name):
    path = Path(path)
    data = path.read_bytes()
    doc = json.loads(data)
    spec, trace = doc["workflow"]["specification"], doc["workflow"]["execution"]
    jobs = {t["id"]: t for t in spec["tasks"]}
    runs = {t["id"]: t for t in trace["tasks"]}
    if len(jobs) != len(spec["tasks"]) or set(jobs) != set(runs):
        raise ValueError(f"{path.name}: duplicate IDs or tasks without an execution record")
    size = {}
    for f in spec.get("files", []):
        if f["id"] in size:
            raise ValueError(f"{path.name}: duplicate file {f['id']}")
        size[f["id"]] = f.get("sizeInBytes")
    ids = {j: i for i, j in enumerate(jobs)}
    parents = {j: list(dict.fromkeys(t.get("parents") or [])) for j, t in jobs.items()}
    if any(p not in jobs or p == j for j, ps in parents.items() for p in ps):
        raise ValueError(f"{path.name}: unknown parent or self loop")
    order = list(TopologicalSorter(parents).static_order())     # raises on a cycle
    kind = {j: _kind(t.get("name") or j) for j, t in jobs.items()}

    changes, positive = [], defaultdict(list)
    value = {j: float(runs[j]["runtimeInSeconds"]) for j in jobs}
    if any(not math.isfinite(v) or v < 0 for v in value.values()):
        raise ValueError(f"{path.name}: invalid runtime")
    for j, v in value.items():
        if v > 0:
            positive[kind[j]].append(v)
    known = [v for vs in positive.values() for v in vs]
    for j, v in value.items():
        if v == 0:
            pool, method = (positive[kind[j]], "job_type") if positive[kind[j]] else (known, "all_tasks")
            value[j] = median(pool)
            changes.append(dict(target=j, kind=kind[j], method=method, unit="s", original=v, replacement=value[j]))

    outputs = {j: set(t.get("outputFiles") or []) for j, t in jobs.items()}
    inputs = {j: set(t.get("inputFiles") or []) for j, t in jobs.items()}
    writers = defaultdict(set)
    for j, fs in outputs.items():
        for f in fs:
            writers[f].add(j)
    files, control, unknown, stray = {}, 0, set(), 0
    for b, ps in parents.items():
        for f in inputs[b]:
            stray += bool(writers.get(f)) and not (writers[f] & (set(ps) | {b}))
        for a in ps:
            shared = outputs[a] & inputs[b]
            control += not shared
            unknown |= {f for f in shared if size.get(f) is None}
            files[ids[a], ids[b]] = sum(size.get(f) or 0 for f in shared)/1e6
    finish = {}
    for j in order:
        finish[j] = value[j]+max((finish[p] for p in parents[j]), default=0.)
    children = {p for ps in parents.values() for p in ps}
    levels = {}
    for j in order:
        levels[j] = 1+max((levels[p] for p in parents[j]), default=0)
    meta = dict(data_source="wfinstances", file=path.name, sha256=hashlib.sha256(data).hexdigest(),
                size_source="shared_files", tasks=len(jobs), edges=len(files),
                entries=sum(not ps for ps in parents.values()), exits=len(jobs)-len(children),
                critical_path_s=max(finish.values()), depth=max(levels.values()),
                width=max(Counter(levels.values()).values()), acyclic=True, control_edges=control,
                runtime_imputed=len(changes), unknown_sizes=len(unknown), stray_inputs=stray,
                task_kinds=len(set(kind.values())), imputed=bool(changes), changes=changes)
    raw = dict(name=name, jobs={ids[j]: dict(runtime=value[j], cpu=1.0, mem=1.0) for j in jobs},
               edges=sorted(files), files=files)
    return raw, meta
