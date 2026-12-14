"""DAX dependency and transfer parsing shared by the two size conventions."""
import hashlib
import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path
from statistics import median


def read_jobs(root):
    jobs = {j.attrib["id"]: j for j in root.findall("{*}job")}
    if len(jobs) != len(root.findall("{*}job")):
        raise ValueError("Duplicate job ID")
    return jobs


def transfers(jobs, root):
    """Yield every dependency, even if no input file is declared on the child."""
    files = defaultdict(dict)
    for jid, job in jobs.items():
        for use in job.findall("{*}uses"):
            link = use.attrib["link"]
            if link not in ("input", "output"):
                raise ValueError(f"Unexpected link on {jid}: {link}")
            group = files[jid, link]
            name = use.attrib["file"]
            if name in group:
                raise ValueError(f"Duplicate file on {jid}: {name}")
            group[name] = int(use.attrib["size"])
    for child in root.findall("{*}child"):
        b = child.attrib["ref"]
        for parent in child.findall("{*}parent"):
            a = parent.attrib["ref"]
            outputs, inputs = files[a, "output"], files[b, "input"]
            kind = jobs[a].attrib["name"], jobs[b].attrib["name"]
            pairs = [(f, outputs[f], inputs[f]) for f in sorted(outputs.keys() & inputs.keys())]
            yield a, b, kind, pairs


@dataclass(frozen=True)
class EdgeVolume:
    parent_bytes: float
    child_bytes: float
    source: str


def edge_volumes(edges):
    """Keep control edges at zero. Only observed transfers can supply medians."""
    volumes = {}
    observed = defaultdict(list)
    invalid = {}
    for a, b, kind, pairs in edges:
        key = (a, b)
        if key in volumes or key in invalid:
            raise ValueError(f"Duplicate dependency: {key}")
        if not pairs:
            volumes[key] = EdgeVolume(0, 0, "control")
        elif any(min(o, i) < 0 for _, o, i in pairs):
            invalid[key] = kind
        else:
            size = EdgeVolume(sum(o for _, o, _ in pairs), sum(i for _, _, i in pairs),
                              "observed")
            volumes[key] = size
            observed[kind].append(size)
    if invalid and not observed:
        raise ValueError("No observed transfers for negative sizes. Fixed fallback not configured.")
    known = [e for group in observed.values() for e in group]
    for key, kind in invalid.items():
        donors = observed.get(kind, known)
        source = "type_median" if kind in observed else "dag_median"
        volumes[key] = EdgeVolume(median(e.parent_bytes for e in donors),
                                  median(e.child_bytes for e in donors), source)
    return volumes


def _positive_times(jobs):
    result = defaultdict(list)
    for job in jobs.values():
        value = float(job.attrib["runtime"])
        if not math.isfinite(value):
            raise ValueError("Non-finite DAX runtime")
        if value > 0:
            result[job.attrib["name"]].append(value)
    return result


def parse_with_metadata(path, *, size_source="parent"):
    """Return a synthetic-compatible workflow and separate provenance for the builder."""
    if size_source not in ("parent", "child"):
        raise ValueError("Expected parent or child size_source")
    path = Path(path)
    family = path.stem.split("_")[0]
    name = {"Inspiral": "LIGO", "Sipht": "SIPHT"}.get(family, family)
    data = path.read_bytes()
    root = ET.fromstring(data)
    jobs = read_jobs(root)
    if (root.tag.split("}")[-1] != "adag" or not jobs
            or len(jobs) != int(root.get("jobCount", len(jobs)))):
        raise ValueError("Invalid DAX root or job count")
    ids = {jid: i for i, jid in enumerate(jobs)}
    records = list(transfers(jobs, root))
    volumes = edge_volumes(records)
    graph = TopologicalSorter()
    for jid in jobs:
        graph.add(jid)
    for a, b in volumes:
        graph.add(b, a)
    order = list(graph.static_order())
    positive = _positive_times(jobs)
    other = None
    donors = {}
    tasks, changes = {}, []
    for jid, job in jobs.items():
        kind = job.attrib["name"]
        value = float(job.attrib["runtime"])
        if value <= 0:
            pool = positive[kind]
            method = "job_type"
            # The only approved cross-size fallback is for the large Epigenomics DAG.
            if not pool and path.stem == "Epigenomics_997":
                if other is None:
                    other = defaultdict(list)
                    for source in sorted(path.parent.glob("Epigenomics_*.xml")):
                        if source == path:
                            continue
                        blob = source.read_bytes()
                        donors[source.name] = hashlib.sha256(blob).hexdigest()
                        for k, values in _positive_times(read_jobs(ET.fromstring(blob))).items():
                            other[k].extend(values)
                pool = other[kind]
                method = "other_sizes"
            if not pool:
                raise ValueError(f"No positive runtime for {kind} in {path.name}")
            replacement = median(pool)
            changes.append(dict(target=jid, kind=kind, method=method, unit="s",
                                original=value, replacement=replacement))
            value = replacement
        tasks[ids[jid]] = dict(runtime=value, cpu=1.0, mem=1.0)

    files, preds, parents = {}, defaultdict(list), set()
    for a, b, kind, pairs in records:
        v = volumes[a, b]
        size = v.parent_bytes if size_source == "parent" else v.child_bytes
        files[ids[a], ids[b]] = size / 1e6
        preds[b].append(a)
        parents.add(a)
        if v.source.endswith("_median"):
            changes.append(dict(target=f"{a}->{b}", kind="->".join(kind), method=v.source,
                                unit="bytes", original=sum(p[1 if size_source == "parent" else 2]
                                                           for p in pairs), replacement=size))
    finish = {}
    for jid in order:
        finish[jid] = tasks[ids[jid]]["runtime"] + max((finish[i] for i in preds[jid]), default=0.)
    counts = Counter(v.source for v in volumes.values())
    meta = dict(data_source="pegasus_dax", file=path.name, sha256=hashlib.sha256(data).hexdigest(),
                size_source=size_source, tasks=len(tasks), edges=len(files),
                entries=sum(not preds[j] for j in jobs), exits=len(jobs) - len(parents),
                critical_path_s=max(finish.values()), acyclic=True, control_edges=counts["control"],
                runtime_imputed=sum(c["unit"] == "s" for c in changes),
                edges_imputed=counts["type_median"] + counts["dag_median"],
                imputed=bool(changes), changes=changes, donor_sha256=donors)
    return dict(name=name, jobs=tasks, edges=sorted(files), files=files), meta


def parse(path, *, size_source="parent"):
    return parse_with_metadata(path, size_source=size_source)[0]
