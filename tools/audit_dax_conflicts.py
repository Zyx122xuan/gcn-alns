"""Compare DAX file-size conventions without publishing any experiment inputs."""
import csv
import hashlib
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from gcnalns.data.dax_parser import edge_volumes, read_jobs, transfers


def compare(edges):
    """Use identical observed edges, estimate missing bytes separately for each side."""
    edges = list(edges)
    volumes = edge_volumes(edges)
    totals = Counter()
    for v in volumes.values():
        totals[v.source] += 1
        totals["estimated_parent"] += v.parent_bytes
        totals["estimated_child"] += v.child_bytes
        if v.source == "observed":
            totals["observed_parent"] += v.parent_bytes
            totals["observed_child"] += v.child_bytes
    conflicts = []
    for a, b, _, pairs in edges:
        if volumes[a, b].source != "observed":
            continue
        for name, o, i in pairs:
            if o != i:
                if not o:
                    raise ValueError("Undefined child/parent ratio")
                conflicts.append((a, b, name, o, i, i / o))
    return totals, conflicts


def summarize(label, rows):
    sums = Counter()
    ratios = []
    for totals, conflicts in rows:
        sums.update(totals)
        ratios.extend(c[-1] for c in conflicts)
    result = dict(workflow=label, conflicts=len(ratios),
                  within_10pct=sum(0.9 <= r <= 1.1 for r in ratios))
    for q in (50, 90, 99, 100):
        result[f"ratio_p{q}"] = np.percentile(ratios, q) if ratios else None
    for scope in ("observed", "estimated"):
        child, parent = (sums[f"{scope}_{side}"] for side in ("child", "parent"))
        result[f"{scope}_child_MB"] = child / 1e6
        result[f"{scope}_parent_MB"] = parent / 1e6
        result[f"{scope}_change_pct"] = 100 * (parent - child) / child if child else None
    result.update(type_median=sums["type_median"], dag_median=sums["dag_median"],
                  control_edges=sums["control"], observed_edges=sums["observed"])
    return result


def audit(raw, out):
    groups = defaultdict(list)
    controls = []
    with (out / "dax_preflight.csv").open(encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    for entry in manifest:
        path = raw / entry["file"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Source changed: {path}")
        root = ET.fromstring(data)
        jobs = read_jobs(root)
        edges = list(transfers(jobs, root))
        row = compare(edges)
        if len(edges) != int(entry["edges"]) or row[0]["control"] != int(entry["no_shared_file_edges"]):
            raise ValueError(f"Dependency counts changed: {path}")
        for a, b, kind, pairs in edges:
            if not pairs:
                outputs = jobs[a].findall(".//{*}uses[@link='output']")
                inputs = jobs[b].findall(".//{*}uses[@link='input']")
                controls.append((path.name, a, b, *kind, len(outputs), len(inputs), 0))
        if len(row[1]) != int(entry["size_conflicts"]):
            raise ValueError(f"Conflict count changed: {path}")
        family = path.stem.split("_")[0]
        family = {"Inspiral": "LIGO", "Sipht": "SIPHT"}.get(family, family)
        for key in (path.name, family, "ALL"):
            groups[key].append(row)
    table = [summarize(k, groups[k]) for k in sorted(groups, key=lambda k: (k.endswith(".xml"), k))]
    with (out / "dax_control_edges.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "parent", "child", "parent_type", "child_type",
                         "parent_outputs", "child_inputs", "transfer_bytes"])
        writer.writerows(controls)
    with (out / "dax_conflicts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with (out / "dax_conflict_pairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "parent", "child", "filename", "parent_bytes",
                         "child_bytes", "child_over_parent"])
        for entry in manifest:
            name = entry["file"]
            writer.writerows((name, *pair) for pair in groups[name][0][1])


if __name__ == "__main__":
    audit(Path("data/raw/pegasus_dax"), Path("results/real_v1"))
