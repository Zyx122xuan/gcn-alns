"""Compare DAX file-size conventions without publishing any experiment inputs."""
import csv
import hashlib
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np


def read_jobs(root):
    jobs = {j.attrib["id"]: j for j in root.findall("{*}job")}
    if len(jobs) != len(root.findall("{*}job")):
        raise ValueError("Duplicate job ID")
    return jobs


def transfers(jobs, root):
    files = defaultdict(dict)
    for jid, job in jobs.items():
        for use in job.findall("{*}uses"):
            group = files[jid, use.attrib["link"]]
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


def compare(edges):
    """Use identical observed edges, estimate missing bytes separately for each side."""
    observed = defaultdict(list)
    missing = Counter()
    conflicts = []
    for a, b, kind, pairs in edges:
        if not pairs or any(min(o, i) < 0 for _, o, i in pairs):
            missing[kind] += 1
            continue
        for name, o, i in pairs:
            if o != i:
                if not o:
                    raise ValueError("Undefined child/parent ratio")
                conflicts.append((a, b, name, o, i, i / o))
        observed[kind].append((sum(o for _, o, _ in pairs), sum(i for _, _, i in pairs)))
    all_edges = [e for group in observed.values() for e in group]
    if not all_edges:
        raise ValueError("No observed edges. Fixed fallback needs explicit configuration.")
    totals = Counter()
    for k, n in missing.items():
        totals["type_median" if k in observed else "dag_median"] += n
    for index, side in enumerate(("parent", "child")):
        known = sum(e[index] for e in all_edges)
        fill = sum(n * median(e[index] for e in observed.get(k, all_edges))
                   for k, n in missing.items())
        totals[f"observed_{side}"] = known
        totals[f"estimated_{side}"] = known + fill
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
    result.update(type_median=sums["type_median"], dag_median=sums["dag_median"])
    return result


def audit(raw, out):
    groups = defaultdict(list)
    with (out / "dax_preflight.csv").open(encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    for entry in manifest:
        path = raw / entry["file"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Source changed: {path}")
        root = ET.fromstring(data)
        row = compare(transfers(read_jobs(root), root))
        if len(row[1]) != int(entry["size_conflicts"]):
            raise ValueError(f"Conflict count changed: {path}")
        family = path.stem.split("_")[0]
        family = {"Inspiral": "LIGO", "Sipht": "SIPHT"}.get(family, family)
        for key in (path.name, family, "ALL"):
            groups[key].append(row)
    table = [summarize(k, groups[k]) for k in sorted(groups, key=lambda k: (k.endswith(".xml"), k))]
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
