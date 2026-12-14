"""DAX dependency and transfer parsing shared by the two size conventions."""
from collections import defaultdict
from dataclasses import dataclass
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
