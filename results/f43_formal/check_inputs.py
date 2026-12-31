"""Check serialized volumes directly against WfFormat. No model or scheduler imports."""
from collections import Counter
from hashlib import sha256
import csv
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def checked_json(path, digest):
    data = path.read_bytes()
    assert sha256(data).hexdigest() == digest, path
    return json.loads(data)


def expected(graph, formal):
    doc = checked_json(ROOT / "data/wfinstances" / graph["file"], graph["sha256"])["workflow"]
    spec = doc["specification"]
    times = {t["id"]: t["runtimeInSeconds"] for t in doc["execution"]["tasks"]}
    jobs = spec["tasks"]
    ids = {j["id"]: i for i, j in enumerate(jobs)}
    assert len(jobs) == len(ids) == graph["n"] and ids.keys() == times.keys()
    zeros = {k for k, t in times.items() if t == 0}
    if formal:
        assert 20 <= len(jobs) <= 250 and median(times.values()) >= 1
        assert len(zeros) <= .05 * len(jobs) and 2 * max(times.values()) <= sum(times.values())
        assert len(zeros) == (5 if graph["family"] == "nf-core mag" else 0)
    sizes = {f["id"]: f["sizeInBytes"] for f in spec["files"]}
    writes = {j["id"]: set(j.get("outputFiles") or []) for j in jobs}
    produced = set().union(*writes.values())
    volumes, external, output = {}, {}, {}
    seen = Counter(graphs=1, tasks=len(jobs), zero_runtimes=len(zeros))
    for i, j in enumerate(jobs):
        parents = set(j.get("parents") or [])
        files = j.get("inputFiles") or []
        inside = [a for a in files if a in produced]
        seen["repeat_internal_refs"] += len(inside) - len(set(inside))
        assert set(inside) <= set().union(*(writes[k] for k in parents | {j["id"]}))
        for parent in parents:
            shared = {a for a in inside if a in writes[parent]}
            volumes[f"{ids[parent]},{i}"] = sum(sizes[a] for a in shared) / 1e6
            seen["control_edges"] += int(not shared)
        read = [sizes[a] for a in files if a not in produced and sizes[a] > 0]
        request = dict(mb=sum(read) / 1e6, layer="cloud")
        if len(read) >= 2:
            request["files_bytes"] = read
        seen["external_tasks"] += int(bool(read))
        seen["multifile_tasks"] += int(len(read) > 1)
        external[str(i)] = [request] if read else []
        output[str(i)] = sum(sizes[a] for a in writes[j["id"]]) / 1e6
    assert len(volumes) == graph["edges"]
    return (volumes, output, external, zeros), seen


def audit(folder, formal):
    lock = json.loads((folder / "lock.json").read_bytes())
    table = folder / "input_table.csv"
    if formal:
        assert lock["input_table_sha256"] == sha256(table.read_bytes()).hexdigest()
        assert lock["graphs"] == checked_json(HERE / "graphs.json", lock["graph_list_sha256"])
        assert lock["prereg_sha256"] == sha256((HERE / "PREREG_ZH.md").read_bytes()).hexdigest()
    with table.open(encoding="utf8", newline="") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == len(lock["cases"]) == (198 if formal else 15)
    reference, total = {}, Counter()
    for graph in lock["graphs"]:
        reference[graph["path"]], seen = expected(graph, formal)
        total.update(seen)
    coverage = Counter()
    for row, entry in zip(lock["cases"], records):
        assert all(str(row[k]) == v for k, v in entry.items())
        coverage[row["graph"]] += 1
        volumes, output, external, zeros = reference[row["graph"]]
        case = checked_json(ROOT / row["path"], row["sha"])
        meta = case["meta"]
        assert case["iid"] == row["iid"] and meta["graph"] == row["graph"]
        assert case["data"] == volumes
        assert {f"{a},{b}" for a, b in case["edges"]} == volumes.keys()
        assert {e["target"] for e in meta["changes"] if e["replacement"] > 0} == zeros
        assert meta["f4"]["provenance"]["files"] == "provided"
        assert meta["f4"]["external"] == external and meta["f4"]["output_mb"] == output
    assert coverage == {g: (9 if formal else 3) for g in reference}
    print(f"{folder.name}: {len(records)} snapshots, counts over distinct graphs {dict(total)}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    audit(HERE / "dry", False)
    audit(HERE, True)
