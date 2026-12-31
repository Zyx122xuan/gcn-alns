"""Task W stage 1. Build 'dry' or 'formal' F4.3 inputs; only HEFT computes T_ref."""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from gcnalns.algorithms.v32_profile import RecoveryProfile
from gcnalns.config import load_f43_config
from gcnalns.core.dag import topological_order
from gcnalns.core.f4_io import read_io
from gcnalns.data import formal_pools, real_inputs
from gcnalns.data.capacity import TRACE
from gcnalns.data.instance_builder import build_instance, instance_to_dict
from gcnalns.data.wfinstances import parse_with_metadata
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import config_hash, content_hash, file_hash
from results.f43_formal.fetch_graphs import COMMIT, PREREG, registered
from scripts.assemble_formal_panel import EXCLUDED

RAW = ROOT / "data/wfinstances"
P5 = ROOT / "results/real_v1/p5/frozen.json"
SLAS = ("tight", "medium", "loose")
WINDOWS = (("low", (2, 47, 121)), ("medium", (13, 76, 161)), ("high", (29, 99, 154)))
TRAIN = (("medium", (7, 33, 72)),)
USED = frozenset(EXCLUDED).union(*(hours for _, hours in formal_pools.REGISTERED))
DRY = (
    (0, 0, "RASflow", 51, 73, "RASflow-snakemake-n051.json",
     "3790f7ef300794edc5ddbec28b0380b5a7fcd20c6052caa4d31352314d357347"),
    (0, 1, "RASflow", 101, 148, "RASflow-snakemake-n101.json",
     "85966c10c035c326bfd0e466f5af4bf5f2b1ebe8943d35293e08204528308b52"),
    (1, 0, "1000Genome", 104, 152, "1000genome-chameleon-4ch-100k-001.json",
     "282728a466f3d91582a7923002d322b7b8a50555c698f6004ba75b2e9c494254"),
    (2, 0, "RNASeqStar", 83, 197, "rna-seq-star-deseq2_8sample_notrim_pca_1contrast_default.json",
     "3598414e21897eb3897f714a73434aeecfa60e39055e46792bff09f033c96902"),
    (3, 0, "PyPSA-Eur", 48, 118, "pypsa-eur-d07-h06-c015-n002.json",
     "1d44ba16ab2c835e0a75340c0aa25abd7ead65151a2ef29d670471f3147a2392"),
)


def require(ok, *context):
    if not ok:
        raise ValueError(*context)


def read_formal_pools(cfg, windows):
    """Validate the complete request before opening the read-only P3 source."""
    allowed = {(tier, hour) for tier, hours in WINDOWS for hour in hours}
    require(len(allowed) == 9 and all(abs(h - u) >= 2 for _, h in allowed for u in USED),
            "Hour spacing failed")
    return formal_pools._read(cfg, windows, "unused", allowed, TRACE)


def convert(path, name):
    """Use the existing parser for DAG, runtimes, edge volumes and replacements."""
    raw, meta = parse_with_metadata(path, name)
    require(not meta["unknown_sizes"] and not meta["stray_inputs"], "Incomplete graph", path)
    spec = load_json(path)["workflow"]["specification"]
    sizes = {f["id"]: f.get("sizeInBytes") for f in spec["files"]}
    require(all(type(b) is int and b >= 0 for b in sizes.values()), "Invalid byte counts", path)
    tasks = spec["tasks"]
    require(all(f in sizes for t in tasks for key in ("inputFiles", "outputFiles")
                for f in (t.get(key) or ())), "File missing from workflow table", path)
    written = {f for t in tasks for f in (t.get("outputFiles") or ())}
    output, external = {}, {}
    for i, t in enumerate(tasks):
        output[str(i)] = sum(sizes[f] for f in set(t.get("outputFiles") or ())) / 1e6
        files = [sizes[f] for f in (t.get("inputFiles") or ()) if f not in written and sizes[f]]
        record = dict(layer="cloud", mb=sum(files) / 1e6)
        if len(files) > 1:
            record["files_bytes"] = files
        external[str(i)] = [record] if files else []
    meta["f4"] = dict(output_mb=output, external=external)
    return raw, meta


def diagnostics(inst, cfg):
    """Queue-free path lower bound with external requests starting at time zero."""
    p = RecoveryProfile(inst, cfg)
    nodes = inst.continuum.nodes
    paths = {}
    for i in topological_order(inst.workflow):
        ext = inst.meta["f4"]["external"][str(i)]
        hosts = p.hosts[i]
        read = min(read_io(inst, s["layer"], k, s["mb"], cfg).seconds
                   for k in hosts for s in ext) if ext else 0.
        # A path starts at exactly one external read. Prefer the larger read on a tie.
        start, contribution = max([(read, read), *(paths[j] for j in inst.workflow.predecessors(i))])
        paths[i] = (start + min(p.duration[i, k] for k in hosts), contribution)
    critical, external = max(paths.values())
    witness = p.deadline_witness()
    blocked = [i for i in sorted(p.mandatory)
               if len({nodes[k].fault_domain for k in p.hosts[i]}) < 2]
    return dict(critical_path_s=critical, external_read_s=external, external_share=external/critical,
                mandatory=len(p.mandatory), mandatory_share=len(p.mandatory)/len(paths),
                infeasible_bound=bool(witness or blocked), deadline_witness=witness,
                missing_domains=blocked)


def write_once(path, data):
    if path.exists():
        require(path.read_bytes() == data, "Refusing to replace different contents", path)
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            stream.write(data)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            + "\n").encode("utf8")


def graphs(kind):
    if kind == "dry":
        return [dict(w=w, g=g, family=f, n=n, edges=e, file=file, path=file, sha256=sha)
                for w, g, f, n, e, file, sha in DRY]
    rows = load_json(HERE / "graphs.json")
    require(file_hash(HERE / "PREREG_ZH.md") == PREREG and rows == registered(),
            "Formal source list differs from preregistration")
    require(len({(r["n"], r["edges"]) for r in rows}) == 22, "Duplicate graph shape")
    return rows


def check_panel(kind, rows, sources):
    """Check serialized inputs without starting another scheduler."""
    dry = kind == "dry"
    out = HERE / "dry" if dry else HERE
    windows = TRAIN if dry else WINDOWS
    expected = 15 if dry else 198
    require(len(rows) == expected and sum(r["n"] for r in rows) == (1161 if dry else 25596),
            "Panel coverage")
    for field in ("iid", "path", "sha"):
        require(len({r[field] for r in rows}) == expected, "Repeated case", field)
    require({ROOT / r["path"] for r in rows} == set((out / "instances").glob("*.json")),
            "Extra or missing snapshot")
    identities, snapshots = set(), set()
    coefficients = {"tight": (1.75, .35), "medium": (2., .60), "loose": (3., 1.50)}
    for q in range(expected // 3):
        index, tier = divmod(q, len(windows))
        graph = sources[index]
        load, hours = windows[tier]
        hour = hours[(index if dry else graph["w"] + graph["g"]) % 3]
        seed = (120000000 if dry else 121000000) + q
        triplet = rows[q * 3:q * 3 + 3]
        require([r["sla"] for r in triplet] == list(SLAS), "SLA triplet", q)
        bases = set()
        for row in triplet:
            path = ROOT / row["path"]
            require(file_hash(path) == row["sha"], "Changed snapshot", path)
            doc = load_json(path)
            m = doc["meta"]
            sla, t = row["sla"], row["t_ref"]
            expected_nodes = 50 if graph["n"] < 75 else 150
            require((doc["iid"], m["role"], m["load"], m["window"], m["seed"], m["sla_scenario"],
                     m["sha256"], m["family"], m["graph"], len(doc["tasks"]), len(doc["edges"])) ==
                    (row["iid"], "f43" + kind, load, hour, seed, sla, graph["sha256"],
                     graph["family"], graph["path"], graph["n"], graph["edges"]), "Case", path)
            require(len(doc["nodes"]) == len(set(m["machine_ids"])) == expected_nodes
                    and (m["start_s"], m["end_s"]) == (3600 * hour, 3600 * (hour + 1)),
                    "Machine snapshot", path)
            alpha, beta = coefficients[sla]
            require(t == m["t_ref"] and row["D"] == doc["deadline"] == t * alpha
                    and row["W"] == doc["recovery_window"] == t * beta, "Service limits", path)
            require(0 <= row["external_share"] <= 1 and 0 <= row["mandatory_share"] <= 1,
                    "Input diagnostics", path)
            bases.add(content_hash([doc[k] for k in ("tasks", "edges", "data", "nodes")]
                                   + [m["f4"]["external"], m["f4"]["output_mb"], t]))
        require(len(bases) == 1, "SLA variants do not share inputs", q)
        identities.update(bases)
        snapshots.add((hour, tuple(sorted(m["machine_ids"]))))
    require(len(identities) == len(snapshots) == expected // 3, "Repeated base input")


def table(rows):
    fields = ("iid", "family", "graph", "n", "e", "size", "load", "window", "seed", "sla",
              "external_retry", "t_ref", "D", "W", "critical_path_s", "external_read_s",
              "external_share", "mandatory", "mandatory_share", "infeasible_bound", "sha")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf8")


def build(kind):
    require(kind in ("dry", "formal"), "Unknown panel", kind)
    cfg = load_f43_config()
    dry = kind == "dry"
    out = HERE / "dry" if dry else HERE
    windows = TRAIN if dry else WINDOWS
    sources = graphs(kind)
    require(cfg.get("f4.revision") == "4.2" and cfg.get("f4.external_retry") == "file"
            and cfg.get("sla.mode") == "reference", "F4.3 reference configuration")
    pools, manifest = (formal_pools._read(cfg, dict(TRAIN), "selected",
                                          {("medium", h) for h in TRAIN[0][1]}, TRACE)
                       if dry else read_formal_pools(cfg, dict(WINDOWS)))
    p5 = load_json(P5)
    require(p5["cache"] == manifest["cache_sha256"] and p5["bounds"] == [.5, 1.5]
            and cfg.get("real_v1.protocol.cluster_cap") == 5, "P5 mapping")
    require(all(len(pool) >= cfg.get("real_v1.trace.min_machines") for pool in pools.values()),
            "Too few eligible machines")
    options = dict(cap_ref=p5["references"], bounds=p5["bounds"],
                   fd_source="trace1", capacity_mode="hybrid")
    seed = 120000000 if dry else 121000000
    role = "f43" + kind
    rows = []
    for index, graph in enumerate(sources):
        w, g, family, n = (graph[k] for k in ("w", "g", "family", "n"))
        file = RAW / graph["file"]
        require(file.parent == RAW and file_hash(file) == graph["sha256"], "Graph digest", file)
        raw, details = convert(file, family)
        require((details["tasks"], details["edges"]) == (n, graph["edges"]), "Graph shape", file)
        require(details["runtime_imputed"] == (5 if not dry and w == 8 else 0),
                "Unexpected zero-runtime replacements", file, details["changes"])
        count = 50 if n < 75 else 150
        scale = "small" if n < 75 else "medium"
        for load, hours in windows:
            hour = hours[(index if dry else w + g) % 3]
            machines = real_inputs.draw(cfg, pools[hour], count, seed, "cluster")
            key = dict(role=role, scale=scale, load=load, window=hour, seed=seed, w=w, g=g,
                       family=family, graph=graph["path"])
            meta = {**details, **real_inputs.case_meta(key, machines, manifest, options, "cluster"),
                    "data_source": "wfinstances+alibaba_v2018", "cluster_cap": 5}
            for sla in SLAS:
                iid = f"{role}_w{w:02d}g{g}_n{n}_{load}_{sla}"
                inst = build_instance(raw, machines, cfg, iid, sla, meta, node_options=options)
                require(inst.meta["f4"]["provenance"]["files"] == "provided", "F4 input source")
                path = out / "instances" / (iid + ".json")
                write_once(path, encoded(instance_to_dict(inst)))
                rows.append(dict(**key, iid=iid, path=path.relative_to(ROOT).as_posix(),
                                 sha=file_hash(path), n=n, e=graph["edges"], size=scale, sla=sla,
                                 D=inst.deadline, W=inst.recovery_window, t_ref=inst.meta["t_ref"],
                                 external_retry="file", **diagnostics(inst, cfg)))
            seed += 1
            print(kind, len(rows), iid, flush=True)
    check_panel(kind, rows, sources)
    write_once(out / "input_table.csv", table(rows))
    lock = dict(kind=kind, config_hash=config_hash(cfg), cache_sha256=p5["cache"],
                source="wfcommons/WfInstances@" + ("d939d37" if dry else COMMIT),
                graphs=sources, cases_sha256=content_hash(rows), cases=rows)
    if not dry:
        lock.update(prereg_sha256=PREREG, graph_list_sha256=file_hash(HERE / "graphs.json"),
                    input_table_sha256=file_hash(out / "input_table.csv"), used_hours=sorted(USED),
                    nearest_used_hours={str(h): min(abs(h - u) for u in USED)
                                        for _, hours in WINDOWS for h in hours})
    write_once(out / "lock.json", encoded(lock))
    return lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("dry", "formal"))
    build(parser.parse_args().kind)
