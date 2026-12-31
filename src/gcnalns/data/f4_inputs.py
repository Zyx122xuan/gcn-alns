"""Derive F4 inputs once, then keep them in the instance for replay.

Capacity comes from the existing separate-utilization loader. Prices, working
sets and external data locations below are scenario parameters, not trace
measurements. File volumes in a Pegasus DAX have a separate, checked source.
"""
from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from ..config import Config, F4_HOST_REVISIONS, REPO_ROOT, external_retry
from ..core.model import Instance
from ..utils.io import load_json
from ..utils.provenance import content_hash
from .capacity import DEV_INPUTS
from .dax_parser import read_jobs, transfers

LAYERS = ("cloud", "edge", "device")
DAX_DIR = REPO_ROOT / "data/raw/pegasus_dax"


def input_defaults() -> dict:
    """Illustrative development scenarios. None are calibrated on solver results."""
    return dict(
        price_mode="speed", price_reference=0.35, price_exponent=1.2,
        layer_multiplier=dict.fromkeys(LAYERS, 1.0),
        demand_mode="unit_proxy", cpu_range=[1., 4.], mem_range=[0.5, 6.],
        reference_runtime_s=10., reference_mb=100., resident_share=0.05,
        dax_dir=str(DAX_DIR), dax_layer="cloud",
        entry_layer="edge", entry_mb=1., result_mb=1.,
    )


def _number(value, field, *, positive=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ValueError(f"Invalid F4 {field}: {value}")
    return value


def dax_graph_hash(wf):
    """Bind derived file volumes to the same task IDs, edges and producer volumes."""
    return content_hash([sorted(wf.tasks), sorted(wf.edges), sorted(wf.data.items())])


def _dax_sources(layer, sizes, *, include_files):
    """One request per task and layer, serial files in DAX declaration order."""
    if not isinstance(sizes, list) or any(type(b) is not int or b <= 0 for b in sizes):
        raise ValueError("Invalid DAX external file sizes")
    if not sizes:
        return []
    source = {"layer": layer, "mb": sum(sizes) / 1e6}
    if include_files and len(sizes) > 1:
        source["files_bytes"] = sizes
    return [source]


def _from_dax(inst, opts, *, include_files):
    """Match a DAX by content, job order and dependencies, including control edges."""
    wf, meta = inst.workflow, inst.meta
    name = meta.get("file")
    if not name or Path(name).name != name or not name.endswith(".xml"):
        raise ValueError("F4 requires a DAX filename in meta.file")
    path = Path(opts["dax_dir"]) / name
    if path.parent == DAX_DIR and not path.exists():
        # The five development workflows were extracted with the XML checks below.
        entry = load_json(DEV_INPUTS)["dax"].get(name)
        if entry is None:
            raise FileNotFoundError(f"Missing original DAX outside development panel: {path}")
        if entry["sha256"] != meta.get("sha256"):
            raise ValueError(f"DAX SHA-256 mismatch for {name}")
        if entry["graph_sha256"] != dax_graph_hash(wf):
            raise ValueError("DAX task IDs, edges or producer volumes do not match the snapshot")
        external = {k: _dax_sources(opts["dax_layer"], sizes, include_files=include_files)
                    for k, sizes in entry["external_files_bytes"].items()}
        if {k: src[0]["mb"] if src else 0 for k, src in external.items()} != entry["external_mb"]:
            raise ValueError("DAX external file sizes do not match the aggregate MB")
        return entry["output_mb"], external
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != meta.get("sha256"):
        raise ValueError(f"DAX SHA-256 mismatch for {name}")
    root = ET.fromstring(blob)
    jobs = read_jobs(root)
    ids = {jid: i for i, jid in enumerate(jobs)}
    supplied = defaultdict(set)
    edges = {}
    for a, b, _, pairs in transfers(jobs, root):
        supplied[b].update(file for file, _, _ in pairs)
        # Match the bytes written by the producer even if the consumer's
        # reported size differs. F4 requires parent-side dependency volumes.
        edges[ids[a], ids[b]] = sum(size for _, size, _ in pairs) / 1e6
    if (set(wf.tasks) != set(ids.values()) or set(wf.edges) != set(edges)
            or len(edges) != len(wf.edges)
            or any(not math.isclose(wf.data.get(e, 0.), size, abs_tol=1e-9)
                   for e, size in edges.items())):
        raise ValueError("DAX task IDs, edges or producer volumes do not match the snapshot")
    output, external = {}, {}
    for jid, job in jobs.items():
        produced, sizes = 0, []
        # transfers() rejects duplicate filenames within a job and direction.
        # A shared output is written once regardless of the number of consumers.
        for use in job.findall("{*}uses"):
            attr = use.attrib
            if attr["link"] == "output":
                produced += _number(int(attr["size"]), "DAX output size")
            elif attr["file"] not in supplied[jid]:
                size = _number(int(attr["size"]), "DAX external size")
                if size:
                    sizes.append(size)
        key = str(ids[jid])
        output[key] = produced / 1e6
        external[key] = _dax_sources(opts["dax_layer"], sizes, include_files=include_files)
    return output, external


def _from_graph(wf, opts):
    """Without file IDs, assume one blob per task, each child reading a prefix."""
    output, external = {}, {}
    for i in wf.tasks:
        output[str(i)] = max((wf.data.get((i, j), 0.) for j in wf.successors(i)),
                             default=opts["result_mb"])
        external[str(i)] = ([] if wf.predecessors(i) or opts["entry_mb"] == 0 else
                            [{"layer": opts["entry_layer"], "mb": opts["entry_mb"]}])
    return output, external


def _validate(wf, fields, *, complete):
    keys = {str(i) for i in wf.tasks}
    for name in ("output_mb", "external", "resident_mem"):
        if name == "resident_mem" and not complete and name not in fields:
            continue
        if not isinstance(fields.get(name), dict) or set(fields[name]) != keys:
            raise ValueError(f"F4 {name} requires one entry per task, keyed by string ID")
    for k in keys:
        _number(fields["output_mb"][k], "output_mb")
        if "resident_mem" in fields:
            _number(fields["resident_mem"][k], "resident_mem")
        sources = fields["external"][k]
        if not isinstance(sources, list):
            raise ValueError("F4 external inputs must be a list per task")
        layers = set()
        for src in sources:
            if (not isinstance(src, dict) or src.get("layer") not in LAYERS
                    or src["layer"] in layers):
                raise ValueError("F4 external inputs must aggregate MB once per valid layer")
            layers.add(src["layer"])
            _number(src.get("mb"), "external MB", positive=True)
            if "files_bytes" in src:
                sizes = src["files_bytes"]
                if (not isinstance(sizes, list) or len(sizes) < 2
                        or any(type(b) is not int or b <= 0 for b in sizes)
                        or sum(sizes) / 1e6 != src["mb"]):
                    raise ValueError("F4 files_bytes must list multiple positive integer "
                                     "byte counts summing to the external MB")
    for i, j in wf.edges:
        mb = _number(wf.data.get((i, j), 0.), "dependency MB")
        if mb > fields["output_mb"][str(i)] + 1e-9:
            raise ValueError(f"F4 dependency {i}->{j} exceeds committed output")


def _proxy(amount, reference, bounds):
    """Saturating proxy, reaching the midpoint at the chosen reference."""
    lo, hi = bounds
    return lo + (hi - lo) * (amount / (amount + reference))


def _options(cfg):
    opts = {**input_defaults(), **cfg.get("f4.inputs", {})}
    if opts["price_mode"] not in ("speed", "provided"):
        raise ValueError("Unknown F4 price_mode")
    if opts["demand_mode"] not in ("unit_proxy", "provided"):
        raise ValueError("Unknown F4 demand_mode")
    if opts["entry_layer"] not in LAYERS or opts["dax_layer"] not in LAYERS:
        raise ValueError("Unrecognized F4 input layer")
    for key in ("price_reference", "price_exponent", "reference_runtime_s", "reference_mb"):
        _number(opts[key], key, positive=True)
    for key in ("resident_share", "entry_mb", "result_mb"):
        _number(opts[key], key)
    for key in ("cpu_range", "mem_range"):
        lo, hi = opts[key]
        _number(lo, key, positive=True)
        _number(hi, key, positive=True)
        if hi < lo:
            raise ValueError("F4 resource range must be nondecreasing")
    for layer in LAYERS:
        _number(opts["layer_multiplier"].get(layer), "layer_multiplier", positive=True)
    return opts


def apply_f4_inputs(inst: Instance, cfg: Config) -> None:
    """Prepare a newly built or legacy instance in place. Never reprice a snapshot."""
    if cfg.get("recovery.model") != "f4" or cfg.get("resources.utilization") != "separate":
        raise ValueError("F4 inputs require the F4 model with separate utilization")
    wf, nodes = inst.workflow, inst.continuum.nodes
    fields = inst.meta.get("f4", {})
    if not isinstance(fields, dict):
        raise ValueError("F4 metadata must be an object")
    revision = cfg.get("f4.revision")
    retry = external_retry(cfg)
    if revision not in (None, *F4_HOST_REVISIONS):
        raise ValueError(f"Unknown F4 configuration revision: {revision}")
    previous = fields.get("revision")
    upgrade = previous == "4.1" and revision == "4.2"
    if previous is not None and previous != revision and not upgrade:
        raise ValueError("F4 revision mismatch. Use the matching configuration for this snapshot")
    if (revision == "4.2" and cfg.get("sla.mode") == "explicit" and previous != revision
            and (upgrade or "schema" in fields or "sla" in fields
                 or any(k in inst.meta for k in ("t_ref", "alpha", "beta", "r_floor")))):
        raise ValueError("Cannot reuse a historical W as an explicit F4.2 task delay. "
                         "Load in reference mode or supply a fresh F4.2 input with D and W.")
    if revision in F4_HOST_REVISIONS:
        # A converted snapshot retains task sizes and machine prices. Its
        # deadline and W are reconstructed by apply_f4_sla after loading.
        fields = dict(fields, revision=revision)
    for n in nodes.values():
        if n.layer not in LAYERS or n.cpu_util is None or n.mem_util is None:
            raise ValueError("F4 requires a valid layer and both utilization measurements")
        _number(n.compute, "compute", positive=True)
    for task in wf.tasks.values():
        _number(task.workload, "workload")
        _number(task.resource, "CPU", positive=True)
        _number(task.mem, "memory")
    if "schema" in fields:
        if fields["schema"] != 1:
            raise ValueError("Unknown F4 input schema")
        _validate(wf, fields, complete=True)
        provenance = fields.get("provenance", {})
        if (retry == "file" and provenance.get("files") == "dax_parent"
                and not any("files_bytes" in src for sources in fields["external"].values()
                            for src in sources)):
            # An older aggregated DAX snapshot cannot distinguish one file from
            # many. Restore the split only from the matching XML or dev extract.
            opts = _options(cfg)
            opts["dax_layer"] = provenance["options"]["dax_layer"]
            output, external = _from_dax(inst, opts, include_files=True)
            aggregate = {k: [{"layer": src["layer"], "mb": src["mb"]} for src in sources]
                         for k, sources in external.items()}
            if output != fields["output_mb"] or aggregate != fields["external"]:
                raise ValueError("DAX aggregate volumes do not match the F4 snapshot")
            fields = dict(fields, external=external)
        for n in nodes.values():
            _number(n.cost_coef, "cost_coef", positive=True)
        inst.meta["f4"] = fields
        return

    opts = _options(cfg)
    if "output_mb" in fields or "external" in fields:
        source = "provided"
    else:
        if (str(inst.meta.get("data_source", "")).startswith("pegasus_dax")
                or str(inst.meta.get("file", "")).endswith(".xml")):
            source = "dax_parent"
            output, external = _from_dax(inst, opts, include_files=revision == "4.2")
        else:
            source = "graph_prefix_proxy"
            output, external = _from_graph(wf, opts)
        fields = dict(fields, output_mb=output, external=external)
    _validate(wf, fields, complete=False)

    std = _number(cfg["f_std"], "f_std", positive=True)
    for node in nodes.values():
        if opts["price_mode"] == "speed":
            node.cost_coef = (opts["price_reference"] * opts["layer_multiplier"][node.layer]
                              * (node.compute / std) ** opts["price_exponent"])
        _number(node.cost_coef, "cost_coef", positive=True)
    derived = []
    for i, task in wf.tasks.items():
        if opts["demand_mode"] == "unit_proxy" and task.resource == task.mem == 1:
            raw = sum(x["mb"] for x in fields["external"][str(i)])
            reads = sum(wf.data.get((j, i), 0.) for j in wf.predecessors(i))
            mb = reads + raw + fields["output_mb"][str(i)]
            task.resource = _proxy(task.workload / std, opts["reference_runtime_s"], opts["cpu_range"])
            task.mem = _proxy(mb, opts["reference_mb"], opts["mem_range"])
            derived.append(i)
    resident = fields.get("resident_mem")
    if resident is None:
        resident = {str(i): task.mem * opts["resident_share"] for i, task in wf.tasks.items()}
    provenance = dict(files=source, proxy_tasks=sorted(derived), f_std=std,
                      resident="provided" if "resident_mem" in fields else "working_set_share",
                      options={k: deepcopy(v) for k, v in opts.items() if k != "dax_dir"})
    inst.meta["f4"] = dict(fields, schema=1, resident_mem=resident, provenance=provenance)
