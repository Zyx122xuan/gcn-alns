"""Build complete experiment instances and (de)serialize them as JSON.

Combines a workflow source (synthetic or parsed Pegasus) with a resource
snapshot (synthetic or parsed Alibaba trace), applies layering + links, fills
structural task attributes, and assigns SLA parameters.

CLI::

    python -m gcnalns.data.instance_builder --out data/instances --n 20
"""
from __future__ import annotations

import argparse
import itertools
from copy import deepcopy
from pathlib import Path

from ..config import Config, load_config
from ..core.dag import compute_structural
from ..core.model import Continuum, Instance, Node, Task, Workflow
from ..utils.io import load_json, save_json
from . import synthetic
from .capacity import resolve_utilization, separate_utilization
from .layering import build_nodes
from .links import build_continuum, get_factory
from .sla import generate_sla


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def build_workflow(raw: dict, cfg: Config) -> Workflow:
    """Convert a raw workflow dict (jobs/edges/files) into a Workflow.

    w_i = runtime_i * f_std  (Spec sec.2).
    """
    f_std = float(cfg["f_std"])
    tasks: dict[int, Task] = {}
    for jid, job in raw["jobs"].items():
        tid = int(jid)
        tasks[tid] = Task(tid=tid, workload=float(job["runtime"]) * f_std,
                          resource=float(job.get("cpu", 1.0)),
                          mem=float(job.get("mem", 1.0)))
    edges = [(int(i), int(j)) for (i, j) in raw["edges"]]
    data = {(int(i), int(j)): float(v) for (i, j), v in raw["files"].items()}
    return Workflow(name=raw["name"], tasks=tasks, edges=edges, data=data)


def _prepare_f4(inst: Instance, cfg: Config, factory) -> Instance:
    from .f4_inputs import apply_f4_inputs
    from .sla import apply_f4_sla

    apply_f4_inputs(inst, cfg)
    compute_structural(inst.workflow, inst.continuum, cfg, factory)
    apply_f4_sla(inst, cfg)
    return inst


def build_instance(raw_workflow: dict, machines: list[dict], cfg: Config,
                   iid: str, scenario: str = "medium",
                   meta: dict | None = None, *, node_options: dict | None = None,
                   deadline: float | None = None, recovery_window: float | None = None) -> Instance:
    f4 = cfg.get("recovery.model") == "f4"
    if not f4 and meta is not None and "f4" in meta:
        raise ValueError("F4 snapshots require an explicit F4 configuration")
    if f4 and cfg.get("sla.mode") == "explicit":
        if deadline is None or recovery_window is None:
            raise ValueError("F4 explicit mode requires both deadline and recovery_window")
    elif deadline is not None or recovery_window is not None:
        raise ValueError("Explicit limits require F4 explicit mode")
    wf = build_workflow(raw_workflow, cfg)
    if f4 and node_options is None:
        node_options = {"capacity_mode": "synthetic", "fd_source": "hash"}
    nodes = build_nodes(machines, cfg, **(node_options or {}))
    if f4 and cfg.get("f4.inputs.price_mode") == "provided":
        for k, node in nodes.items():
            node.cost_coef = machines[k].get("cost_coef", node.cost_coef)
    materialize = len(nodes) <= 60
    continuum, factory = build_continuum(nodes, cfg, materialize=materialize)
    inst = Instance(iid=iid, workflow=wf, continuum=continuum,
                    deadline=0.0 if deadline is None else deadline,
                    recovery_window=0.0 if recovery_window is None else recovery_window,
                    meta=meta or {})
    if f4:
        inst.meta = dict(deepcopy(inst.meta), sla_scenario=scenario, workflow_type=wf.name)
        return _prepare_f4(inst, cfg, factory)
    compute_structural(wf, continuum, cfg, factory)
    t_ref, deadline, rwin = generate_sla(inst, cfg, scenario)
    inst.deadline = deadline
    inst.recovery_window = rwin
    inst.meta.update({"t_ref": t_ref, "sla_scenario": scenario,
                      "workflow_type": wf.name})
    return inst


# ---------------------------------------------------------------------------
# Serialization (Spec sec.20)
# ---------------------------------------------------------------------------
def instance_to_dict(inst: Instance, materialize_links: bool = False,
                     cfg: Config | None = None) -> dict:
    wf = inst.workflow
    d = {
        "iid": inst.iid,
        "workflow_name": wf.name,
        "tasks": {str(t): {"workload": tk.workload, "resource": tk.resource, "mem": tk.mem}
                  for t, tk in wf.tasks.items()},
        "edges": [[i, j] for (i, j) in wf.edges],
        "data": {f"{i},{j}": v for (i, j), v in wf.data.items()},
        "nodes": {str(k): {
            "compute": n.compute, "cpu_cap": n.cpu_cap, "mem_cap": n.mem_cap,
            "load": n.load, "load_var": n.load_var, "failure_rate": n.failure_rate,
            "cost_coef": n.cost_coef, "layer": n.layer, "fault_domain": n.fault_domain,
            **({"queue_wait": n.queue_wait} if n.queue_wait else {}),
            **({"cpu_util": n.cpu_util, "mem_util": n.mem_util} if n.cpu_util is not None else {}),
        } for k, n in inst.continuum.nodes.items()},
        "deadline": inst.deadline,
        "recovery_window": inst.recovery_window,
        "meta": inst.meta,
    }
    if materialize_links and cfg is not None:
        factory = get_factory(inst, cfg)
        links = {}
        ids = list(inst.continuum.nodes.keys())
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                link = factory.get(ids[a], ids[b])
                if link:
                    links[f"{ids[a]},{ids[b]}"] = {
                        "bandwidth": link.bandwidth, "latency": link.latency,
                        "failure_rate": link.failure_rate}
        d["links"] = links
    return d


def instance_from_dict(d: dict, cfg: Config | None = None) -> Instance:
    f4 = cfg is not None and cfg.get("recovery.model") == "f4"
    if not f4 and "f4" in d.get("meta", {}):
        raise ValueError("F4 snapshots require an explicit F4 configuration")
    tasks = {int(t): Task(tid=int(t), workload=v["workload"],
                          resource=v.get("resource", 1.0), mem=v.get("mem", 1.0))
             for t, v in d["tasks"].items()}
    edges = [(int(i), int(j)) for i, j in d["edges"]]
    data = {}
    for key, v in d["data"].items():
        i, j = key.split(",")
        data[(int(i), int(j))] = float(v)
    wf = Workflow(name=d["workflow_name"], tasks=tasks, edges=edges, data=data)
    nodes = {}
    utilization = resolve_utilization(d, cfg)
    for k, n in d["nodes"].items():
        cpu_util, mem_util = utilization[k] if utilization else (None, None)
        nodes[int(k)] = Node(
            nid=int(k), compute=n["compute"], cpu_cap=n["cpu_cap"], mem_cap=n["mem_cap"],
            load=n["load"], load_var=n["load_var"], failure_rate=n["failure_rate"],
            cost_coef=n["cost_coef"], layer=n["layer"], fault_domain=n["fault_domain"],
            queue_wait=n.get("queue_wait", 0.0), cpu_util=cpu_util, mem_util=mem_util)
    continuum = Continuum(nodes=nodes, links={})
    inst = Instance(
        iid=d["iid"], workflow=wf, continuum=continuum,
        deadline=d["deadline"], recovery_window=d["recovery_window"], meta=d.get("meta", {}),
    )
    if f4:
        inst.meta = deepcopy(inst.meta)
        return _prepare_f4(inst, cfg, get_factory(inst, cfg))
    return inst


def load_instance(path: str | Path, cfg: Config | None = None) -> Instance:
    cfg = cfg or load_config()
    inst = instance_from_dict(load_json(path), cfg)
    if cfg.get("recovery.model") == "f4":
        return inst
    factory = get_factory(inst, cfg)
    compute_structural(inst.workflow, inst.continuum, cfg, factory)
    return inst


# ---------------------------------------------------------------------------
# CLI: generate a batch of synthetic instances
# ---------------------------------------------------------------------------
def generate_instances(cfg: Config, out: str | Path, *, scale: str = "small",
                       n: int = 20, load: str = "medium", seed: int | None = None,
                       scenarios: list[str] | None = None, iid_prefix: str = "",
                       overwrite: bool = True, wf_source="synthetic", dax_dir=None,
                       res_source="synthetic", alibaba_cache=None, fd_source=None,
                       sampling=None, cluster_cap=None, capacity_mode=None) -> list[Path]:
    """Generate a batch; protocol preparation uses a separate seed/ID namespace."""
    if wf_source != "synthetic" or res_source != "synthetic":
        from .real_inputs import generate_batch
        if cfg.get("recovery.model") == "f4" and wf_source == "dax":
            # The workflow parser and F4 file accounting must read the same XML.
            cfg = deepcopy(cfg)
            dax_dir = dax_dir or cfg.get("f4.inputs.dax_dir")
            cfg["f4"]["inputs"]["dax_dir"] = dax_dir
        return generate_batch(cfg, Path(out), scale, n, load, seed, scenarios, iid_prefix, overwrite,
                              wf_source, dax_dir, res_source, alibaba_cache, fd_source, sampling,
                              cluster_cap, capacity_mode)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base_seed = seed if seed is not None else cfg.get("seeds.global", 2026)
    n_tasks = cfg["scales"]["workflow_tasks"][scale]
    n_nodes = cfg["scales"]["resource_nodes"][scale]
    load_level = cfg["scales"]["load_levels"][load]
    wf_types = cfg["workflow_types"]
    # The development profile inherits a real-trace speed mapping requiring
    # calibrated layer references. Fully synthetic machines have no such inputs.
    options = None
    if separate_utilization(cfg):
        options = dict(capacity_mode=capacity_mode or "synthetic", fd_source=fd_source or "hash")
    scenarios = list(scenarios) if scenarios else ["tight", "medium", "loose"]
    unknown = [s for s in scenarios if s not in cfg["sla"]["scenarios"]]
    if unknown:
        raise ValueError(f"unknown SLA scenarios: {unknown}")
    paths = []
    per_combo = max(1, n // (len(wf_types) * len(scenarios)) or 1)
    for wf_type, scenario in itertools.product(wf_types, scenarios):
        for rep in range(per_combo):
            instance_seed = base_seed + len(paths)
            raw_wf = synthetic.generate_raw_workflow(wf_type, n_tasks, instance_seed)
            machines = synthetic.generate_raw_machines(n_nodes, load_level,
                                                        instance_seed + 10_000)
            iid = f"{wf_type}_{scale}_{load}_{scenario}_r{rep}"
            if iid_prefix:
                iid = f"{iid_prefix}_{iid}"
            path = out / f"{iid}.json"
            if path.exists() and not overwrite:
                raise ValueError(f"Refusing to overwrite frozen instance: {path}")
            inst = build_instance(raw_wf, machines, cfg, iid, scenario,
                                  meta={"scale": scale, "load": load,
                                        "seed": instance_seed}, node_options=options)
            save_json(instance_to_dict(inst, materialize_links=(n_nodes <= 60), cfg=cfg),
                      path)
            paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experiment instances")
    parser.add_argument("--out", default="data/instances")
    parser.add_argument("--n", type=int, default=20, help="instances per combo cap")
    parser.add_argument("--config", default=None)
    parser.add_argument("--scale", default="small", choices=["small", "medium", "large"])
    parser.add_argument("--load", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--wf-source",choices=["synthetic","dax","wfcommons"],default="synthetic")
    parser.add_argument("--dax-dir",type=Path)
    parser.add_argument("--res-source",choices=["synthetic","alibaba"],default="synthetic")
    parser.add_argument("--alibaba-cache",type=Path)
    parser.add_argument("--fd-source",choices=["hash","trace1","trace2"])
    parser.add_argument("--sampling",choices=["cluster","random"])
    parser.add_argument("--cluster-cap",type=int)
    parser.add_argument("--capacity-mode",choices=["hybrid","absolute"])
    parser.add_argument("--scenarios", nargs="+", default=None,
                        help="SLA scenarios to build; default: tight medium loose "
                             "(extra tiers like tight2/tight3 must be requested "
                             "explicitly and go into a dedicated instance set)")
    args = parser.parse_args()

    real = args.wf_source != "synthetic" or args.res_source != "synthetic"
    cfg = load_config(args.config or ("results/real_v1/p5/real_config.yaml" if real else None))
    if real and args.out == "data/instances":
        args.out = "data/real/generated"
    paths = generate_instances(cfg, args.out, scale=args.scale, n=args.n,
                               load=args.load, seed=args.seed, scenarios=args.scenarios,
                               wf_source=args.wf_source, dax_dir=args.dax_dir,
                               res_source=args.res_source, alibaba_cache=args.alibaba_cache,
                               fd_source=args.fd_source, sampling=args.sampling, cluster_cap=args.cluster_cap,
                               capacity_mode=args.capacity_mode, overwrite=not real)
    print(f"generated {len(paths)} instances into {args.out}")


if __name__ == "__main__":
    main()
