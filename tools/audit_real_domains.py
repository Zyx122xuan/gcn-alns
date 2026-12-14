"""P4 resource-only audit. Run as python -m tools.audit_real_domains."""
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from gcnalns.algorithms.heft import HEFT
from gcnalns.algorithms.replicas import add_active_replicas
from gcnalns.config import load_real_config
from gcnalns.core.model import Continuum, Instance, Solution
from gcnalns.core.schedule_eval import check_fault_domain, check_resource_feasibility, compute_schedule
from gcnalns.data.alibaba_snapshot import read_events
from gcnalns.data.dax_parser import parse_with_metadata
from gcnalns.data.instance_builder import build_workflow
from gcnalns.data.layering import build_nodes
from gcnalns.data.links import build_continuum
from gcnalns.utils.provenance import code_version, content_hash, file_hash, write_manifest
from tools.preview_real_capacity import global_reference, preview_cases

OUT = Path("results/real_v1/p4")
LAYERS = ("cloud", "edge", "device")


def event_stats(events, trace):
    events = events[events.time_stamp.between(0, trace["duration_s"], inclusive="left")]
    usable = events.status.isin(trace["available_status"])
    loss = usable.groupby(events.machine_id).shift(fill_value=False) & ~usable
    return dict(events=len(events), machines=events.machine_id.nunique(),
                status=events.status.value_counts().to_dict(), losses=int(loss.sum()),
                affected=events.loc[loss, "machine_id"].nunique())


def task_slots(node):
    return math.floor(min(node.res_cpu, node.res_mem) + 1e-9)


def domain_stats(nodes):
    counts, capacity = Counter(), Counter()
    slots = []
    for node in nodes.values():
        counts[node.fault_domain] += 1
        units = task_slots(node)
        slots.append(units)
        capacity[node.fault_domain] += units
    total = sum(slots)
    n = len(nodes)
    # For two different domains per pair, both the total and the complement
    # of the largest domain bound the number of pairs. Greedy pairing attains it.
    pairs = min(total // 2, total - max(capacity.values()))
    return dict(domains=len(counts), nodes_per_domain=n/len(counts), largest=max(counts.values()),
                same_domain=sum(v*(v-1) for v in counts.values())/(n*(n-1)),
                **{layer: len({v.fault_domain for v in nodes.values() if v.layer == layer})
                   for layer in LAYERS},
                slots=total, min_slots=min(slots), max_slots=max(slots), zero_slots=slots.count(0),
                max_pairs=pairs)


def stress(nodes, wf, meta, key, cfg):
    # All demands are identical. Spread primaries cyclically, then call the
    # existing replica helper. No deadline, link or solver benchmarking here.
    iid = f"stress_{key['scale']}_{key['window']}_real"
    inst = Instance(iid, wf, Continuum(nodes, {}), 0, 0, {**meta, **key})
    sol = Solution(placement={t: [i % len(nodes)] for i, t in enumerate(wf.tasks)})
    add_active_replicas(inst, sol, set(wf.tasks), cfg.get("alns.m_max"), cfg)
    return dict(tasks=len(wf.tasks), active=sum(sol.is_active(t) for t in wf.tasks),
                resource_ok=check_resource_feasibility(inst, sol), domain_ok=check_fault_domain(inst, sol))


def preview_capacity(cfg):
    """Measure capacity use on the original isolated preview windows only."""
    previous = pd.read_csv(OUT.parent / "order_fix/heft.csv").set_index("iid")
    for _, key, sample, _, workflows, manifest, ref, _ in preview_cases():
        if key["method"] != cfg.get("layering.capacity_mode"):
            continue
        nodes = build_nodes(sample.to_dict("records"), cfg, cap_ref=ref)
        continuum, factory = build_continuum(nodes, cfg, materialize=True)
        for raw, meta in workflows:
            iid = f"preview_{raw['name']}_{key['tier']}_{key['method']}_real"
            inst = Instance(iid, build_workflow(raw, cfg), continuum, 0, 0,
                            {**meta, **key, "data_source": "pegasus_dax+alibaba_v2018",
                             "raw": manifest["raw"], "start_s": int(sample.start_s.iloc[0]),
                             "end_s": int(sample.end_s.iloc[0])})
            sol = HEFT(cfg).schedule(inst)
            cmax = compute_schedule(inst, sol, factory, cfg).cmax
            if abs(cmax - previous.at[iid, "makespan_s"]) >= 1e-9 or not check_resource_feasibility(inst, sol):
                raise ValueError(f"Preview changed: {iid}")
            used = Counter(k for placement in sol.placement.values() for k in placement)
            slots = {k: task_slots(n) for k, n in nodes.items()}
            yield dict(**key, iid=iid, makespan_s=cmax, saturated=sum(used[k] == slots[k] for k in nodes),
                       peak_fraction=max(used[k]/slots[k] for k in used))


def main():
    cfg = load_real_config()
    opts = cfg["real_v1"]["domain_audit"]
    trace = cfg["real_v1"]["trace"]
    manifest = json.loads(Path("data/real/alibaba_manifest.json").read_text(encoding="utf8"))
    cache = Path("data/real") / manifest["cache"]
    raw = manifest["raw"]
    meta_path = Path("data/raw/alibaba_v2018") / raw["meta"]
    if (file_hash(cache) != manifest["cache_sha256"] or manifest["config"] != trace
            or file_hash(meta_path) != raw["meta_sha256"]):
        raise ValueError("P3 inputs changed")
    stats = event_stats(read_events(meta_path), trace)
    cap_ref, hours = global_reference(cache, cfg)
    machines = pd.read_parquet(cache, filters=[("role", "==", "selected"), ("reason", "==", "eligible")])
    sizes = cfg["scales"]["resource_nodes"]
    if (machines.groupby("tier").window.nunique().to_dict() !=
            {k: trace["windows_per_tier"] for k in cfg["scales"]["load_levels"]} or
            machines.duplicated(["window", "machine_id"]).any()):
        raise ValueError("Unexpected candidate windows")
    dags = {}
    for scale, file in opts["stress_files"].items():
        dag, meta = parse_with_metadata(Path("data/raw/pegasus_dax") / file)
        wf = build_workflow(dag, cfg)
        if cfg.get("alns.m_max") != 2 or any((t.resource, t.mem) != (1, 1) for t in wf.tasks.values()):
            raise ValueError("Pair bound requires two replicas and unit demands")
        dags[scale] = wf, {**meta, "data_source": "pegasus_dax+alibaba_v2018", "raw": raw}
    domains, clips, placements = [], [], []
    for window, group in machines.groupby("window"):
        seed = opts["seed"] + int(window)
        indices = np.random.default_rng(seed).choice(len(group), max(sizes.values()), replace=False)
        pool = group.sort_values("machine_id").iloc[indices]
        for scale, size in sizes.items():
            rows = pool.iloc[:size].to_dict("records")
            key = dict(scale=scale, nodes=size, tier=rows[0]["tier"], window=int(window), seed=seed,
                       start_s=int(rows[0]["start_s"]), end_s=int(rows[0]["end_s"]),
                       sample_sha256=content_hash([m["machine_id"] for m in rows]))
            nodes = build_nodes(rows, cfg, cap_ref=cap_ref)
            alternate = build_nodes(rows, cfg, fd_source="trace2", cap_ref=cap_ref)
            control = build_nodes(rows, cfg, capacity_mode=cfg.get("layering.sensitivity_mode"))
            if any((n.layer, n.fault_domain) != (control[i].layer, control[i].fault_domain)
                   for i, n in nodes.items()):
                raise ValueError("Mapping comparison changed layers or domains")
            for source, sample in [("trace1", nodes), ("trace2", alternate)]:
                domains.append(dict(**key, source=source, **domain_stats(sample),
                                    fallback=sum(not n.fault_domain.startswith("fd") for n in sample.values())))
            for layer in LAYERS:
                speeds = np.array([n.compute for n in nodes.values() if n.layer == layer])
                low, high = cfg.get("layering.hybrid_multiplier_bounds")
                factor = cfg.get("layering.tier_factors")[layer]
                clips.append(dict(**key, layer=layer, count=len(speeds),
                                  upper=int((speeds >= cfg["f_std"]*(factor*high)).sum()),
                                  lower=int((speeds <= cfg["f_std"]*(factor*low)).sum())))
            placements.append(dict(**key, **stress(nodes, *dags[scale], key, cfg)))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("domains", domains), ("clipping", clips), ("replicas", placements),
                       ("preview_capacity", list(preview_capacity(cfg)))):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    write_manifest(dict(code_sha256=code_version()["sha256"], script_sha256=file_hash(__file__),
                        config_sha256=content_hash(cfg.data), cache_sha256=manifest["cache_sha256"],
                        raw=raw, settings=opts, mapping=cfg["real_v1"]["mapping"], status_audit=stats,
                        reference_scope="all eligible hours, P4 diagnostics only", cap_ref=cap_ref,
                        hours=hours, dags={s: meta["sha256"] for s, (_, meta) in dags.items()}),
                   OUT / "manifest.json")
    print(stats, cap_ref, hours)
    print(pd.DataFrame(placements).groupby("scale")[["tasks","active","resource_ok","domain_ok"]].sum())
    print(pd.DataFrame(clips).groupby("layer")[["count","upper","lower"]].sum())


if __name__ == "__main__":
    main()
