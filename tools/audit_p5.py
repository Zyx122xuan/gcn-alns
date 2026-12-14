"""Post-freeze resource diagnostics. No solution evaluation or SLA tuning."""
from pathlib import Path

import pandas as pd

from gcnalns.config import load_config
from gcnalns.data.instance_builder import build_workflow, instance_from_dict
from gcnalns.data.layering import build_nodes
from gcnalns.data.protocol import load_protocol
from gcnalns.data.real_inputs import DAX, LAYERS, draw, partition, read_pools, workflow
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import content_hash
from tools.audit_real_domains import domain_stats, stress
from tools.prepare_real import P5, ROOT


def main():
    cfg = load_config(P5/"real_config.yaml")
    lock = load_json(P5/"frozen.json")
    windows = partition(cfg)
    all_windows = {t: sum((ws[t] for ws in windows.values()),[]) for t in windows["test"]}
    pools, manifest = read_pools(cfg, all_windows)
    options = dict(cap_ref=lock["references"], bounds=lock["bounds"])
    clips, audit, records, alternatives = [], [], [], []
    vocabulary = set(cfg.get("fault_domain.vocabulary"))
    for role, split in load_protocol(ROOT/"protocol.json")["splits"].items():
        for item in split:
            inst = instance_from_dict(load_json(item["path"]))
            m = inst.meta
            key = dict(role=role, file=m["file"], scale=m["scale"], tier=m["load"],
                       window=m["window"], seed=m["seed"], nodes=inst.continuum.num_nodes)
            records.append(dict(**key, iid=inst.iid, scenario=m["sla_scenario"],
                                tasks=inst.workflow.num_tasks, imputed=m["imputed"]))
            if m["sla_scenario"] != "tight":
                continue
            nodes = inst.continuum.nodes
            sample = draw(cfg, pools[m["window"]], len(nodes), m["seed"])
            if ([r["machine_id"] for r in sample] != m["machine_ids"] or
                    nodes != build_nodes(sample, cfg, **options)):
                raise ValueError("Snapshot replay mismatch")
            for layer in LAYERS:
                group = [n for n in nodes.values() if n.layer==layer]
                ratios = [(1-n.load)/lock["references"][layer] for n in group]
                for lo,hi in cfg.get("real_v1.protocol.bounds"):
                    base_speed = cfg["f_std"]*cfg.get("real_v1.mapping.tier_factors")[layer]
                    alternatives.append(dict(role=role,tier=m["load"],layer=layer,lo=lo,hi=hi,
                                             count=len(group), lower=sum(x<=lo for x in ratios),
                                             upper=sum(x>=hi for x in ratios),
                                             speed=sum(base_speed*min(hi,max(lo,x)) for x in ratios)))
                clips.append(dict(**key, layer=layer, count=len(group),
                                  unseen=sum(n.fault_domain not in vocabulary for n in group),
                                  lower=sum(v<=lock["bounds"][0] for v in ratios),
                                  upper=sum(v>=lock["bounds"][1] for v in ratios),
                                  compute_sum=sum(n.compute for n in group)))
            audit.append(dict(**key, **domain_stats(nodes),
                              **stress(nodes,inst.workflow,m,key,cfg)))
    pd.DataFrame(records).to_csv(P5/"inventory.csv",index=False)
    pd.DataFrame(clips).to_csv(P5/"protocol_clips.csv",index=False)
    alt = pd.DataFrame(alternatives).groupby(["role","tier","layer","lo","hi"]).sum()
    for col in ("lower","upper","speed"):
        alt[col] /= alt["count"]
    alt.to_csv(P5/"clip_comparison.csv")
    pd.DataFrame(audit).to_csv(P5/"protocol_domains.csv",index=False)
    # Same seeds and nested pools as P4, independently of solver outputs.
    diag = []
    opts = cfg.get("real_v1.domain_audit")
    for w,pool in sorted(pools.items()):
        seed = opts["seed"]+w
        for method in ("cluster","random"):
            batch = draw(cfg,pool,max(cfg["scales"]["resource_nodes"].values()),seed,method)
            for scale,n in cfg["scales"]["resource_nodes"].items():
                rows = batch[:n]
                nodes = build_nodes(rows,cfg,**options)
                key = dict(window=w,tier=rows[0]["tier"],seed=seed,scale=scale,nodes=n,sampling=method,
                           start_s=int(rows[0]["start_s"]),end_s=int(rows[0]["end_s"]),
                           sample_sha256=content_hash([r["machine_id"] for r in rows]))
                raw,meta = workflow(DAX/opts["stress_files"][scale])
                meta = {**meta, "data_source":"pegasus_dax+alibaba_v2018","raw":manifest["raw"]}
                diag.append(dict(**key, **domain_stats(nodes),
                                 **stress(nodes,build_workflow(raw,cfg),meta,key,cfg)))
    pd.DataFrame(diag).to_csv(P5/"sampling.csv",index=False)
    print("sampling checks",len(diag),"protocol pools",len(audit))


if __name__ == "__main__":
    main()
