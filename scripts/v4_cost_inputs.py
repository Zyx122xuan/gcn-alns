"""Cost study. Synthetic DAGs use only the three training-internal development hours."""
from scripts.v4_upper import training, DEV, SOURCE, CFG, OUT, PROTOCOL3
from scripts.v4_cache import validation, MODEL3
from gcnalns.config import load_config
from gcnalns.data.real_inputs import read_pools, draw, case_meta
from gcnalns.data.synthetic import generate_raw_workflow
from gcnalns.data.instance_builder import build_instance, instance_to_dict
from gcnalns.utils.provenance import code_version, file_hash, content_hash, write_manifest
from gcnalns.utils.io import load_json

ROOT = OUT/"cost"
SLA = ["tight", "medium", "loose"]


def record(path, group):
    obj = load_json(path)
    m = obj["meta"]
    return dict(iid=obj["iid"], path=path.as_posix(), sha=file_hash(path), group=group,
                load=m["load"], hour=m["window"], sla=m["sla_scenario"], workflow=m["workflow_type"],
                tasks=len(obj["tasks"]), nodes=len(obj["nodes"]), seed=m["seed"])


def prepare():
    version = code_version()
    assert version["sha256"] == SOURCE
    cfg = load_config(CFG)
    rows = training()
    entries = [record(PROTOCOL3.parent/r["path"], "small") for r in rows if r["hour"] == DEV[r["load"]]]
    from pathlib import Path
    entries += [record(Path(r["path"]).relative_to(Path.cwd()), "validation") for r in validation()]
    assert len(entries) == 270
    pools, manifest = read_pools(cfg, {l:[h] for l,h in DEV.items()})
    options = dict(**cfg.get("real_v1.frozen_mapping"), fd_source="trace1", capacity_mode="hybrid")
    for scale, n in (("large", 500), ("medium", 100)):
        size = cfg["scales"]["resource_nodes"][scale]
        for index, wf in enumerate(cfg["workflow_types"]):
            for arm, (load, hour) in enumerate(DEV.items()):
                sla = SLA[(index+arm)%3]
                seed = 850000 + n*100 + 3*index + arm
                key = dict(role="train", scale=scale, load=load, window=hour, seed=seed, dag_seed=seed+100000)
                machines = draw(cfg, pools[hour], size, seed, "cluster")
                meta = case_meta(key, machines, manifest, options, "cluster")
                meta.update(data_source="synthetic_dag+alibaba_v2018", cluster_cap=5)
                raw = generate_raw_workflow(wf, n, seed+100000)
                iid = f"cost_synthetic_{wf}_{scale}_{load}_{sla}"
                inst = build_instance(raw, machines, cfg, iid, sla, meta, node_options=options)
                path = ROOT / "instances" / (iid+".json")
                data = instance_to_dict(inst)
                if path.exists():
                    assert content_hash(load_json(path)) == content_hash(data)
                else:
                    write_manifest(data, path)
                entries.append(record(path, scale))
                print(iid, n, size, flush=True)
    assert len({r["iid"] for r in entries}) == len(entries) == 300
    meta = dict(entries=entries, source=SOURCE, config=file_hash(CFG), model=file_hash(MODEL3),
                inputs=content_hash(entries), generator=file_hash(__file__))
    path = ROOT/"inputs.json"
    if path.exists():
        assert load_json(path) == meta
    else:
        write_manifest(meta,path)


if __name__ == "__main__":
    prepare()
