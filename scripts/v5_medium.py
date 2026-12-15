"""Generate and run 60 fresh synthetic DAGs on training-only trace snapshots."""
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from scripts.v5_run import (PRIOR,ROOT,CFG,MODEL3,V5,WORKERS,code_version,file_hash,content_hash,
                            load_json,write_manifest,entries,jobs,run_one,_worker_init)
from scripts.v4_cost_inputs import (load_config,read_pools,draw,case_meta,build_instance,
                                  instance_to_dict,generate_raw_workflow,record,SLA,training)
from gcnalns.data.real_inputs import partition

FOLDER=ROOT/"medium60"
REPS=list(range(100,105))


def prepare():
    cfg=load_config(CFG)
    assert code_version()["sha256"]==V5
    windows=partition(cfg)["train"]
    assert {h for hours in windows.values() for h in hours}=={r["hour"] for r in training()}
    pools,manifest=read_pools(cfg,windows)
    opts=dict(**cfg.get("real_v1.frozen_mapping"),fd_source="trace1",capacity_mode="hybrid")
    old=[load_json(e["path"]) for e in load_json(PRIOR/"inputs.json")["entries"] if e["group"]=="medium"]
    assert len(old)==15
    old_seeds={x["meta"][k] for x in old for k in ("seed","dag_seed")}
    old_graphs={content_hash([x[k] for k in ("tasks","edges","data")]) for x in old}
    out,graphs,seeds,resources=[],set(),set(),set()
    for i,kind in enumerate(cfg["workflow_types"]):
        for j,load in enumerate(("low","medium","high")):
            for b in range(4):
                index=i*12+j*4+b
                sla=SLA[(i+j+b)%3]
                hour=windows[load][(4*i+b+j)%6]
                seed,dag_seed=2100000+index,2200000+index
                seeds.update((seed,dag_seed))
                key=dict(role="train",scale="medium",load=load,window=hour,seed=seed,dag_seed=dag_seed)
                machines=draw(cfg,pools[hour],150,seed,"cluster")
                meta=case_meta(key,machines,manifest,opts,"cluster")
                meta.update(data_source="synthetic_dag+alibaba_v2018",cluster_cap=5)
                raw=generate_raw_workflow(kind,100,dag_seed)
                iid=f"v5_{kind}_medium_{load}_{sla}_{b}"
                inst=build_instance(raw,machines,cfg,iid,sla,meta,node_options=opts)
                data=instance_to_dict(inst)
                assert len(data["tasks"])==100 and len(data["nodes"])==150
                graphs.add(content_hash([data[k] for k in ("tasks","edges","data")]))
                resources.add(content_hash(data["nodes"]))
                path=FOLDER/"instances"/(iid+".json")
                if path.exists():
                    assert content_hash(load_json(path))==content_hash(data)
                else:
                    write_manifest(data,path)
                out.append(dict(**record(path,"medium60"),dag_seed=dag_seed))
    assert len(graphs)==len(resources)==60 and len(seeds)==120
    assert not (graphs & old_graphs or seeds & old_seeds)
    for fields,target in [(("workflow",),12),(("load",),20),(("sla",),20),
                          (("workflow","load"),4),(("workflow","sla"),4)]:
        assert set(Counter(tuple(e[k] for k in fields) for e in out).values())=={target}
    assert sorted(Counter((e["load"],e["sla"]) for e in out).values())==[6]*3+[7]*6
    assert sorted(Counter(e["hour"] for e in out).values())==[3]*12+[4]*6
    spec=dict(entries=out,inputs=content_hash(out),seed_overlap=0,graph_overlap=0,
              windows=windows,seeds=[cfg["seeds"]["alns"]+r for r in REPS],
              bootstrap=dict(unit="iid",draws=20000,seed=2026,ci="percentile 95%",
                             primary="mean of within-instance paired percent changes, GCN vs ALNS"))
    p=FOLDER/"inputs.json"
    if p.exists():
        assert load_json(p)==spec
    else:
        write_manifest(spec,p)


def main():
    if not (ROOT/"static"/"dags.csv").exists():
        raise ValueError("Finish the static analysis before running")
    prepare()
    rows=entries("medium60")
    spec=dict(source=V5,inputs=content_hash(rows),model=file_hash(MODEL3),config=file_hash(CFG),
              script=file_hash("scripts/v5_run.py"),driver=file_hash(__file__),helpers=file_hash("scripts/v4_cost_run.py"),
              workers=WORKERS,stage="medium60",cache=True,iterations=1000,reps=REPS)
    f=FOLDER/"manifest.json"
    if f.exists():
        assert load_json(f)["spec"]==spec
    else:
        write_manifest(dict(spec=spec,commit=code_version()["git_commit"]),f)
    (FOLDER/"runs").mkdir(exist_ok=True)
    (FOLDER/"runs"/".gitignore").write_text("*\n")
    files={}
    tasks=[(s,e,m,REPS[r]) for s,e,m,r in jobs("medium60",rows)]
    print("Ready",len(tasks),content_hash(rows),flush=True)
    t=time.perf_counter()
    with ProcessPoolExecutor(WORKERS,initializer=_worker_init) as pool:
        fs={pool.submit(run_one,task):task for task in tasks}
        for f in as_completed(fs):
            if f.exception():
                import traceback
                traceback.print_exception(f.exception())
                print("FAILED",fs[f][1]["iid"],fs[f][2:],flush=True)
                continue
            key,digest=f.result()
            files[key]=digest
            if len(files)==1 or len(files)%10==0:
                print(len(files),"/",len(tasks),round(time.perf_counter()-t,1),flush=True)
    assert len(files)==600
    write_manifest(dict(spec=spec,wall_s=time.perf_counter()-t,files=dict(sorted(files.items()))),FOLDER/"complete.json")


if __name__=="__main__":
    main()
