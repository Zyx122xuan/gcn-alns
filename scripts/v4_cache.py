"""Exact on/off validation benchmark. Only the v3 validation split is opened."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
import random
import time
import pandas as pd

from gcnalns.config import Config,load_config
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.eval import metrics
from gcnalns.experiments.runner import make_scheduler,_worker_init
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import content_hash,code_version,file_hash,write_manifest
from scripts.real_protocol3 import MODEL3,ROOT,V3,PROTOCOL3

CFG=V3/"fixed.yaml"
OUT=ROOT/"v4"
CACHE=OUT/"cache"
WORKERS=16


def validation():
    lock=load_json(V3/"freeze.json")
    doc=load_json(PROTOCOL3)
    digest=doc.pop("sha256")
    if (digest!=content_hash(doc) or digest!=lock["protocol_sha256"]
            or file_hash(MODEL3)!=lock["model_sha256"] or file_hash(CFG)!=lock["selected_config_sha256"]):
        raise ValueError("Changed v3 inputs")
    rows=doc["splits"]["val"]
    for row in rows:
        p=(PROTOCOL3.parent/row["path"]).resolve()
        if (not p.is_relative_to((PROTOCOL3.parent/"val").resolve()) or
                not row["iid"].startswith("val_") or file_hash(p)!=row["sha256"]):
            raise ValueError("Wrong validation split")
        row["path"]=str(p)
    if len(rows)!=135 or len({r["iid"] for r in rows})!=135:
        raise ValueError("Incomplete validation")
    return rows


def setup(folder,entries,stage):
    folder.mkdir(parents=True,exist_ok=True)
    files=folder/"runs"
    files.mkdir(exist_ok=True)
    (files/".gitignore").write_text("*\n")
    manifest=folder/"manifest.json"
    version=code_version()
    spec=dict(stage=stage,source=version["sha256"],inputs=content_hash(entries),
              config=file_hash(CFG),v3_model=file_hash(MODEL3),workers=WORKERS,repeats=5,
              max_iter=1000,split="val",script=file_hash(__file__))
    if manifest.exists():
        previous=load_json(manifest)
        if previous["spec"]!=spec:
            raise ValueError("Incompatible run directory")
        return previous
    record=dict(spec=spec,git=version["git_commit"],started=time.time())
    write_manifest(record,manifest)
    return record


def measure(entry,algo,rep,cache,extra=None,observe=None):
    cfg=Config(deepcopy(load_config(CFG).data))
    cfg["alns"].update(verification_cache=cache,**(extra or {}))
    if cfg["alns"]["max_iter"]!=1000 or file_hash(entry["path"])!=entry["sha256"]:
        raise ValueError("Validation input changed")
    inst=load_instance(entry["path"],cfg)
    fac=get_factory(inst,cfg)
    scheduler=make_scheduler(algo,cfg,seed=rep,model_path=str(MODEL3))
    if observe:
        observe(scheduler)
    original=metrics.verify
    finals=0
    def verify_final(*args,**kwargs):
        nonlocal finals
        if scheduler._verification_cache is not None:
            raise AssertionError("Cache not released before final verification")
        finals+=1
        return original(*args,**kwargs)
    metrics.verify=verify_final
    try:
        start=time.perf_counter()
        sol=scheduler.schedule(inst)
        record=metrics.evaluate(inst,sol,cfg,algo,fac,scheduler,rep)
        duration=time.perf_counter()-start
    finally:
        metrics.verify=original
    if finals!=1 or inst.iid!=entry["iid"]:
        raise AssertionError("Final verification missing")
    deployment=dict(placement=sol.placement,mode=sol.mode,order=sol.order,meta=sol.meta)
    return dict(iid=inst.iid,algo=algo,rep=rep,cache=cache,seconds=duration,
                hits=scheduler.verification_hits,misses=scheduler.verification_misses,
                finals=finals,verify_s=record["verify_time"],solution=content_hash(deployment),
                feasible=record["feasible"],cost=record["cost_total"],rmax=record["r_max"],
                c_base=record["c_base"],deployment=deployment),scheduler


def pair(task):
    entry,algo,rep,first=task
    dest=CACHE/"runs"/f"{entry['iid']}_{algo}_{rep}.json"
    if not dest.exists():
        rows=[measure(entry,algo,rep,v)[0] for v in (first,not first)]
        write_manifest(dict(rows=rows),dest)
    rows=load_json(dest)["rows"]
    off,on=sorted(rows,key=lambda x:x["cache"])
    if (off["hits"] or on["hits"]+on["misses"]!=off["misses"] or
            any(x["iid"]!=entry["iid"] or x["rep"]!=rep or x["algo"]!=algo or x["finals"]!=1
                or content_hash(x["deployment"])!=x["solution"] for x in rows)):
        raise AssertionError("Call accounting or provenance mismatch")
    result=dict(iid=entry["iid"],rep=rep,algo=algo,cache_first=first,
                off=off["seconds"],on=on["seconds"],hits=on["hits"],misses=on["misses"],
                off_sha=off["solution"],on_sha=on["solution"],feasible=on["feasible"],
                cost=on["cost"],rmax=on["rmax"])
    for key in ("deployment","feasible","cost","rmax","c_base"):
        result[key+"_same"]=off[key]==on[key]
    return result


def run_tasks(tasks,func):
    random.Random(4815).shuffle(tasks)
    results=[]
    start=time.time()
    with ProcessPoolExecutor(WORKERS,initializer=_worker_init) as pool:
        pending=[pool.submit(func,t) for t in tasks]
        for future in as_completed(pending):
            results.append(future.result())
            if len(results)%25==0 or len(results)==1:
                print(len(results),"/",len(tasks),round(time.time()-start,2),flush=True)
    return results


def main():
    entries=validation()
    spec=setup(CACHE,entries,"cache")
    tasks=[(e,a,r,bool((j+r+i)%2)) for i,a in enumerate(["ALNS","GCN-ALNS"])
           for j,e in enumerate(entries) for r in range(5)]
    data=pd.DataFrame(run_tasks(tasks,pair)).sort_values(["algo","iid","rep"])
    data.to_csv(CACHE/"pairs.csv",index=False)
    if (len(data)!=1350 or data.duplicated(["iid","rep","algo"]).any()
            or code_version()["sha256"]!=spec["spec"]["source"]):
        raise ValueError("Missing validation pairs or changed code")
    same=data.filter(regex="_same$").all(axis=1)
    print("mismatches",int((~same).sum()),flush=True)
    if not same.all():
        raise ValueError("Cache acceptance failed")
    results=[]
    for name,g in data.groupby("algo"):
        results.append(dict(algorithm=name,pairs=len(g),passes=int(g.feasible.sum()),
                    seconds_off=g.off.mean(),seconds_on=g.on.mean(),speedup=g.off.sum()/g.on.sum(),
                    median_speedup=(g.off/g.on).median(),hits=int(g.hits.sum()),misses=int(g.misses.sum()),
                    hit_rate=g.hits.sum()/(g.hits+g.misses).sum()))
    elapsed=time.time()-spec["started"]
    write_manifest(dict(results=results,seconds=elapsed,pairs=len(data),mismatches=0,
                 source=spec["spec"]["source"],pairs_sha256=file_hash(CACHE/"pairs.csv")),CACHE/"acceptance.json")
    print(results,elapsed,flush=True)


if __name__=="__main__":
    main()
