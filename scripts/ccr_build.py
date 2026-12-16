"""CCR development inputs and common warm-start audit. No model fitting."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd

from gcnalns.core.dag import compute_structural
from gcnalns.data.instance_builder import instance_from_dict
from gcnalns.data.links import get_factory
from gcnalns.data.sla import generate_sla
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import content_hash,file_hash,write_manifest,code_version

OUT=Path("results/real_v1/v5/ccr")
PLAN=OUT/"PLAN_ZH.md"
TARGETS={"raw":None,"c01":.01,"c10":.1,"c50":.5,"c1":1.,"c10x":10.}
GROUPS=["small","real_medium","medium60"]
BANDWIDTH=223/6


def ccr(x):
    work=math.fsum(t["workload"] for t in x["tasks"].values())/1000
    assert work>0 and math.isfinite(work)
    assert len(x["data"])==len(x["edges"]) and set(x["data"])=={f"{i},{j}" for i,j in x["edges"]}
    assert all(math.isfinite(v) and v>=0 for v in x["data"].values())
    return math.fsum(x["data"].values())/BANDWIDTH/work


def keys(x):
    topology={"tasks":x["tasks"],"edges":sorted(x["edges"])}
    return dict(family=content_hash(dict(**topology,data=x["data"])),topology=content_hash(topology),
        resources=content_hash(x["nodes"]),snapshot=content_hash([x["meta"]["window"],x["meta"]["machine_ids"]]))


def condition(x,tag):
    c=ccr(x)
    t=TARGETS[tag]
    status="raw" if t is None else ("zero" if not c else "above" if c>t else "equal" if c==t else "scaled")
    return dict(tag=tag,original_ccr=c,target=t,status=status,
                multiplier=t/c if status=="scaled" else 1. if status in ("equal","raw") else None)


def build(x,tag,cfg):
    spec=condition(x,tag)
    assert spec["status"] in ("raw","scaled")
    assert cfg.get("f_std")==1000 and cfg.get("schedule.order")=="ranku"
    assert sorted(v["bw"] for v in cfg["links"]["table"].values())==[8,10,15,40,50,100]
    assert cfg.get("sla.r_floor")==2
    meta=x["meta"]
    sla=meta["sla_scenario"]
    a,b={"tight":(1.75,.35),"medium":(2.,.60),"loose":(3.,1.5)}[sla]
    factor=spec["multiplier"]
    y=x if tag=="raw" else dict(x,iid=x["iid"]+"__"+tag,
        data={k:v*factor for k,v in x["data"].items()},meta=dict(meta,ccr_transform=spec))
    inst=instance_from_dict(y)
    compute_structural(inst.workflow,inst.continuum,cfg,get_factory(inst,cfg))
    ref,d,r=generate_sla(inst,cfg,sla)
    assert ref>0 and math.isfinite(ref) and d==a*ref and r==max(2.,b*ref)
    if tag=="raw":
        assert (meta["t_ref"],x["deadline"],x["recovery_window"])==(ref,d,r)
    else:
        y.update(deadline=d,recovery_window=r)
        y["meta"].update(t_ref=ref,alpha=a,beta=b,r_floor=2.)
    actual=ccr(y)
    target=spec["target"] or spec["original_ccr"]
    assert abs(actual-target)<=1e-10*max(1,target)
    assert set(y)==set(x) and all(x[k]==y[k] for k in set(x)-{"iid","data","meta","deadline","recovery_window"})
    assert all(y["meta"][k]==v for k,v in meta.items() if k!="t_ref")
    for k,v in x["data"].items():
        assert y["data"][k]==v*factor and (v==0)==(y["data"][k]==0)
    return y,dict(**spec,ccr=actual,t_ref=ref,deadline=d,rmax_budget=r)


def save_once(obj,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    payload=json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
    if path.exists():
        assert path.read_bytes()==payload
    else:
        tmp=path.with_suffix(".tmp")
        tmp.write_bytes(payload)
        tmp.replace(path)
    assert content_hash(load_json(path))==content_hash(obj)
    return file_hash(path)


def prepare(e):
    from scripts import v5_supplement as st
    x=load_json(e["path"])
    assert x["meta"]["role"]=="train" and e["sha"]==file_hash(e["path"])
    assert x["meta"]["window"]==e["hour"] and x["meta"]["seed"]==e["seed"]
    key=keys(x)
    base={**e,**key}
    base.update(parent=e["iid"],parent_sha=e["sha"])
    out=[]
    for tag in TARGETS:
        info=condition(x,tag)
        if info["status"] not in ("raw","scaled"):
            out.append(dict(**base,**info))
            continue
        s,cfg=st.scheduler(st.BASE,{"small":0,"medium60":100,"real_medium":4000000}[e["group"]])
        y,spec=build(x,tag,cfg)
        path=Path(e["path"]) if tag=="raw" else OUT/"inputs"/(y["iid"]+".json")
        sha=e["sha"] if tag=="raw" else save_once(y,path)
        inst=st.load_instance(path,cfg)
        fac=get_factory(inst,cfg)
        cur=s._initial_solution(inst,fac,None,None)
        warm=s._full_eval(inst,cur,fac)[0].feasible
        out.append(dict(base,**spec,iid=y["iid"],path=path.as_posix(),sha=sha,warm=bool(warm)))
    return out


def describe(entries):
    df=pd.DataFrame(entries)
    orig=df[df.tag=="raw"].set_index("parent")
    rows=[]
    for (tag,g),b in df.groupby(["tag","group"],sort=False):
        a=orig.loc[b.parent]
        rec=dict(tag=tag,group=g,n=len(b),eligible=len(a),warm=int(b.warm.sum()),warm_pct=100*b.warm.mean(),
            baseline_pct=100*a.warm.mean(),change_pp=100*(b.warm.mean()-a.warm.mean()))
        for k in ("ccr","multiplier","t_ref","deadline","rmax_budget"):
            for label,v in zip(["min","p25","median","p75","max"],np.percentile(b[k],[0,25,50,75,100])):
                rec[k+"_"+label]=v
            rec[k+"_mean"]=b[k].mean()
            if k in ("t_ref","deadline","rmax_budget"):
                rec[k+"_ratio_median"]=np.median(b[k].values/a[k].values)
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    from scripts import v5_supplement as st
    assert __debug__ and not (OUT/"inputs.json").exists()
    (OUT/"inputs").mkdir(exist_ok=True)
    (OUT/"inputs"/".gitignore").write_text("*\n")
    originals=[]
    for stage in ("factor","medium"):
        entries,meta=st.design(stage)
        st.verify(stage,meta)
        originals+=entries
    assert len(originals)==330
    with ProcessPoolExecutor(st.WORKERS,initializer=st._worker_init) as pool:
        rows=[]
        for j,items in enumerate(pool.map(prepare,originals),1):
            rows+=items
            if j%30==0: print(j,flush=True)
    assert len(rows)==1980
    entries=[x for x in rows if x["status"] in ("raw","scaled")]
    assert len(entries)==len({x["iid"] for x in entries})==1671
    assert Counter(x["tag"] for x in entries)==dict(zip(TARGETS,[330,162,216,303,330,330]))
    assert code_version()["sha256"]==st.SOURCE
    meta=dict(plan=file_hash(PLAN),source=st.SOURCE,model=file_hash(st.MODEL3),config=file_hash(st.CFG),
        generator=file_hash(__file__),inputs=content_hash(entries),entries=entries)
    pd.DataFrame(rows).to_csv(OUT/"conditions.csv",index=False)
    tab=describe(entries)
    tab.to_csv(OUT/"preflight.csv",index=False)
    write_manifest(meta,OUT/"inputs.json")
    print(tab["tag group n ccr_min ccr_median ccr_max multiplier_max warm_pct change_pp".split()].round(6).to_string(index=False))


if __name__=="__main__":
    main()
