"""Development-only removal score controls. Use the unmodified solver and exact R1."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import ccr_execute as ce,ccr_run as cr,v5_supplement as st
from scripts.ccr_build import content_hash,file_hash,load_json,write_manifest
from gcnalns.utils.provenance import json_safe

ROOT=cr.OUT.parent/"removal"
WORK=ROOT/"runs"
BASE,L=cr.BASE,cr.L
C,R,P2="P2+Lc","P2+Lr","P2"
ARMS=[BASE,P2,L,C,R]
TAGS=["raw","c1","c10x"]
GROUPS=["medium60","real_medium"]
OP=["selected","available","best","better","final_weight","guided_restarts"]
COLS=cr.COLS+["checks","prefix","rmax",*OP]
ATTR="iid group workflow sla tag hour seed parent ccr load".split()


def comm_scores(inst,sol,cfg):
    """Each cross-node replica pair is charged to both incident tasks."""
    scores=dict.fromkeys(sol.placement,0.)
    coef=cfg["cost"]["comm_cost_coef"]
    for edge in inst.workflow.edges:
        i,j=edge
        fee=coef*inst.workflow.data.get(edge,0.)
        if fee:
            for u in sol.placement[i]:
                for v in sol.placement[j]:
                    if u!=v:
                        scores[i]-=fee
                        scores[j]-=fee
    return scores


def stream(parent,alns_seed):
    key=content_hash(["removal-random-v1",parent,int(alns_seed)])
    return np.random.Generator(np.random.PCG64(int(key[-32:],16)))


def random_scores(sol,rng):
    return dict(zip(sorted(sol.placement),rng.random(len(sol.placement)).tolist()))


def controls(method,parent):
    def make(label,seed):
        assert method in (C,R) and label==L
        s,cfg=st.scheduler(L,seed)
        extra=stream(parent,cfg.get("seeds.alns",2026)+seed) if method==R else None
        destroy=s._destroy
        def swap(name,inst,sol,fac,hook):
            if name!=st.LOW:
                return destroy(name,inst,sol,fac,hook)
            assert hook is not None and s.phase_start is not None
            scores=comm_scores(inst,sol,cfg) if method==C else random_scores(sol,extra)
            return destroy(name,inst,sol,fac,lambda i,k:scores[i])
        s._destroy=swap
        return s,cfg
    return make


def solve(e,r,m,ref):
    if m==P2:
        x,_=ce.solve(e,r,m,ref)
        assert not x["available"]
    else:
        with patch.object(ce,"scheduler",controls(m,e["parent"])):
            x,_=ce.solve(e,r,L,ref)
        x["method"]=m
        assert x["available"]==x["guided"]
    assert not x["guided_restarts"]
    return x


def reuse_p2(e):
    return e["tag"]=="raw" and e["group"]=="medium60"


def inputs():
    a=load_json(cr.OUT/"inputs.json")
    assert __debug__ and content_hash(a["entries"])==a["inputs"]
    assert st.code_version()["sha256"]==st.SOURCE==a["source"]
    assert file_hash(st.MODEL3)==a["model"] and file_hash(st.CFG)==a["config"]
    es=[x for x in a["entries"] if x["tag"] in TAGS and x["group"] in GROUPS]
    assert Counter((x["group"],x["tag"]) for x in es)=={(g,t):n for g,n in zip(GROUPS,[60,135]) for t in TAGS}
    assert len({x["iid"] for x in es})==585
    for x in es:
        assert file_hash(x["path"])==x["sha"] and load_json(x["path"])["meta"]["role"]=="train"
    return es


def spec(es):
    paths=[cr.OUT/k for k in ("audit.json","complete_baseline.json","complete_guided.json","guided.csv")]
    paths+=[st.OUT/"complete_medium.json",st.OUT/"complete_factor.json",st.OLD/"complete_split.json",
            st.PRUNE/"complete_R1.json",st.ORIGINAL/"complete_paired.json"]
    paths+=["scripts/"+name+".py" for name in ("ccr_run","ccr_execute","v5_supplement","v5_entries","v5_phase","v5_run","v4_cost_run")]
    assert not (ROOT/"STOP.json").exists()
    return dict(plan=file_hash(ROOT/"PLAN_ZH.md"),script=file_hash(__file__),source=st.SOURCE,
        inputs=content_hash(es),config=file_hash(st.CFG),model=file_hash(st.MODEL3),workers=st.WORKERS,
        proofs={str(k):file_hash(k) for k in paths})


def get_pack(f,hashes):
    assert file_hash(f)==hashes[f.name]
    return cr.read(f)


def files():
    return [load_json(path)["files"] for path in [cr.OUT/"complete_baseline.json",cr.OUT/"complete_guided.json",
        st.OUT/"complete_medium.json",st.OUT/"complete_factor.json",st.OLD/"complete_split.json",
        st.PRUNE/"complete_R1.json",st.ORIGINAL/"complete_paired.json"]]


def previous(e,r,manifests):
    ba,gu,med,fac,split,pruned,orig=manifests
    if reuse_p2(e):
        orig_e={k:v for k,v in e.items() if k in "iid path sha group load hour sla workflow tasks nodes seed dag_seed".split()}
        pre,_,ref=st.read_baseline(orig_e,r,orig)
        a=st.get_r1(e,r,st.ALNS,pruned)
        assert a["feasible"]==pre["feasible"]
        a.update(method=BASE,first=pre["first"],checks=len(ref),prefix=content_hash(ref),
                 restarts=pre["restarts"],guided=0)
        q=st.prior.dest(e,P2,r)
        assert file_hash(q)==split[q.name]
        old=load_json(q)
        old.update(prune_s=old["r1"]["seconds"])
        l=get_pack(st.target("factor",e,r,L),fac)["rows"][0]
        return [a,l,old],ref
    ref_pack=get_pack(st.target("medium",e,r,"paired"),med) if e["tag"]=="raw" else get_pack(cr.path(e,r,"baseline"),ba)
    a=ref_pack["rows"][0]
    l=get_pack(cr.path(e,r,"guided"),gu)["rows"][-1]
    return [a,l],ref_pack["trace"]


def audit(x,a,e,r,digest,n):
    assert x["rep"]==r and x["iid"]==e["iid"] and x["sha"]==e["sha"]
    assert x["offset"]==(100 if e["group"]=="medium60" else 4000000)+r
    assert x["solution"]==content_hash(x["deployment"])
    assert x["prefix"]==digest and x["checks"]==n
    assert x["feasible"]==a["feasible"] and x["first"]==a["first"]
    assert n==1+(x["first"] if x["first"] is not None else x["steps"])
    if x["first"] is None:
        assert a["solution"]==x["solution"] and not x["guided"]
    else:
        assert x["feasible"]
    if x["method"] in (C,R,L):
        assert x["available"]==x["guided"] and not x["guided_restarts"]
        assert x["best"]+x["better"]<=x["selected"]<=x["available"]
        assert (x["final_weight"] is not None)==bool(x["available"])
    assert np.isclose(sum(x[k] for k in st.prior.PARTS),x["cost"],rtol=1e-10,atol=1e-10)


def strip(x,e):
    return {**{k:e[k] for k in ATTR},**{k:x.get(k) for k in COLS}}


def save(pack,path):
    tmp=path.with_suffix(".tmp")
    with gzip.open(tmp,"wt",encoding="utf8",compresslevel=1) as f:
        json.dump(json_safe(pack),f,allow_nan=False,separators=(",",":"))
    os.replace(tmp,path)
    return file_hash(path)


def trace_file(e,r):
    return WORK/f"ref_{e['iid']}_{r}.json.gz"


def prepare(es,meta):
    assert file_hash(cr.OUT/"guided.csv")==load_json(cr.OUT/"audit.json")["data"]
    frame=pd.read_csv(cr.OUT/"guided.csv",float_precision="round_trip").set_index(["iid","rep","method"])
    manifests=files()
    stored,proof=[],{}
    for e in es:
        for r in range(5):
            rows,ref=previous(e,r,manifests)
            digest=content_hash(ref)
            a=rows[0]
            assert [x["method"] for x in rows]==([BASE,L,P2] if reuse_p2(e) else [BASE,L])
            for x in rows:
                audit(x,a,e,r,digest,len(ref))
                if x["method"]!=P2:
                    old=frame.loc[e["iid"],r,x["method"]]
                    for k in ["sha","solution","steps","offset","feasible","cost","extra","checks","prefix",*st.prior.PARTS]:
                        assert x[k]==old[k],(e["iid"],k)
                    x["seconds"]=old["seconds"]
                stored.append(strip(x,e))
            path=trace_file(e,r)
            proof[path.name]=save(dict(a=strip(a,e),trace=ref),path)
    assert len(stored)==6150 and len(proof)==2925
    df=pd.DataFrame(stored)
    df.to_csv(ROOT/"reuse.csv",index=False)
    write_manifest(dict(spec=meta,files=proof,table=file_hash(ROOT/"reuse.csv")),ROOT/"reuse.json")
    print("prior verified",len(stored),len(proof),flush=True)


def init(flag,digest,refs):
    global stamp,ref_files
    stamp=digest
    ref_files=refs
    st.stop=flag
    st._worker_init()


def worker(job):
    if st.stop.value:
        return
    e,r,m=job
    try:
        old=get_pack(trace_file(e,r),ref_files)
        a,ref=old["a"],old["trace"]
        p=WORK/f"run_{e['iid']}_{r}_{m}.json.gz"
        if not p.exists():
            x=solve(e,r,m,ref)
            audit(x,a,e,r,a["prefix"],len(ref))
            h=save(dict(row=x,stamp=stamp),p)
        else:
            d=cr.read(p)
            assert d["stamp"]==stamp
            x=d["row"]
            audit(x,a,e,r,a["prefix"],len(ref))
            h=file_hash(p)
        return p.name,h,x["checks"]
    except BaseException:
        if not st.stop.value:
            st.stop.value=1
            write_manifest(dict(iid=e["iid"],r=r,m=m,reason=traceback.format_exc()),ROOT/"STOP.json")
        return


def main():
    es=inputs()
    meta=spec(es)
    WORK.mkdir(exist_ok=True)
    (WORK/".gitignore").write_text("*\n")
    if not (ROOT/"reuse.json").exists():
        prepare(es,meta)
    reuse=load_json(ROOT/"reuse.json")
    assert reuse["spec"]==meta and reuse["table"]==file_hash(ROOT/"reuse.csv")
    if sys.argv[1]=="prepare":
        return
    assert sys.argv[1]=="run" and not (ROOT/"complete.json").exists()
    rows=pd.read_csv(ROOT/"reuse.csv").query("method==@L")
    times=rows.set_index(["iid","rep"]).seconds.to_dict()
    jobs=[(e,r,m) for e in es for r in range(5) for m in ([C,R] if reuse_p2(e) else [C,R,P2])]
    assert len(jobs)==8475
    jobs.sort(key=lambda j:-times[j[0]["iid"],j[1]])
    start=time.perf_counter()
    flag=mp.RawValue("i",0)
    seen={}
    count=0
    with ProcessPoolExecutor(st.WORKERS,initializer=init,initargs=(flag,content_hash(meta),reuse["files"])) as pool:
        futures=[pool.submit(worker,j) for j in jobs]
        for f in as_completed(futures):
            item=f.result()
            if not item or flag.value:
                for other in futures:
                    other.cancel()
                raise RuntimeError("Stopped. See STOP.json")
            name,h,n=item
            seen[name]=h
            count+=n
            if len(seen)==1 or len(seen)%50==0:
                print(len(seen),"/",len(jobs),count,"checks",round(time.perf_counter()-start,1),"s",flush=True)
    assert len(seen)==8475 and not flag.value and spec(es)==meta
    write_manifest(dict(spec=meta,files=dict(sorted(seen.items())),checks=count,
        reused=file_hash(ROOT/"reuse.json"),wall_s=time.perf_counter()-start),ROOT/"complete.json")
    print("verified",len(seen),count,flush=True)


if __name__=="__main__":
    main()
