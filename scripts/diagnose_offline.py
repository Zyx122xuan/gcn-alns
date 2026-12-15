"""Offline fault replay and scoring of observed actions. Never feed labels to an algorithm."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import gzip
import json
import math
import pickle
import sys
import time
from pathlib import Path

from scripts.diagnose_trace import inputs,TEMP,CFG,VAL,ALGS,ident,pack
from scripts.diagnose_chain import label,EPS
from gcnalns.config import load_config
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import file_hash
from gcnalns.core.model import Solution
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.core.recovery import verify
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory


def save(out,obj):
    tmp=out.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,separators=(",",":"),allow_nan=False),encoding="utf8")
    tmp.replace(out)


def common(iid,name,inst):
    return dict(iid=iid,algo=name,n=inst.workflow.num_tasks,role=inst.meta["role"],
                dag=inst.meta["file"],tier=inst.meta["load"],sla=inst.meta["sla_scenario"])


def final(args):
    iid,path,name,refs=args
    out=TEMP/("end_"+iid+"_"+name+".json")
    if out.exists():
        return
    cfg=load_config(CFG)
    inst=load_instance(path,cfg)
    factory=get_factory(inst,cfg)
    rows=[]
    for r in refs:
        p=VAL/r["solution_path"]
        if file_hash(p)!=r["solution_sha256"] or file_hash(path)!=r["instance_sha256"]:
            raise ValueError("Changed deployment")
        data=load_json(p)
        sol=Solution(**{k:{int(i):v for i,v in data[k].items()} for k in ("placement","mode","order")})
        base=compute_schedule(inst,sol,factory,cfg)
        res=verify(inst,sol,factory,cfg,base)
        if (r["feasible"]!=res.feasible or abs(res.r_max-r["r_max"])>EPS or abs(base.cmax-r["c_base"])>EPS
                or res.n_faults!=r["n_faults"]):
            raise ValueError("Replay mismatch")
        info=label(inst,sol,base,res,factory,cfg)
        rows.append(dict(**common(iid,name,inst),rep=r["rep"],feasible=res.feasible,
                         r_eff=res.r_eff,r_max=res.r_max,budget_s=inst.recovery_window,
                         n_faults=res.n_faults,totals={k:len(v) for k,v in res.by_kind.items()},**info))
    save(out,rows)


def profile(args):
    iid,path,name,tracefile=args
    out=TEMP/("profile2_"+iid+"_"+name+".json")
    if out.exists():
        return
    cfg=load_config(CFG)
    inst=load_instance(path,cfg)
    fac=get_factory(inst,cfg)
    x=pickle.load(gzip.open(tracefile))
    seen={}
    observed={}
    def replay(packed,r=None):
        sol=Solution(placement=packed[0],mode=packed[1])
        key=ident(sol)
        if r is not None:
            signature=(r.c_base,r.feasible,r.r_max,r.r_eff,r.per_fault)
            if observed.setdefault(key,signature)!=signature:
                raise ValueError("Inconsistent repeat validation")
        if key in seen:
            return seen[key]
        b=compute_schedule(inst,sol,fac,cfg)
        if r is None:
            r=verify(inst,sol,fac,cfg,b)
        if abs(r.c_base-b.cmax)>EPS:
            raise ValueError("Changed placement")
        z=label(inst,sol,b,r,fac,cfg)
        narrow=0
        for w in z["worst"]:
            if w["attributed"]:
                narrow|=w["mask"]
        seen[key]=dict(key=len(seen),mask=z["bits"],narrow=narrow,late=z["late"],faults=z["checked"],
                       missing=z["missing"],err=z["err"],ok=r.feasible,
                       kinds=z["counts"],rmax=r.r_max,budget=inst.recovery_window)
        return seen[key]
    calls=[]
    for i,elapsed,p,r in x["calls"]:
        result=replay(p,r)
        calls.append((i,elapsed,result))
    natural=list(seen.values())
    it=Counter(d["key"] for _,_,d in calls)
    checked=sum(d["faults"] for d in natural)
    dup_seconds=0.
    previous=set()
    for i,duration,row in calls[:-1]:
        if row["key"] in previous:
            dup_seconds+=duration
        previous.add(row["key"])
    n=x["n"]
    steps=[]
    for i,op,p,removed in x["steps"]:
        z=replay(p)
        mask=z["mask"]
        q=len(removed)
        eligible=list(p[0].keys())
        if len(eligible)!=n or len(set(removed))!=q or not set(removed)<=set(eligible):
            raise ValueError("Invalid action")
        k=mask.bit_count()
        hits=sum((mask>>int(j))&1 for j in removed)
        steps.append(dict(step=i,op=op,k=k,q=q,hits=hits,random_tasks=q*k/n,
                          random_any=1-math.comb(n-k,q)/math.comb(n,q),
                          state=z["key"],mask=mask,worst_mask=z["narrow"],late=z["late"],violations=z["faults"],
                          missing=z["missing"],removed=removed))
    first={}
    for i,duration,d in calls:
        first.setdefault(d["key"],i)
    stream=[dict(**d,multiplicity=it[d["key"]],iteration=first[d["key"]]) for d in natural]
    meta=dict(**common(iid,name,inst),iters=x["iters"],calls=len(calls),full_sec=sum(v for _,v,_ in calls),
              final_sec=calls[-1][1],elapsed=x["elapsed"],duplicate_sec=dup_seconds,
              n_unique=len(natural),extra_checks=len(seen)-len(natural),natural_faults=checked,
              replayed_faults=sum(d["faults"] for d in seen.values()),
              max_err=max(d["err"] for d in seen.values()),
              final_mask=calls[-1][2]["mask"],feasible=calls[-1][2]["ok"],
              overhead=x["overhead"])
    save(out,dict(meta=meta,stream=stream,steps=steps))


def main(mode):
    entries,refs=inputs()
    if mode=="final":
        tasks=[(i,p,n,[refs[i,n,r] for r in range(5)]) for i,p in entries.items()
               if i.startswith("val_") for n in ALGS]
        fn=final
    else:
        tasks=[(i,p,n,TEMP/(i+"_"+n+".pkl.gz")) for i,p in entries.items() for n in ALGS]
        if not all(t[-1].exists() for t in tasks):
            raise ValueError("Trace collection not complete")
        fn=profile
    start=time.time()
    with ProcessPoolExecutor(10 if mode=="final" else 16) as pool:
        for j,f in enumerate(as_completed([pool.submit(fn,t) for t in tasks]),1):
            f.result()
            if j%20==0 or j==len(tasks):
                print(mode,j,len(tasks),round(time.time()-start,2),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
