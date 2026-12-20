"""Run from repository root with src, ., this directory, scale_diag_dev on PYTHONPATH."""
from extra import D, load, raw, solution, read, dep, parts, check, mp, json, rec, Path, time
from gcnalns.config import load_config, FROZEN_CONFIG_PATH, Config
from gcnalns.core.fault_set import build_fault_set
from gcnalns.core.protection import check_protection_policy
from gcnalns.core.schedule_eval import check_resource_feasibility, compute_schedule
from gcnalns.data.links import get_factory
from gcnalns.utils.provenance import file_hash
from scripts import verify_frozen as frozen
from unittest.mock import patch
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from copy import deepcopy
import csv, struct, sys, traceback

OUT = Path("results/verify_v11_dev")
DEV = Path("config/rc_alns_v11_dev.yaml")
V1 = load_config(FROZEN_CONFIG_PATH)


def cfg(stage, path=FROZEN_CONFIG_PATH):
    data = deepcopy(load_config(DEV).data)
    impl = data.pop("verifier_impl")
    data.pop("verifier_e1")
    check(data == V1.data and impl == "v1.1", "algorithm parameters")
    if not stage:
        return load_config(path)
    return Config(dict(load_config(path).data, verifier_impl=impl, verifier_e1=stage==2))


def same(a, b, *where):
    if isinstance(a, dict):
        check(list(a)==list(b), *where, "keys", list(a)[:4], list(b)[:4])
        for k in a:
            same(a[k], b[k], *where, k)
    elif isinstance(a, (list,tuple)):
        check(type(a)==type(b) and len(a)==len(b), *where, "sequence")
        for i,(x,y) in enumerate(zip(a,b)):
            same(x,y,*where,i)
    elif isinstance(a,float):
        check(isinstance(b,float) and struct.pack('!d',a)==struct.pack('!d',b), *where,a,b)
    else:
        check(type(a)==type(b) and a==b,*where,a,b)


def evaluate(inst, sol, config):
    fac=get_factory(inst,config)
    base=compute_schedule(inst,sol,fac,config)
    r=rec.verify(inst,sol,fac,config,base)
    checks=[base.feasible,check_resource_feasibility(inst,sol),
            check_protection_policy(inst,sol,None,int(config.get("alns.m_max",2))),
            base.cmax<=inst.deadline+1e-9,r.r_max<=r.r_eff+1e-9]
    return vars(r), parts(inst,sol,base,fac,config,r),checks,base


def verify_pair(inst,sol,ref,tag,samples=None):
    check(dep(sol)==ref["solution"],tag,"deployment",dep(sol),ref["solution"])
    a,prices,checks,base=evaluate(inst,sol,V1)
    for k,v in {**prices, "cost":prices["total"], **{k:a[k] for k in
                     ("r_max","c_base","r_eff","feasible")}}.items():
        if k in ref:
            x=ref[k]
            if isinstance(x,str):
                x=(x=="True") if k=="feasible" else float(x)
            same(x,v,tag,"archive",k)
    if samples is not None:
        faults=build_fault_set(inst,sol,base)
        check(len(samples)==len(faults)==ref["faults"],tag,"count")
        for f,s in zip(faults,samples):
            same(s[1:8],[f.kind,f.i,f.j,f.k,f.l,a["per_fault_cmax"][f.label()],
                         a["per_fault"][f.label()]],tag,f.label())
    b,costs,flags,new=evaluate(inst,sol,cfg(1))
    same(a,b,tag,"verify")
    same(prices,costs,tag,"cost")
    same(checks,flags,tag,"conditions")
    same(vars(base),vars(new),tag,"base")
    return dict(iid=inst.iid,solution=ref["solution"],scenarios=a["n_faults"],
                feasible=a["feasible"],cost=prices["total"],equal=True)


def e_jobs():
    jobs=[]
    for e in read(D/"panel.csv"):
        calls=json.loads((D/"measured"/(e["iid"]+".json")).read_bytes())["calls"]
        data=raw(e)
        samples=defaultdict(list)
        for s in data["samples"]:
            samples[s[0]].append(s)
        for d in data["deploy"]:
            seq=d[0]
            jobs.append((e,d,calls[seq],samples.pop(seq)))
        check(not samples,e["iid"])
    check(len(jobs)==3458,"coverage")
    return sorted(jobs,key=lambda x:-x[2]["cpu_ns"])


def one_e(job):
    e,d,ref,samples=job
    return [dict(seq=d[0],scale=e["scale"],**verify_pair(load(e),solution(d),ref,
                 (e["iid"],d[0]),samples))]


def one_frozen(job):
    stage,old=job
    def config(path):
        return cfg(stage,path) if path in (frozen.MAIN,frozen.variant("no_cache")) else load_config(path)
    with patch.object(frozen,"load_config",config):
        return [frozen.verify(old)]


def run(name,worker,jobs,expected):
    path=OUT/(name+".csv")
    t=time.monotonic()
    results=[]
    print(name,len(jobs),"jobs",flush=True)
    try:
        with path.open("x",encoding="utf8",newline="") as f,mp.Pool(26) as pool:
            for block in pool.imap_unordered(worker,jobs):
                if not results:
                    w=csv.DictWriter(f,fieldnames=list(block[0]),lineterminator="\n")
                    w.writeheader()
                w.writerows(block)
                f.flush()
                if not results or (len(results)+len(block))//100>len(results)//100:
                    print(name,len(results)+len(block),round(time.monotonic()-t),flush=True)
                results.extend(block)
        check(len(results)==expected,name,len(results))
        print("PASS",name,len(results),round(time.monotonic()-t),file_hash(path),flush=True)
        return results
    except BaseException:
        (OUT/("STOP_"+name+".txt")).write_bytes(traceback.format_exc().encode())
        raise


if __name__=="__main__":
    for action in sys.argv[1:]:
        if action=="archive":
            run("archive",one_e,e_jobs(),3458)
        else:
            stage=int(action)
            frozen.check_configs()
            cases,_=frozen.panel()
            rows=run("frozen"+action,one_frozen,[(stage,x) for x in cases],975)
            check(sum(bool(x["B"]) for x in rows)==195,"pairs")
