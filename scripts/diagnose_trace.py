"""Read only v3 learning records. Instrument existing solver calls without altering decisions."""
import gzip
import time
import pickle
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path

from gcnalns.config import load_config
from gcnalns.algorithms.alns import solver
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.experiments.runner import make_scheduler,_worker_init
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import content_hash,file_hash,code_version
from scripts.real_protocol3 import V3,PROTOCOL3,SOURCE,MODEL3,ROOT

OUT=ROOT/"redesign"
TEMP=OUT/"work"
VAL=V3/"validation"
CFG=V3/"fixed.yaml"
ALGS=("ALNS","GCN-ALNS")
WORKERS=16


def inputs():
    lock=load_json(V3/"freeze.json")
    doc=load_json(PROTOCOL3)
    h=doc.pop("sha256")
    if (content_hash(doc)!=h or lock["protocol_sha256"]!=h or code_version()["sha256"]!=SOURCE or
          file_hash(MODEL3)!=lock["model_sha256"] or file_hash(CFG)!=lock["selected_config_sha256"]):
        raise ValueError("Frozen inputs changed")
    refs=VAL/"raw_json/reference.json"
    if file_hash(refs)!=load_json(V3/"reference.json")["validation_sha256"]:
        raise ValueError("Reference changed")
    rows=load_json(refs)
    refs={(r["iid"],r["algorithm"],r["rep"]):r for r in rows}
    if len(refs)!=1350 or any(r["evaluation_split"]!="val" or r["code_sha256"]!=SOURCE for r in rows):
        raise ValueError("Unexpected validation sample")
    entries={}
    for role in ("train","val"):
        for r in doc["splits"][role]:
            iid=r["iid"]
            if role=="train" and ("_r0_" not in iid or "_draw" in iid):
                continue
            p=(PROTOCOL3.parent/r["path"]).resolve()
            if (not p.is_relative_to((PROTOCOL3.parent/role).resolve()) or not iid.startswith(role+"_")
                    or file_hash(p)!=r["sha256"]):
                raise ValueError("Outside learning split")
            entries[iid]=p
    if len(entries)!=180:
        raise ValueError("Unexpected diagnostic subset")
    return entries,refs


def ident(sol):
    return tuple((i,tuple(sol.placement[i]),bool(sol.is_active(i))) for i in sorted(sol.placement))


def pack(sol):
    return (dict(sol.placement),dict(sol.mode))


def capture(args):
    iid,path,name,ref=args
    target=TEMP/(iid+"_"+name+".pkl.gz")
    if target.exists():
        return
    cfg=load_config(CFG)
    inst=load_instance(path,cfg)
    factory=get_factory(inst,cfg)
    sched=make_scheduler(name,cfg,seed=0,model_path=str(MODEL3))
    original=solver.verify
    ops=dict(solver.DESTROY_OPS)
    calls=[]
    steps=[]
    overhead=0.
    idx=0
    def measure(*a,**kw):
        nonlocal overhead
        t=time.perf_counter()
        result=original(*a,**kw)
        after=time.perf_counter()
        calls.append((idx,after-t,pack(a[1]),result))
        overhead+=time.perf_counter()-after
        return result
    def wrap(label,op):
        def run(inst,sol,*rest):
            nonlocal idx,overhead
            idx+=1
            if (idx-1)%25:
                return op(inst,sol,*rest)
            t=time.perf_counter()
            before=pack(sol)
            overhead+=time.perf_counter()-t
            removed=op(inst,sol,*rest)
            steps.append((idx,label,before,list(removed)))
            return removed
        return run
    try:
        solver.verify=measure
        solver.DESTROY_OPS.update({k:wrap(k,v) for k,v in ops.items()})
        sol=sched.schedule(inst)
    finally:
        solver.verify=original
        solver.DESTROY_OPS.update(ops)
    start=time.perf_counter()
    base=compute_schedule(inst,sol,factory,cfg)
    result=measure(inst,sol,factory,cfg,base,ablation=sched.ablation)
    elapsed=sched.runtime+time.perf_counter()-start-overhead
    if ref:
        s=VAL/ref["solution_path"]
        if file_hash(s)!=ref["solution_sha256"]:
            raise ValueError("Changed reference")
        saved=load_json(s)
        if ({str(k):v for k,v in sol.placement.items()}!=saved["placement"] or result.feasible!=ref["feasible"]
                or abs(result.r_max-ref["r_max"])>1e-9 or abs(result.c_base-ref["c_base"])>1e-9):
            raise ValueError("Instrumentation changed reference result "+iid+name)
    data=dict(iid=iid,algo=name,n=inst.workflow.num_tasks,iters=idx,elapsed=elapsed,
              overhead=overhead,calls=calls,steps=steps)
    with gzip.open(target.with_suffix(".tmp"),"wb",compresslevel=1) as f:
        pickle.dump(data,f,protocol=5)
    target.with_suffix(".tmp").replace(target)
    return (len(calls),len(steps),round(elapsed,1))


def main():
    entries,refs=inputs()
    TEMP.mkdir(exist_ok=True)
    (TEMP/".gitignore").write_text("*\n")
    tasks=[(i,p,n,refs.get((i,n,0))) for i,p in entries.items() for n in ALGS]
    t=time.perf_counter()
    with ProcessPoolExecutor(WORKERS,initializer=_worker_init) as pool:
        futures=[pool.submit(capture,x) for x in tasks]
        for j,f in enumerate(as_completed(futures),1):
            r=f.result()
            if j%10==0 or j==1:
                print(j,len(tasks),r,round(time.perf_counter()-t),flush=True)


if __name__=="__main__":
    main()
