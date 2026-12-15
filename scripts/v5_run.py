"""v5 paired runs, independently observing every exact candidate evaluation."""
import argparse
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from pathlib import Path

from scripts.v4_cost_inputs import ROOT as PRIOR, CFG, MODEL3, PROTOCOL3, SOURCE
from scripts.v4_cost_run import configuration, components, _worker_init
from gcnalns.utils.provenance import file_hash, content_hash, code_version, write_manifest
from gcnalns.utils.io import load_json
from gcnalns.data.instance_builder import load_instance
from gcnalns.experiments.runner import make_scheduler
from gcnalns.eval.metrics import evaluate
from gcnalns.algorithms.alns.solver import deployment_key

ROOT = PRIOR.parents[1]/"v5"
V5 = "8b6c7eb131b64e4132a5dc72be7215d9adb5da4ce0fd29e5646e64d2c570eab9"
ALNS, GCN = METHODS = ("ALNS","GCN-ALNS")
WORKERS = 28


def entries(stage):
    info=load_json(PRIOR/"inputs.json")
    assert info["source"]==SOURCE and code_version()["sha256"]==V5
    assert info["config"]==file_hash(CFG) and info["model"]==file_hash(MODEL3)
    assert content_hash(info["entries"])==info["inputs"]
    if stage=="acceptance":
        rows=[e for e in info["entries"] if e["group"] in ("small","validation")]
        assert Counter(e["group"] for e in rows)=={"small":135,"validation":135}
    else:
        assert stage=="medium60"
        added=load_json(ROOT/stage/"inputs.json")
        rows=added["entries"]
        assert len(rows)==60 and content_hash(rows)==added["inputs"]
    assert len(set(e["iid"] for e in rows))==len(rows)
    for e in rows:
        folder={"small":PROTOCOL3.parent/"train","validation":PROTOCOL3.parent/"val",
                "medium60":ROOT/"medium60"/"instances"}[e["group"]]
        path=Path(e["path"]).resolve()
        assert path.parent==folder.resolve() and file_hash(path)==e["sha"]
    return rows


class Audit:
    def __init__(self,solver):
        self.step=0
        self.costs=[]
        self.records=[]
        self.key=None
        self.restarts=0
        destroy,full,kick=solver._destroy,solver._full_eval,solver._restart_solution
        def mark(*a,**kw):
            self.step+=1
            return destroy(*a,**kw)
        def restart(*a,**kw):
            self.restarts+=1
            return kick(*a,**kw)
        def observe(instance,sol,factory):
            res,c=full(instance,sol,factory)
            if res.feasible:
                if not self.records or c<self.records[-1][1]:
                    self.key=deployment_key(sol)
                    self.records.append([self.step,c])
                self.costs.append(c)
            return res,c
        solver._destroy,solver._full_eval,solver._restart_solution=mark,observe,restart


def execute(e,m,r,observer=None):
    assert file_hash(e["path"])==e["sha"] and m in METHODS
    cfg=configuration(m)
    assert cfg.get("alns.verification_cache") and not cfg.get("alns.worst_node_removal")
    inst=load_instance(e["path"],cfg)
    solver=make_scheduler(m,cfg,seed=r,model_path=str(MODEL3))
    assert inst.iid==e["iid"] and (solver.max_iter,solver.restarts)==(1000,2)
    audit=Audit(solver)
    if observer:
        observer(solver,audit,inst)
    start=time.perf_counter()
    sol=solver.schedule(inst)
    assert solver._verification_cache is None
    final=evaluate(inst,sol,cfg,m,scheduler=solver,rep=r)
    seconds=time.perf_counter()-start
    assert 900<=audit.step<=1000
    assert len(audit.costs)<=solver.verification_hits+solver.verification_misses
    assert bool(audit.costs)==bool(final["found_feasible"])
    if audit.costs:
        assert final["feasible"] and final["cost_total"]==min(audit.costs)
        assert deployment_key(sol)==audit.key
    data=dict(placement=sol.placement,mode=sol.mode,order=sol.order,meta=sol.meta)
    return dict(**e,method=m,rep=r,steps=audit.step,kicks=audit.restarts,
        seconds=seconds,feasible=final["feasible"],cost=final["cost_total"],rmax=final["r_max"],
        search_min=min(audit.costs,default=None),confirmed=len(audit.costs),
        first=audit.records[0][0] if audit.records else None,record_count=len(audit.records),
        hits=solver.verification_hits,misses=solver.verification_misses,
        extra=sum(len(ns)-1 for ns in sol.placement.values()),**components(inst,sol,final),
        solution=content_hash(data),deployment=data,records=audit.records)


def run_one(task):
    stage,e,m,r=task
    f=ROOT/stage/"runs"/f"{e['iid']}_{m}_{r}.json"
    if not f.exists():
        write_manifest(execute(e,m,r),f)
    row=load_json(f)
    assert row["rep"]==r and row["method"]==m and all(row[k]==v for k,v in e.items())
    assert row["solution"]==content_hash(row["deployment"])
    return f.name,file_hash(f)


def jobs(stage,rows):
    tasks=[(stage,e,m,r) for e in rows for m in METHODS for r in range(5)]
    random.Random(50721).shuffle(tasks)
    return tasks


def main(stage):
    rows=entries(stage)
    folder=ROOT/stage
    (folder/"runs").mkdir(exist_ok=True,parents=True)
    (folder/"runs"/".gitignore").write_text("*\n")
    spec=dict(source=V5,inputs=content_hash(rows),model=file_hash(MODEL3),config=file_hash(CFG),
              script=file_hash(__file__),helpers=file_hash("scripts/v4_cost_run.py"),
              workers=WORKERS,stage=stage,cache=True,iterations=1000,reps=list(range(5)))
    manifest=folder/"manifest.json"
    if manifest.exists():
        assert load_json(manifest)["spec"]==spec
    else:
        write_manifest(dict(spec=spec,commit=code_version()["git_commit"]),manifest)
    tasks=jobs(stage,rows)
    files={}
    t=time.perf_counter()
    with ProcessPoolExecutor(WORKERS,initializer=_worker_init) as pool:
        fs={pool.submit(run_one,task):task for task in tasks}
        for f in as_completed(fs):
            if f.exception():
                import traceback
                traceback.print_exception(f.exception())
                print("FAILED",fs[f][1]["iid"],fs[f][2:],flush=True)
                continue
            key,sha=f.result()
            files[key]=sha
            if len(files)==1 or len(files)%25==0:
                print(len(files),"/",len(tasks),round(time.perf_counter()-t,1),flush=True)
    assert len(files)==len(tasks)
    write_manifest(dict(spec=spec,wall_s=time.perf_counter()-t,files=dict(sorted(files.items()))),folder/"complete.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["acceptance","medium60"])
    main(parser.parse_args().stage)
