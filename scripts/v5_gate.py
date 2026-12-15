"""Pre-registered slack gate. Reads only development files, never test outputs."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import random
import time
import traceback

from scripts.v5_run import (Audit, ROOT, PRIOR, PROTOCOL3, MODEL3, CFG, ALNS, GCN, V5, WORKERS,
    configuration, load_instance, make_scheduler, evaluate, components, deployment_key, _worker_init,
    load_json, write_manifest, file_hash, code_version, content_hash)

FOLDER=ROOT/"gate"
PLAN=FOLDER/"PLAN_ZH.md"
GATE="Gate"
METHODS=(ALNS,GCN,GATE)
SOURCE="339cf3943b61647a5d3bf3afced8e11e90551b7c3593110c1b14402ca53b651b"
STAGE={"small":"acceptance","medium60":"medium60"}


def inputs():
    assert code_version()["sha256"]==SOURCE
    entries=[]
    for group,stage in STAGE.items():
        info=load_json((PRIOR if group=="small" else ROOT/stage)/"inputs.json")
        assert content_hash(info["entries"])==info["inputs"]
        prior=load_json(ROOT/stage/"manifest.json")["spec"]
        assert prior["source"]==V5 and prior["model"]==file_hash(MODEL3) and prior["config"]==file_hash(CFG)
        folder=PROTOCOL3.parent/"train" if group=="small" else ROOT/stage/"instances"
        for e in info["entries"]:
            if e["group"]!=group:
                continue
            p=Path(e["path"]).resolve()
            assert p.parent==folder.resolve() and file_hash(p)==e["sha"]
            assert load_json(p)["meta"]["role"]=="train"
            if group=="small":
                assert e["hour"] in (90,72,107) and e["iid"].startswith("train_")
            entries.append(e)
    assert len(set(e["iid"] for e in entries))==195
    assert Counter(e["group"] for e in entries)=={"small":135,"medium60":60}
    return entries


def tasks(entries):
    todo=[(e,m,r) for e in entries for r in range(5) for m in METHODS]
    random.Random(50721).shuffle(todo)
    return todo


def solve(e,m,r):
    seed=r+(100 if e["group"]=="medium60" else 0)
    cfg=configuration(m)
    cfg["alns"]["slack_gate"]=m==GATE
    assert cfg.get("alns.verification_cache") and not cfg.get("alns.worst_node_removal")
    assert file_hash(e["path"])==e["sha"]
    inst=load_instance(e["path"],cfg)
    name=GCN if m==GATE else m
    solver=make_scheduler(name,cfg,seed=seed,model_path=str(MODEL3))
    assert (solver.max_iter,solver.restarts)==(1000,2) and inst.iid==e["iid"]
    audit=Audit(solver)
    destroy=solver._destroy
    roulette=solver._roulette
    counts=Counter()
    def wheel(names,weights):
        if "random" in names:
            counts["wheel"]+=1
            counts["offers"]+=int("low_gcn" in names)
        return roulette(names,weights)
    def watch(op,instance,cand,fac,hook):
        counts["low"]+=int(op=="low_gcn")
        counts["no_hook"]+=int(hook is None)
        if op=="low_gcn":
            assert hook is not None
        return destroy(op,instance,cand,fac,hook)
    solver._roulette=wheel
    solver._destroy=watch
    start=time.perf_counter()
    sol=solver.schedule(inst)
    assert solver._verification_cache is None
    result=evaluate(inst,sol,cfg,name,scheduler=solver,rep=seed)
    duration=time.perf_counter()-start
    assert counts["wheel"]==audit.step and 900<=audit.step<=1000
    want_off={ALNS:audit.step,GCN:0,GATE:solver.compressed_steps}[m]
    assert counts["no_hook"]==want_off and counts["offers"]==audit.step-want_off
    assert solver.gated_steps==(solver.compressed_steps if m==GATE else 0)
    assert result["feasible"]==bool(audit.costs)
    if audit.costs:
        assert min(audit.costs)==result["cost_total"] and audit.key==deployment_key(sol)
    dep=dict(placement=sol.placement,order=sol.order,mode=sol.mode,meta=sol.meta)
    return dict(**e,method=m,rep=r,offset=seed,steps=audit.step,seconds=duration,
                confirmed=len(audit.costs),feasible=result["feasible"],cost=result["cost_total"],
                extra=sum(len(ns)-1 for ns in sol.placement.values()),rmax=result["r_max"],
                compressed=solver.compressed_steps,off=solver.gated_steps,greedy_off=solver.greedy_suppressed,
                offers=counts["offers"],low=counts["low"],restarts=audit.restarts,off_restarts=solver.gated_restarts,
                hits=solver.verification_hits,misses=solver.verification_misses,**components(inst,sol,result),
                solution=content_hash(dep),deployment=dep)


def dest(e,m,r):
    return FOLDER/"runs"/f"{e['iid']}_{m}_{r}.json"


def worker(task):
    e,m,r=task
    p=dest(e,m,r)
    if not p.exists():
        write_manifest(solve(e,m,r),p)
    d=load_json(p)
    assert d["method"]==m and d["rep"]==r and all(d[k]==v for k,v in e.items())
    assert d["solution"]==content_hash(d["deployment"])
    return p.name,file_hash(p)


def main():
    entries=inputs()
    spec=dict(source=SOURCE,baseline=V5,model=file_hash(MODEL3),config=file_hash(CFG),
              inputs=content_hash(entries),plan=file_hash(PLAN),script=file_hash(__file__),
              helpers=[file_hash("scripts/v5_run.py"),file_hash("scripts/v4_cost_run.py")],
              cache=True,workers=WORKERS,methods=list(METHODS))
    f=FOLDER/"manifest.json"
    if not f.exists():
        write_manifest(dict(spec=spec,commit=code_version()["git_commit"]),f)
    assert load_json(f)["spec"]==spec
    (FOLDER/"runs").mkdir(exist_ok=True)
    (FOLDER/"runs"/".gitignore").write_text("*\n")
    files={}
    t=time.perf_counter()
    todo=tasks(entries)
    with ProcessPoolExecutor(WORKERS,initializer=_worker_init) as pool:
        fs={pool.submit(worker,task):task for task in todo}
        for f in as_completed(fs):
            if f.exception():
                traceback.print_exception(f.exception())
                print("FAILED",fs[f][0]["iid"],fs[f][1:],flush=True)
                continue
            k,digest=f.result()
            files[k]=digest
            if len(files)==1 or len(files)%25==0:
                print(len(files),"/",len(todo),round(time.perf_counter()-t,1),flush=True)
    assert len(files)==len(todo)==2925
    write_manifest(dict(spec=spec,files=dict(sorted(files.items())),wall_s=time.perf_counter()-t),
                   FOLDER/"complete.json")


if __name__=="__main__":
    main()
