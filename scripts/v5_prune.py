"""R1 first, then R2 and matched long-budget reference. Development only."""
import gzip
import json
import multiprocessing as mp
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

from gcnalns.core.model import Solution
from gcnalns.data.links import get_factory
from gcnalns.utils.provenance import json_safe
from scripts.v5_phase import (FOLDER as PHASE_DIR, SOURCE, MODEL3, CFG, ALNS, PHASE, GCN, WORKERS,
    Audit, inputs, configuration, load_instance, make_scheduler, evaluate, components, deployment_key,
    _worker_init, load_json, write_manifest, file_hash, code_version, content_hash)
from scripts.v5_prune_core import ALNSR2, PhaseR2, prune, extra, PruneStats

OUT=PHASE_DIR.parent/"prune"
LONG="Long"
BASE=(ALNS,PHASE)
METHODS=(ALNS,ALNS+"+R1",ALNS+"+R2",PHASE,PHASE+"+R1",PHASE+"+R2")


def legacy(e,r,files):
    p=PHASE_DIR/"runs"/f"paired_{e['iid']}_{r}.json.gz"
    assert file_hash(p)==files[p.name]
    with gzip.open(p,"rt",encoding="utf8") as f:
        data=json.load(f)
    a,b=data["rows"]
    assert data["traces"][0]==data["traces"][1] and a["feasible"]==b["feasible"]
    for row,m in zip((a,b),BASE):
        assert row["method"]==m and row["rep"]==r and all(row[k]==v for k,v in e.items())
        assert content_hash(row["deployment"])==row["solution"]
    return a,b


def restore(d):
    return Solution(**{key:{int(k):v for k,v in d[key].items()} for key in ("placement","mode","order")},
                    meta=dict(d["meta"]))


def record(e,m,r,seed,inst,sol,final,stats,**kw):
    dep=dict(placement=sol.placement,mode=sol.mode,order=sol.order,meta=sol.meta)
    return dict(**e,method=m,rep=r,offset=seed,feasible=final["feasible"],cost=final["cost_total"],
        rmax=final["r_max"],extra=extra(sol),solution=content_hash(dep),deployment=dep,
        **components(inst,sol,final),**asdict(stats),**kw)


def post(e,r,old):
    m=old["method"]
    cfg=configuration(m)
    inst=load_instance(e["path"],cfg)
    s=make_scheduler(ALNS,cfg,seed=old["offset"])
    sol=restore(old["deployment"])
    assert sol.meta.get("found_feasible")==old["feasible"]
    assert extra(sol)==old["extra"]
    stats=PruneStats()
    t=time.perf_counter()
    factory=get_factory(inst,cfg)
    s._verification_cache={}
    s._order_sensitive_resources=any(not float(v).is_integer() for task in inst.workflow.tasks.values()
                                     for v in (task.resource,task.mem))
    check,cost=s._full_eval(inst,sol,factory)
    assert check.feasible==old["feasible"] and cost==old["cost"]
    pre=time.perf_counter()-t
    out=sol
    if check.feasible:
        out,cost=prune(s,inst,factory,sol,cost,stats)
    s._verification_cache=None
    t=time.perf_counter()
    final=evaluate(inst,out,cfg,ALNS,scheduler=s,rep=old["offset"])
    postcheck=time.perf_counter()-t
    assert final["feasible"]==old["feasible"] and final["cost_total"]==cost<=old["cost"]
    assert (cost<old["cost"])==bool(stats.deleted)
    assert extra(sol)-extra(out)==stats.deleted and set(sol.placement)==set(out.placement)
    for i,v in out.placement.items():
        before=sol.placement[i]
        assert v[0]==before[0] and v==[k for k in before if k in v]
        if v!=before:
            assert out.is_active(i)==(len(v)>1)
    row=record(e,m+"+R1",r,old["offset"],inst,out,final,stats,steps=old["steps"],
               seconds=old["seconds"]+stats.prune_s,precheck_s=pre,postcheck_s=postcheck,
               original=old["solution"])
    if not stats.deleted:
        assert row["solution"]==old["solution"]
    return row


def search(e,r,m):
    long=m==LONG
    cfg=configuration("long" if long else m)
    cfg["alns"].update(slack_gate=False,phase_gcn=m==PHASE)
    assert cfg.get("alns.verification_cache") and not cfg.get("alns.worst_node_removal")
    inst=load_instance(e["path"],cfg)
    seed=10001+r if long else r+(100 if e["group"]=="medium60" else 0)
    if long:
        assert e["group"]=="medium60"
        s=make_scheduler(ALNS,cfg,seed=seed)
    elif m==ALNS:
        s=ALNSR2(cfg,seed=seed)
    else:
        s=PhaseR2(cfg,seed=seed,model_path=str(MODEL3))
    assert (s.max_iter,s.restarts)==((10000,33) if long else (1000,2))
    a=Audit(s)
    destroy=s._destroy
    def watch(*args):
        if stop.value:
            raise InterruptedError()
        return destroy(*args)
    s._destroy=watch
    t=time.perf_counter()
    sol=s.schedule(inst)
    assert s._verification_cache is None
    final=evaluate(inst,sol,cfg,GCN if m==PHASE else ALNS,scheduler=s,rep=seed)
    sec=time.perf_counter()-t
    assert final["feasible"]==bool(a.costs) and (a.step==10000 if long else 900<=a.step<=1000)
    if a.costs:
        assert a.key==deployment_key(sol) and min(a.costs)==final["cost_total"]
    stats=PruneStats() if long else s.pruning
    if not long:
        assert len(a.records)==stats.triggers+stats.deleted
    first=a.records[0][0] if a.records else None
    assert s.phase_start==(first+1 if m==PHASE and first is not None and first<a.step else None)
    return record(e,m if long else m+"+R2",r,seed,inst,sol,final,stats,steps=a.step,
                  seconds=sec,first=first,confirmed=len(a.costs),restarts=a.restarts,
                  seed_alns=cfg.get("seeds.alns",2026)+seed)


def init(flag):
    global stop,files
    stop=flag
    files=load_json(PHASE_DIR/"complete_paired.json")["files"]
    _worker_init()


def path(e,r,m):
    return OUT/"runs"/f"{e['iid']}_{m}_{r}.json"


def worker(job):
    e,r,m=job
    if stop.value:
        return None
    try:
        assert file_hash(e["path"])==e["sha"]
        if m=="R1":
            rows=[post(e,r,row) for row in legacy(e,r,files)]
        else:
            rows=[search(e,r,m)]
        done={}
        for row in rows:
            p=path(e,r,row["method"])
            assert not p.exists()
            write_manifest(row,p)
            done[p.name]=file_hash(p)
        return done
    except BaseException:
        if not stop.value:
            stop.value=1
            write_manifest(dict(iid=e["iid"],rep=r,method=m,error=traceback.format_exc()),OUT/"STOP.json")
        return None


def spec(entries):
    old=load_json(PHASE_DIR/"complete_paired.json")["spec"]
    assert old["source"]==SOURCE and old["inputs"]==content_hash(entries)
    assert old["model"]==file_hash(MODEL3) and old["config"]==file_hash(CFG)
    assert old["script"]==file_hash("scripts/v5_phase.py")
    return dict(source=SOURCE,baseline=file_hash(PHASE_DIR/"complete_paired.json"),inputs=old["inputs"],
        model=old["model"],config=old["config"],script=file_hash(__file__),
        core=file_hash("scripts/v5_prune_core.py"),plan=file_hash(OUT/"PLAN_ZH.md"),workers=WORKERS)


def check(stage,frozen):
    result=load_json(OUT/f"complete_{stage}.json")
    assert result["spec"]==frozen and len(result["files"])==(300 if stage=="long" else 1950)
    for n,h in result["files"].items():
        assert file_hash(OUT/"runs"/n)==h
    return result


def main(stage):
    assert stage in ("R1","R2","long") and not (OUT/"STOP.json").exists()
    entries=inputs()
    frozen=spec(entries)
    dest=OUT/f"complete_{stage}.json"
    assert not dest.exists()
    (OUT/"runs").mkdir(exist_ok=True)
    (OUT/"runs"/".gitignore").write_text("*\n")
    if stage!="R1":
        check("R1",frozen)
    if stage=="long":
        check("R2",frozen)
    if stage=="R1":
        jobs=[(e,r,"R1") for e in entries for r in range(5)]
    else:
        # Longest historical duration first, to reduce idle time at the end.
        import csv
        with (PHASE_DIR/"runs.csv").open(encoding="utf8") as f:
            timing={(x["iid"],int(x["rep"]),x["method"]):float(x["seconds"]) for x in csv.DictReader(f)
                    if x["method"] in BASE}
        if stage=="long":
            jobs=[(e,r,LONG) for e in entries if e["group"]=="medium60" for r in range(5)]
            jobs.sort(key=lambda j:-sum(timing[j[0]["iid"],r,ALNS] for r in range(5)))
        else:
            jobs=[(e,r,m) for e in entries for r in range(5) for m in BASE]
            jobs.sort(key=lambda j:-timing[j[0]["iid"],j[1],j[2]])
    t=time.perf_counter()
    flag=mp.RawValue("i",0)
    completed={}
    with ProcessPoolExecutor(WORKERS,initializer=init,initargs=(flag,)) as pool:
        futures=[pool.submit(worker,job) for job in jobs]
        for i,f in enumerate(as_completed(futures),1):
            done=f.result()
            if done is None or flag.value:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError("STOP, see STOP.json")
            completed.update(done)
            if i==1 or i%25==0 or i==len(jobs):
                print(stage,i,"/",len(jobs),"jobs",len(completed),"runs",round(time.perf_counter()-t,1),"s",flush=True)
    assert not flag.value and code_version()["sha256"]==SOURCE
    assert len(completed)==(300 if stage=="long" else 1950)
    write_manifest(dict(spec=frozen,wall_s=time.perf_counter()-t,files=dict(sorted(completed.items()))),dest)
    check(stage,frozen)
    print(stage,"passed",len(completed),flush=True)


if __name__=="__main__":
    for stage in sys.argv[1:]:
        main(stage)
