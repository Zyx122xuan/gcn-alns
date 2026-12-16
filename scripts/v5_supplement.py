"""Additional entry ablations and real-medium paired development runs, no training."""
import csv
import gzip
import json
import multiprocessing as mp
import random
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from unittest.mock import patch

from gcnalns.algorithms.alns import operators
from gcnalns.algorithms.alns.solver import deployment_key
from scripts import v5_entries as prior
from scripts.v5_entries import (BASE, SOURCE, OUT as OLD, ORIGINAL, PRUNE, CFG, MODEL3, ALNS, GCN,
    WORKERS, Audit, Prefix, make_scheduler, load_instance, load_json, write_manifest, file_hash,
    content_hash, result, read_baseline, get_r1, equal, FIELDS, _worker_init, code_version, configuration)

OUT=OLD.parent/"supplement"
REAL=OUT/"real_medium"
L,S,P3="P2+L","P2+S","P3"
ARMS=(L,S,P3)
LOW="low_gcn"


def scheduler(method,seed):
    assert method in (BASE,"P2",*ARMS)
    cfg=configuration(method)
    # P2 excludes both operators. P3 enables both. The two controls below
    # independently combine the existing roulette and restart switches.
    entry="P2" if method in ("P2",L) else P3
    cfg["alns"].update(phase_gcn=method!=BASE,phase_entry=entry,slack_gate=False,r1=True)
    s=make_scheduler(ALNS if method==BASE else GCN,cfg,seed=seed,model_path=str(MODEL3))
    if method in (L,S):
        s.ablation=dict(s.ablation,gcn_destroy=method==L)
    assert s.r1_enabled and cfg.get("alns.verification_cache") and cfg["insert_cost"]["w6"]==.25
    assert (s.max_iter,s.restarts)==(1000,2)
    assert s.ablation.get("gcn_mode",True) and s.phase_gcn==(method!=BASE)
    if method!=BASE:
        assert s.ablation.get("gcn_destroy",True)==(method in (L,P3))
        assert (s.phase_entry=="P3")==(method in (S,P3))
    return s,cfg


class Observation:
    """Read the actual outcome after a round. Include the terminal round and last update."""
    def __init__(self,s,a,method):
        self.s,self.a,self.method=s,a,method
        self.counts=Counter()
        self.frame=None
        self.last=None
        self.weights=None
        self.restart_insert=operators.repair_insert
        self.roll=s._roulette
        self.destroy=s._destroy
        s._roulette=self.wheel
        s._destroy=self.mark

    def finish_round(self):
        if self.last==LOW:
            state=self.frame.f_locals
            assert state["d_name"]==LOW
            reward=state["outcome"]
            if reward==self.s.scores["best"]:
                self.counts["best"]+=1
            elif reward==self.s.scores["better"]:
                self.counts["better"]+=1
            else:
                assert reward in (0.,self.s.scores["accepted"])
                self.counts["other"]+=1

    def wheel(self,names,weights):
        if stop.value:
            raise InterruptedError()
        if "random" not in names:
            return self.roll(names,weights)
        frame=sys._getframe(1)
        if self.frame is None:
            assert frame.f_code.co_name=="_search"
            self.frame=frame
            self.weights=weights
        assert frame is self.frame and weights is self.weights
        self.finish_round()
        offered=LOW in names
        assert offered==(self.method in (L,P3) and bool(self.a.records))
        self.counts["available"]+=int(offered)
        self.last=self.roll(names,weights)
        self.counts["selected"]+=int(self.last==LOW)
        return self.last

    def mark(self,op,instance,cand,fac,hook):
        assert op==self.last and (hook is not None)==(self.method!=BASE and bool(self.a.records))
        self.counts["guided"]+=int(hook is not None)
        return self.destroy(op,instance,cand,fac,hook)

    def restart(self,instance,cand,removed,repairer,m_max):
        active=self.method in (S,P3) and self.s.phase_start is not None
        assert (repairer.gcn_score is not None)==active
        self.counts["guided_restarts"]+=int(active)
        self.counts["restart_calls"]+=1
        return self.restart_insert(instance,cand,removed,repairer,m_max)

    def finish(self):
        self.finish_round()
        self.frame=None
        c=self.counts
        assert c["restart_calls"]==self.a.restarts
        assert c["selected"]==c["best"]+c["better"]+c["other"]
        assert c["selected"]<=c["available"] and c["guided"]==self.s.guided_steps
        assert (LOW in self.weights)==bool(c["available"])
        return dict(final_weight=self.weights.get(LOW),**{k:c[k] for k in
            ("available","selected","best","better","guided_restarts","guided")})


def solve(e,r,m,ref=None):
    assert file_hash(e["path"])==e["sha"]
    seed={"small":0,"medium60":100,"real_medium":4000000}[e["group"]]+r
    s,cfg=scheduler(m,seed)
    inst=load_instance(e["path"],cfg)
    assert inst.iid==e["iid"]
    a=Audit(s)
    prefix=Prefix(s,a,ref)
    obs=Observation(s,a,m)
    search=s._search
    def before_post(instance):
        out=search(instance)
        prefix.finish()
        assert bool(a.costs)==out.meta["found_feasible"]
        if a.costs:
            assert deployment_key(out)==a.key
        return out
    s._search=before_post
    with patch.object(operators,"repair_insert",obs.restart):
        start=time.perf_counter()
        sol=s.schedule(inst)
        assert s._verification_cache is None
        stats=obs.finish()
        final=result(e,r,m,seed,inst,sol,s,cfg,a.step)
        sec=time.perf_counter()-start
    first=a.records[0][0] if a.records else None
    activation=first+1 if m!=BASE and first is not None and first<a.step else None
    assert s.phase_start==activation and s.guided_steps==(a.step-first if activation else 0)
    assert 900<=a.step<=1000 and final["feasible"]==bool(a.costs)
    if a.costs:
        assert final["cost"]==min(a.costs) and deployment_key(sol)==a.key
    if ref is not None:
        assert ref==prefix.rows
    rec=dict(**e,rep=r,method=m,offset=seed,seed_alns=cfg.get("seeds.alns",2026)+seed,seconds=sec,
        audit_s=prefix.seconds,checks=len(prefix.rows),prefix=content_hash(prefix.rows),first=first,
        activation=activation,restarts=a.restarts,prune_s=s.r1_stats.seconds,
        attempts=s.r1_stats.attempts,deleted=s.r1_stats.deleted,**stats,**final)
    return rec,prefix.rows


def init(flag):
    global stop,files,pruned
    stop=flag
    files=load_json(ORIGINAL/"complete_paired.json")["files"]
    pruned=load_json(PRUNE/"complete_R1.json")["files"]
    _worker_init()


def paired(a,b):
    assert all(a[k]==b[k] for k in ("iid","rep","offset","feasible","first"))
    if not b["activation"]:
        assert a["solution"]==b["solution"]


def target(stage,e,r,m):
    return OUT/"runs"/f"{stage}_{e['iid']}_{r}_{m}.json.gz"


def worker(job):
    if stop.value:
        return None
    stage,e,r,m=job
    try:
        if stage=="factor":
            a,old,ref=read_baseline(e,r,files)
            row,_=solve(e,r,m,ref)
            assert row["feasible"]==a["feasible"] and row["first"]==a["first"]
            if m==P3:
                equal(get_r1(e,r,P3,pruned),row,FIELDS)
                equal(old,row,["first","activation","guided","restarts","offset"])
            if not row["activation"]:
                assert a["solution"]==row["solution"]
            pack=dict(rows=[row])
        else:
            a,ref=solve(e,r,BASE)
            row,_=solve(e,r,P3,ref)
            paired(a,row)
            pack=dict(rows=[a,row],trace=ref)
        p=target(stage,e,r,m)
        assert not p.exists()
        with gzip.open(p,"wt",encoding="utf8",compresslevel=1) as f:
            json.dump(prior.json_safe(pack),f,allow_nan=False,separators=(",",":"))
        return p.name,file_hash(p),len(ref)
    except BaseException:
        if not stop.value:
            stop.value=1
            write_manifest(dict(iid=e["iid"],stage=stage,rep=r,method=m,reason=traceback.format_exc()),
                           OUT/"STOP.json")
        return None


def design(stage):
    assert __debug__ and code_version()["sha256"]==SOURCE
    if stage=="factor":
        entries=prior.inputs()
        original=prior.spec(entries)
        for key in ("regression","split"):
            assert load_json(OLD/f"complete_{key}.json")["spec"]==original
        info=dict(baseline=file_hash(OLD/"runs.csv"),split=file_hash(OLD/"complete_split.json"),
                  paired=original["baseline"],pruned=original["r1"])
    else:
        assert stage=="medium"
        data=load_json(REAL/"inputs.json")
        entries=data["entries"]
        assert len(entries)==135 and content_hash(entries)==data["inputs"]
        assert data["source"]==SOURCE and data["config"]==file_hash(CFG)
        assert data["generator"]==file_hash("scripts/v5_real_medium.py")
        for e in entries:
            f=Path(e["path"]).resolve()
            assert f.parent==(REAL/"instances").resolve() and file_hash(f)==e["sha"]
            assert e["group"]=="real_medium" and load_json(f)["meta"]["role"]=="train"
        info=dict(build=file_hash(REAL/"inputs.json"),ccr=file_hash(REAL/"CCR.csv"))
    return entries,dict(**info,source=SOURCE,config=file_hash(CFG),model=file_hash(MODEL3),
                        plan=file_hash(OUT/"PLAN_ZH.md"),inputs=content_hash(entries),
                        script=file_hash(__file__),helpers=[file_hash("scripts/"+n+".py")
                            for n in ("v5_entries","v5_phase","v5_run","v4_cost_run")],workers=WORKERS)


def verify(stage,meta):
    done=load_json(OUT/f"complete_{stage}.json")
    assert done["spec"]==meta and len(done["files"])==(2925 if stage=="factor" else 675)
    if stage=="factor":
        assert done["checks"]==3*195384
    for name,h in done["files"].items():
        assert file_hash(OUT/"runs"/name)==h
    return done


def main(stage):
    assert not (OUT/"STOP.json").exists()
    entries,meta=design(stage)
    if stage=="medium":
        verify("factor",design("factor")[1])
    dest=OUT/f"complete_{stage}.json"
    assert not dest.exists()
    (OUT/"runs").mkdir(exist_ok=True)
    (OUT/"runs"/".gitignore").write_text("*\n")
    if stage=="factor":
        jobs=[(stage,e,r,m) for e in entries for r in range(5) for m in ARMS]
        with (OLD/"runs.csv").open(encoding="utf8") as f:
            times={(x["iid"],int(x["rep"])):float(x["seconds"]) for x in csv.DictReader(f) if x["method"]==P3}
        jobs.sort(key=lambda j:-times[j[1]["iid"],j[2]])
    else:
        jobs=[(stage,e,r,"paired") for e in entries for r in range(5)]
        random.Random(20261216).shuffle(jobs)
    t=time.perf_counter()
    flag=mp.RawValue("i",0)
    records={}
    checks=0
    with ProcessPoolExecutor(WORKERS,initializer=init,initargs=(flag,)) as pool:
        futures=[pool.submit(worker,j) for j in jobs]
        for f in as_completed(futures):
            item=f.result()
            if item is None or flag.value:
                for other in futures:
                    other.cancel()
                raise RuntimeError("Stopped. See STOP.json")
            name,h,n=item
            records[name]=h
            checks+=n
            if len(records)==1 or len(records)%25==0:
                print(stage,len(records),"/",len(jobs),checks,"checks",round(time.perf_counter()-t,1),"s",flush=True)
    assert len(records)==len(jobs) and code_version()["sha256"]==SOURCE and not flag.value
    write_manifest(dict(spec=meta,files=dict(sorted(records.items())),checks=checks,wall_s=time.perf_counter()-t),dest)
    verify(stage,meta)
    print(stage,"verified",len(records),checks,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
