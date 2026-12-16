"""Run the preregistered no-R1 regression before either restricted entry arm."""
import csv
import gzip
import json
import multiprocessing as mp
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from gcnalns.utils.provenance import json_safe
from scripts.v5_phase import (FOLDER as ORIGINAL, ROOT, SOURCE as HISTORICAL, PRIOR, PROTOCOL3,
    WORKERS, ALNS, PHASE, GCN, MODEL3, CFG, Audit, Prefix, configuration, make_scheduler,
    load_instance, content_hash, file_hash, code_version, evaluate, components, deployment_key,
    load_json, write_manifest, _worker_init)
from scripts.v5_prune import OUT as PRUNE, path as previous_path

OUT=ROOT/"entries"
SOURCE="60160a00fb3e3799c5e8a01bb2ba9537d8278a774bf8d991f13e00fbd6afd297"
BASE="ALNS+R1"
METHODS=(BASE,"P1","P2","P3")
STAGES={"regression":("ALNS","P3"),"split":("P1","P2")}
PARTS=["primary","backup","comm","reserve","recovery"]
FIELDS=["solution","feasible","cost","rmax","steps","extra",*PARTS]


def inputs():
    assert __debug__ and code_version()["sha256"]==SOURCE
    entries=[]
    for group,root,folder in [("small",PRIOR,PROTOCOL3.parent/"train"),
                               ("medium60",ROOT/"medium60",ROOT/"medium60"/"instances")]:
        info=load_json(root/"inputs.json")
        assert content_hash(info["entries"])==info["inputs"]
        for e in info["entries"]:
            if e["group"]!=group:
                continue
            p=Path(e["path"]).resolve()
            assert p.parent==folder.resolve() and file_hash(p)==e["sha"]
            assert load_json(p)["meta"]["role"]=="train"
            if group=="small":
                assert e["hour"] in (90,72,107) and e["iid"].startswith("train_")
            entries.append(e)
    assert Counter(x["group"] for x in entries)=={"small":135,"medium60":60}
    assert len({e["iid"] for e in entries})==195
    return entries


def spec(entries):
    old=load_json(ORIGINAL/"complete_paired.json")["spec"]
    r1=load_json(PRUNE/"complete_R1.json")["spec"]
    assert old["source"]==r1["source"]==HISTORICAL
    assert old["model"]==r1["model"]==file_hash(MODEL3)
    assert old["config"]==r1["config"]==file_hash(CFG)
    assert old["inputs"]==r1["inputs"]==content_hash(entries)
    assert old["script"]==file_hash("scripts/v5_phase.py")
    assert r1["baseline"]==file_hash(ORIGINAL/"complete_paired.json")
    return dict(source=SOURCE,previous=HISTORICAL,inputs=old["inputs"],model=old["model"],
        config=old["config"],baseline=r1["baseline"],r1=file_hash(PRUNE/"complete_R1.json"),
        references=file_hash(PRUNE/"references.csv"),script=file_hash(__file__),
        helpers=[file_hash("scripts/"+k+".py") for k in ("v5_phase","v5_prune","v5_run","v4_cost_run")],
        plan=file_hash(OUT/"PLAN_ZH.md"),workers=WORKERS)


def dest(e,m,r):
    return OUT/"runs"/f"{e['iid']}_{m}_{r}.json"


def get_r1(e,r,m,manifest):
    f=previous_path(e,r,(ALNS if m==ALNS else PHASE)+"+R1")
    assert file_hash(f)==manifest[f.name]
    x=load_json(f)
    assert x["solution"]==content_hash(x["deployment"]) and x["rep"]==r and x["iid"]==e["iid"]
    return x


def result(e,r,method,seed,inst,sol,s,cfg,steps):
    final=evaluate(inst,sol,cfg,ALNS if method==ALNS else GCN,scheduler=s,rep=seed)
    dep=dict(placement=sol.placement,mode=sol.mode,order=sol.order,meta=sol.meta)
    return dict(steps=steps,feasible=final["feasible"],cost=final["cost_total"],rmax=final["r_max"],
                extra=sum(len(v)-1 for v in sol.placement.values()),solution=content_hash(dep),
                deployment=dep,**components(inst,sol,final))


def equal(expected,actual,fields):
    for k in fields:
        assert expected[k]==json_safe(actual[k]),(k,expected[k],actual[k])


def read_baseline(e,r,files):
    p=ORIGINAL/"runs"/f"paired_{e['iid']}_{r}.json.gz"
    assert file_hash(p)==files[p.name]
    with gzip.open(p,"rt",encoding="utf8") as f:
        d=json.load(f)
    a,b=d["rows"]
    assert d["traces"][0]==d["traces"][1] and a["feasible"]==b["feasible"]
    for row,m in zip((a,b),(ALNS,PHASE)):
        assert row["method"]==m and row["rep"]==r and all(row[k]==v for k,v in e.items())
        assert content_hash(row["deployment"])==row["solution"]
    return a,b,d["traces"][0]


def run(e,r,m):
    a0,p0,ref=read_baseline(e,r,originals)
    old=a0 if m==ALNS else p0
    replay=m in STAGES["regression"]
    assert file_hash(e["path"])==e["sha"]
    seed=r+(100 if e["group"]=="medium60" else 0)
    cfg=configuration(m)
    cfg["alns"].update(slack_gate=False,phase_gcn=m!=ALNS,phase_entry="P3" if m==ALNS else m)
    if replay:
        cfg["alns"]["r1"]=False
    assert cfg.get("alns.verification_cache") and cfg["insert_cost"]["w6"]==.25
    inst=load_instance(e["path"],cfg)
    s=make_scheduler(GCN if m!=ALNS else ALNS,cfg,seed=seed,model_path=str(MODEL3))
    assert s.r1_enabled== (not replay) and (s.max_iter,s.restarts)==(1000,2)
    assert s.ablation.get("gcn_destroy",True)==replay
    assert s.ablation.get("gcn_mode",True)==(m!="P1")
    audit=Audit(s)
    prefix=Prefix(s,audit,ref)
    roulette,destroy,search=s._roulette,s._destroy,s._search
    raw={}
    counts=Counter()
    def wheel(names,weights):
        if stop.value:
            raise InterruptedError()
        if "random" in names:
            offered=("low_gcn" in names)
            assert offered==(m=="P3" and bool(audit.records))
            counts["offers"]+=int(offered)
        return roulette(names,weights)
    def mark(op,instance,cand,fac,hook):
        use=m!=ALNS and bool(audit.records)
        assert (hook is not None)==use
        counts["guided"]+=int(use)
        return destroy(op,instance,cand,fac,hook)
    def boundary(instance):
        sol=search(instance)
        prefix.finish()
        assert sol.meta["found_feasible"]==bool(audit.costs)==a0["feasible"]
        if audit.costs:
            assert audit.key==deployment_key(sol)
        raw.update(sol=sol,minimum=min(audit.costs,default=None),
                   hits=s.verification_hits,misses=s.verification_misses,confirmed=len(audit.costs))
        return sol
    s._roulette,s._destroy,s._search=wheel,mark,boundary
    start=time.perf_counter()
    sol=s.schedule(inst)
    assert s._verification_cache is None
    final=result(e,r,m,seed,inst,sol,s,cfg,audit.step)
    sec=time.perf_counter()-start
    first=audit.records[0][0] if audit.records else None
    assert first==a0["first"] and final["feasible"]==a0["feasible"] and 900<=audit.step<=1000
    activation=first+1 if m!=ALNS and first is not None and first<audit.step else None
    assert s.phase_start==activation
    assert counts["guided"]==s.guided_steps==(audit.step-first if activation else 0)
    assert (getattr(s,"_runner",None) is not None)==bool(activation)
    if audit.costs:
        assert final["cost"]==min(audit.costs) and deployment_key(sol)==audit.key
    if not activation and m!=ALNS:
        assert s.guided_steps==0
    info=dict(**e,rep=r,method=m,offset=seed,seconds=sec,first=first,activation=activation,
              restarts=audit.restarts,hits=raw["hits"],misses=raw["misses"],confirmed=raw["confirmed"],
              guided=s.guided_steps,offers=counts["offers"],checks=len(ref),prefix=content_hash(prefix.rows),
              audit_s=prefix.seconds)
    assert prefix.rows==ref
    if replay:
        assert not s.r1_stats.attempts and raw["sol"] is sol
        equal(old,{**info,**final},FIELDS+["offset","first","activation","restarts","hits","misses","guided","confirmed"])
        # Independent replay of the new postprocessor, after closing the search cache.
        prior=get_r1(e,r,m,pruned)
        assert prior["original"]==final["solution"]
        s._verification_cache={}
        try:
            after=s._postprocess(inst,sol) if final["feasible"] else sol
        finally:
            s._verification_cache=None
        check=result(e,r,m,seed,inst,after,s,cfg,audit.step)
        equal(prior,check,FIELDS)
        assert s.r1_stats.deleted==prior["deleted"] and s.r1_stats.attempts==prior["attempts"]
        return dict(**info,**final,replay_r1=check["solution"])
    before=result(e,r,m,seed,inst,raw["sol"],s,cfg,audit.step)
    assert before["feasible"]==final["feasible"] and before["cost"]>=final["cost"]
    assert before["extra"]-final["extra"]==s.r1_stats.deleted
    assert (before["cost"]>final["cost"])==bool(s.r1_stats.deleted)
    if before["feasible"]:
        assert before["cost"]==raw["minimum"]
    if not activation:
        equal(a0,before,FIELDS)
    return dict(**info,**final,r1=asdict(s.r1_stats),no_r1=before)


def init(flag):
    global originals,pruned,stop
    stop=flag
    originals=load_json(ORIGINAL/"complete_paired.json")["files"]
    pruned=load_json(PRUNE/"complete_R1.json")["files"]
    _worker_init()


def worker(job):
    if stop.value:
        return None
    e,r,m=job
    try:
        row=run(e,r,m)
        f=dest(e,m,r)
        assert not f.exists()
        write_manifest(row,f)
        return f.name,file_hash(f),row["checks"]
    except BaseException:
        if not stop.value:
            stop.value=1
            write_manifest(dict(method=m,iid=e["iid"],rep=r,reason=traceback.format_exc()),OUT/"STOP.json")
        return None


def verify(stage,frozen):
    info=load_json(OUT/f"complete_{stage}.json")
    assert info["spec"]==frozen and len(info["files"])==1950
    assert info["checks"]==2*load_json(ORIGINAL/"complete_paired.json")["checks"]
    for name,sha in info["files"].items():
        assert file_hash(OUT/"runs"/name)==sha
    return info


def main(stage):
    assert stage in STAGES and not (OUT/"STOP.json").exists()
    entries=inputs()
    frozen=spec(entries)
    path=OUT/f"complete_{stage}.json"
    assert not path.exists()
    if stage=="split":
        verify("regression",frozen)
    (OUT/"runs").mkdir(exist_ok=True)
    (OUT/"runs"/".gitignore").write_text("*\n")
    jobs=[(e,r,m) for e in entries for r in range(5) for m in STAGES[stage]]
    with (ORIGINAL/"runs.csv").open(encoding="utf8") as f:
        time_map={(x["iid"],int(x["rep"]),x["method"]):float(x["seconds"]) for x in csv.DictReader(f)
                  if x["method"] in (ALNS,PHASE)}
    jobs.sort(key=lambda j:-time_map[j[0]["iid"],j[1],ALNS if j[2]==ALNS else PHASE])
    flag=mp.RawValue("i",0)
    start=time.perf_counter()
    files={}
    steps=0
    with ProcessPoolExecutor(WORKERS,initializer=init,initargs=(flag,)) as pool:
        futures=[pool.submit(worker,job) for job in jobs]
        for f in as_completed(futures):
            item=f.result()
            if item is None or flag.value:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError("Mismatch. See STOP.json")
            name,sha,count=item
            files[name]=sha
            steps+=count
            if len(files)==1 or len(files)%25==0:
                print(stage,len(files),"/",len(jobs),steps,"checks",round(time.perf_counter()-start,1),"s",flush=True)
    assert not flag.value and len(files)==1950 and code_version()["sha256"]==SOURCE
    write_manifest(dict(spec=frozen,checks=steps,files=dict(sorted(files.items())),
                        wall_s=time.perf_counter()-start),path)
    verify(stage,frozen)
    print(stage,"passed",len(files),steps,flush=True)


if __name__=="__main__":
    for name in sys.argv[1:]:
        main(name)
