"""Frozen two-stage development-only CCR runs with trace and feasibility checks."""
import gzip
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor,as_completed


import pandas as pd
from scripts import v5_supplement as st
from scripts.ccr_build import OUT,file_hash,content_hash,load_json,write_manifest

BASE,P3,L=st.BASE,st.P3,st.L
ARMS=[BASE,P3,L]
WORK=OUT/"runs"
SUPP=st.OUT
COLS="iid rep method sha offset steps first feasible cost extra solution guided restarts seconds prune_s primary backup comm reserve recovery".split()


from unittest.mock import patch
from scripts.v5_supplement import (scheduler,load_instance,Audit,Prefix,Observation,deployment_key,
    operators,result)
from scripts.ccr_run import design,raw,path,read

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
    assert 900<=a.step<=1000
    if not a.costs:
        assert not sol.meta["found_feasible"] and s.r1_stats.attempts==s.guided_steps==0
        assert len(prefix.rows)==a.step+1
    else:
        assert final["feasible"]
    if a.costs:
        assert final["cost"]==min(a.costs) and deployment_key(sol)==a.key
    if ref is not None:
        assert ref==prefix.rows
    rec=dict(**e,rep=r,method=m,offset=seed,seed_alns=cfg.get("seeds.alns",2026)+seed,seconds=sec,
        audit_s=prefix.seconds,checks=len(prefix.rows),prefix=content_hash(prefix.rows),first=first,
        activation=activation,restarts=a.restarts,prune_s=s.r1_stats.seconds,
        attempts=s.r1_stats.attempts,deleted=s.r1_stats.deleted,**stats,**final)
    return rec,prefix.rows


def check(pack,e,r,stage):
    jobs=[BASE] if stage=="baseline" else [L] if e["tag"]=="raw" else [P3,L]
    assert pack["id"]==stamp and [x["method"] for x in pack["rows"]]==jobs
    for x in pack["rows"]:
        assert x["rep"]==r and all(x[k]==v for k,v in e.items())
        assert content_hash(x["deployment"])==x["solution"]
        assert x["prefix"]==pack["digest"] and x["feasible"]==pack["ok"]
    if stage=="baseline":
        assert content_hash(pack["trace"])==pack["digest"]


def worker(job):
    if st.stop.value:
        return
    e,r,stage=job
    try:
        p=path(e,r,stage)
        if not p.exists():
            if stage=="baseline":
                a,trace=solve(e,r,BASE)
                rows=[a]
            else:
                if e["tag"]=="raw":
                    ref=st.target("medium",e,r,"paired")
                    assert file_hash(ref)==prev[ref.name]
                    original=read(ref)
                else:
                    ref=path(e,r,"baseline")
                    assert file_hash(ref)==basefiles[ref.name]
                    original=read(ref)
                    check(original,e,r,"baseline")
                a,trace=original["rows"][0],original["trace"]
                assert a["sha"]==e["sha"] and a["method"]==BASE
                rows=[]
                for arm in ([L] if e["tag"]=="raw" else [P3,L]):
                    b,_=solve(e,r,arm,trace)
                    st.paired(a,b)
                    rows.append(b)
            pack=dict(id=stamp,rows=rows,ok=a["feasible"],digest=content_hash(trace))
            if stage=="baseline":
                pack["trace"]=trace
            check(pack,e,r,stage)
            tmp=p.with_suffix(".tmp")
            with gzip.open(tmp,"wt",encoding="utf8",compresslevel=1) as f:
                json.dump(st.prior.json_safe(pack),f,allow_nan=False,separators=(",",":"))
            os.replace(tmp,p)
        else:
            pack=read(p)
            check(pack,e,r,stage)
        return p.name,file_hash(p),sum(x["checks"] for x in pack["rows"])
    except BaseException:
        if not st.stop.value:
            st.stop.value=1
            write_manifest(dict(iid=e["iid"],stage=stage,r=r,reason=traceback.format_exc()),OUT/"STOP.json")
        return


def init(flag,identity,files):
    global stamp,prev,basefiles
    stamp=identity
    prev=load_json(SUPP/"complete_medium.json")["files"]
    basefiles=files
    st.stop=flag
    st._worker_init()


def collect(entries,meta,stage):
    global stamp
    stamp=content_hash(meta)
    inputs=pd.DataFrame(entries)
    fresh=[]
    baseline=stage=="baseline"
    for mode in (["baseline"] if baseline else ["baseline","guided"]):
        done=load_json(OUT/f"complete_{mode}.json")
        assert done["spec"]==meta
        for name,h in done["files"].items():
            p=WORK/name
            assert file_hash(p)==h
            pack=read(p)
            assert pack["id"]==stamp
            for x in pack["rows"]:
                assert x["solution"]==content_hash(x.pop("deployment"))
                assert x["prefix"]==pack["digest"] and x["feasible"]==pack["ok"]
                fresh.append({k:x[k] for k in COLS+["checks","prefix"]})
    reuse=raw()
    if baseline:
        reuse=reuse[reuse.method==BASE]
    df=pd.concat([reuse,pd.DataFrame(fresh)],ignore_index=True).merge(inputs,on=["iid","sha"],validate="many_to_one")
    assert len(df)==(8355 if baseline else 25065)
    assert not df.duplicated(["iid","rep","method"]).any()
    g=df.groupby(["iid","rep"])
    assert len(g)==8355 and g.size().eq(1 if baseline else 3).all()
    assert g[["first","feasible","offset","checks","prefix"]].nunique(dropna=False).eq(1).all().all()
    assert (df.rep+df.group.map({"small":0,"real_medium":4000000,"medium60":100})==df.offset).all()
    assert df.rep.between(0,4).all()
    assert df.loc[df["first"].notna(),"feasible"].all()
    df["terminal_only"]=df.feasible & df["first"].isna()
    only=df[df.terminal_only]
    assert only.guided.eq(0).all() and only.groupby(["iid","rep"]).solution.nunique().eq(1).all()
    only.to_csv(OUT/(stage+"_terminal.csv"),index=False)
    assert ((df[st.prior.PARTS].sum(axis=1)-df.cost).abs()<=1e-9*df.cost.abs()+1e-9).all()
    df.to_csv(OUT/f"{stage}.csv",index=False)
    print("verified",len(df),"rows",int(df.checks.sum()),"checks",flush=True)
    if baseline:
        base=df[df.tag=="raw"].set_index(["parent","rep"])
        stats=[]
        for (tag,group),b in df.groupby(["tag","group"]):
            a=base.loc[b.set_index(["parent","rep"]).index]
            stats.append(dict(tag=tag,group=group,n=len(b),ok=int(b.feasible.sum()),pct=100*b.feasible.mean(),
                raw_pct=100*a.feasible.mean(),change_pp=100*(b.feasible.mean()-a.feasible.mean()),
                wins=int((b.feasible.values&~a.feasible.values).sum()),losses=int((a.feasible.values&~b.feasible.values).sum()),
                mean_s=b.seconds.mean()))
        t=pd.DataFrame(stats)
        t.to_csv(OUT/"baseline_rates.csv",index=False)
        print(t.round(3).to_string(index=False))


def main(stage):
    assert stage in ("baseline","guided")
    entries,meta=design()
    patch_lock=OUT/"observer_lock_v2.json"
    audit=dict(execute=file_hash(__file__),note=file_hash(OUT/"AUDIT_NOTE_ZH.md"),previous=file_hash(OUT/"retained.json"))
    if not patch_lock.exists():
        write_manifest(audit,patch_lock)
    assert load_json(patch_lock)==audit
    for name,h in load_json(OUT/"retained.json").items():
        assert file_hash(WORK/name)==h
    WORK.mkdir(exist_ok=True)
    (WORK/".gitignore").write_text("*\n")
    dest=OUT/f"complete_{stage}.json"
    if dest.exists():
        return collect(entries,meta,stage)
    basefiles={}
    if stage=="guided":
        done=load_json(OUT/"complete_baseline.json")
        assert done["spec"]==meta and (OUT/"baseline_rates.csv").exists()
        basefiles=done["files"]
    identity=content_hash(meta)
    lock=OUT/"run_lock.json"
    if not lock.exists():
        write_manifest(meta,lock)
    assert load_json(lock)==meta
    jobs=[(e,r,stage) for e in entries if e["tag"]!="raw" or (stage=="guided" and e["group"]=="real_medium")
          for r in range(5)]
    assert len(jobs)==(6705 if stage=="baseline" else 7380)
    hist=raw().query("method==@BASE").set_index(["iid","rep"]).seconds.to_dict()
    jobs.sort(key=lambda j:-hist[j[0]["parent"],j[1]]*(.5 if j[0]["tag"]=="raw" else 1))
    t=time.perf_counter()
    flag=mp.RawValue("i",0)
    files={}
    steps=0
    with ProcessPoolExecutor(st.WORKERS,initializer=init,initargs=(flag,identity,basefiles)) as pool:
        futures=[pool.submit(worker,j) for j in jobs]
        for f in as_completed(futures):
            item=f.result()
            if item is None or flag.value:
                for other in futures:
                    other.cancel()
                raise RuntimeError("Stopped. See STOP.json")
            name,h,checks=item
            files[name]=h
            steps+=checks
            if len(files)==1 or len(files)%50==0:
                print(stage,len(files),"/",len(jobs),steps,"checks",round(time.perf_counter()-t,1),"s",flush=True)
    assert len(files)==len(jobs) and st.code_version()["sha256"]==st.SOURCE
    write_manifest(dict(spec=meta,observer=audit,checks=steps,files=dict(sorted(files.items())),wall_s=time.perf_counter()-t),dest)
    collect(entries,meta,stage)


if __name__=="__main__":
    main(sys.argv[1])
