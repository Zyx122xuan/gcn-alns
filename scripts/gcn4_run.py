"""Frozen development panel. Each process executes one arm at a time."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import removal_run as old
from scripts.gcn4_teacher import ROOT, TMP, plan_hash
from scripts.removal_run import BASE, L, C, P2, st, ce, content_hash, file_hash, load_json, write_manifest

LW, V4, INSERT = "P2+Lw", "P2+L(v4)", "P2(v4)"
STAGES = {"worst":[LW], "model":[V4, INSERT]}
HIST = "dc778b379ea20e4fc9990c0b69dd73f79d8226a4631d41ccc580b5a7772e2f53"
MODEL = ROOT/"gcn_model.pt"


def stream(parent,seed):
    key = content_hash(["removal-worst-v1",parent,int(seed)])
    return np.random.Generator(np.random.PCG64(int(key[-32:],16)))


def worst(inst,sol,cfg,rng,extra):
    q = st.operators._q(inst,cfg,rng)
    scores = old.comm_scores(inst,sol,cfg)  # negative fees
    order = sorted(sol.placement,key=scores.__getitem__)
    removed = []
    for _ in range(min(q,len(order))):
        removed.append(order.pop(int(extra.random()**3 * len(order))))
    st.operators._strip(sol,removed)
    return removed


def scheduler(method,parent):
    def build(label,seed):
        assert label == (P2 if method==INSERT else L)
        s,cfg = st.scheduler(label,seed)
        if method==LW:
            extra = stream(parent,cfg.get("seeds.alns")+seed)
            destroy = s._destroy
            def swap(name,inst,sol,fac,hook):
                if name!=st.LOW:
                    return destroy(name,inst,sol,fac,hook)
                assert s.phase_start is not None and hook is not None
                return worst(inst,sol,cfg,s.rng,extra)
            s._destroy = swap
        else:
            from scripts.gcn4_model import load_runner
            assert method in (INSERT,V4)
            s.model_path = str(MODEL)
            def runner():
                if s._runner is None:
                    s._runner = load_runner(MODEL,cfg)
                return s._runner
            s._load_runner = runner
        return s,cfg
    return build


def manifest(stage,es):
    assert __debug__ and file_hash(old.ROOT/"runs.csv")==HIST
    refs = file_hash(old.ROOT/"reuse.json")
    assert refs=="2df0ba5a11b57f4243e3cccc4dedc401e1068fd9369dd5ab41c7ce8e42190b14"
    files = ["removal_run","ccr_execute","v5_supplement","v5_entries","gcn4_run"]
    if stage=="model":
        files.append("gcn4_model")
        assert file_hash(MODEL)==load_json(ROOT/"fit.json")["model"]
    return dict(stage=stage,plan=plan_hash(),inputs=content_hash(es),source=st.SOURCE,
                refs=refs,runs=HIST,v3=file_hash(st.MODEL3),config=file_hash(st.CFG),
                v4=file_hash(MODEL) if stage=="model" else None,
                scripts={f:file_hash("scripts/"+f+".py") for f in files})


def dest(e,r,m):
    return TMP/"runs"/f"{e['iid']}_{r}_{m}.json.gz"


def check(x,e,r,m,a,ref):
    assert x["method"]==m and all(x[k]==v for k,v in e.items())
    assert a["prefix"]==content_hash(ref)
    old.audit(x,a,e,r,a["prefix"],len(ref))
    st.paired(a,x)
    assert not x["guided_restarts"]
    assert x["available"] == (0 if m==INSERT else x["guided"])
    assert x["best"]+x["better"]<=x["selected"]<=x["available"]
    assert (x["final_weight"] is not None)==bool(x["available"])


def worker(job):
    if st.stop.value:
        return
    e,r,m = job
    try:
        prev = old.get_pack(old.trace_file(e,r),old.ref_files)
        a,ref = prev["a"],prev["trace"]
        p = dest(e,r,m)
        if p.exists():
            pack = old.cr.read(p)
            assert pack["stamp"]==old.stamp
            x = pack["row"]
        else:
            with patch.object(ce,"scheduler",scheduler(m,e["parent"])):
                x,_ = ce.solve(e,r,P2 if m==INSERT else L,ref)
            x["method"] = m
        check(x,e,r,m,a,ref)
        if not p.exists():
            old.save(dict(stamp=old.stamp,row=x),p)
        return p.name,file_hash(p),x["checks"]
    except BaseException:
        if not st.stop.value:
            st.stop.value = 1
            write_manifest(dict(iid=e["iid"],rep=r,method=m,error=traceback.format_exc()),ROOT/"STOP.json")
        raise


def main(stage):
    assert not (ROOT/"STOP.json").exists()
    es = old.inputs()
    meta = manifest(stage,es)
    receipt = ROOT/(stage+".json")
    if receipt.exists():
        assert load_json(receipt)["meta"]==meta
        return
    refs = load_json(old.ROOT/"reuse.json")["files"]
    history = pd.read_csv(old.ROOT/"runs.csv")
    times = history[history.method==L].set_index(["iid","rep"]).seconds.to_dict()
    jobs = [(e,r,m) for e in es for r in range(5) for m in STAGES[stage]]
    jobs.sort(key=lambda job:-times[job[0]["iid"],job[1]])
    (TMP/"runs").mkdir(exist_ok=True,parents=True)
    flag = mp.RawValue("i",0)
    start = time.time()
    print(stage,"starting",len(jobs),"jobs",st.WORKERS,"workers",flush=True)
    files = {}
    checks = 0
    with ProcessPoolExecutor(st.WORKERS,initializer=old.init,initargs=(flag,content_hash(meta),refs)) as pool:
        pending = [pool.submit(worker,j) for j in jobs]
        for future in as_completed(pending):
            name,digest,n = future.result()
            files[name] = digest
            checks += n
            if len(files)==1 or len(files)%25==0:
                print(len(files),len(jobs),checks,round(time.time()-start,2),flush=True)
    assert len(files)==len(jobs) and manifest(stage,es)==meta and not flag.value
    write_manifest(dict(meta=meta,files=dict(sorted(files.items())),checks=checks,workers=st.WORKERS,
                        seconds=time.time()-start),receipt)
    print("complete",stage,len(files),checks,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
