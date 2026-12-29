"""Descriptive single-worker all-scenarios timing. No solver, early exit or solution cache."""
from time import perf_counter, process_time
from statistics import mean
import json
import gc
from t0_env import HERE, ROOT, require, save, digest
from time_audit import (jobs, NEW, restore, ct, get_factory, compute_schedule,
                        load_instance, build_fault_set, EPS)


def evaluate(inst, sol, k):
    fac=get_factory(inst,NEW)
    b=compute_schedule(inst,sol,fac,NEW)
    c=ct.Context(inst,sol,b,fac,NEW)
    end=b.cmax
    for f in build_fault_set(inst,sol,b):
        if k=="F1" or f.kind!="node":
            y=ct.simulate(c,f)
        elif k=="F0":
            y=ct.replay_fast(c,min(c.starts[f.k]),node=f.k)
        elif k=="F2":
            y=ct.simulate_all_times(c,f.k)
        else:
            finish={b.finish[i,f.k] for i in c.hosted[f.k]}
            last=max(finish)
            points=finish | {t for t in b.start.values() if t<=last+EPS}
            ordered=sorted(points|{0.,last})
            points.update(last*i/100 for i in range(101))
            for p,q in zip(ordered,ordered[1:]):
                delta=min((q-p)/4,max(1e-7,max(abs(p),abs(q))*1e-10))
                points.update((p+delta,(p+q)/2,q-delta))
            y=max(ct.replay_fast(c,t,node=f.k) for t in sorted(points))
        end=max(end,y)
    return end


def run():
    measurements=[]
    strata={}
    refs={(r["iid"],r["offset"]):r for r in
          map(json.loads,(HERE/"timing_rows.jsonl").read_text().splitlines())}
    for j,_,payload in jobs():
        if j["offset"]==960:
            strata.setdefault((j["group"],j["sla"],j["workflow"]),[]).append((j,payload))
    items=[]
    for s in sorted(strata):
        j,payload=min(strata[s],key=lambda pair:digest(pair[0]["iid"].encode()))
        inst=load_instance(ROOT/j["path"],NEW)
        items.append((inst,restore(payload),refs[j["iid"],960]))
    # Warm up pair_factors. Each timed call constructs its own schedule and context.
    for inst,sol,_ in items:
        evaluate(inst,sol,"F1")
    for k in ("F0","F1","F2","F3","F3","F2","F1","F0"):
        gc.collect()
        t=perf_counter()
        cpu=process_time()
        result=[evaluate(inst,sol,k) for inst,sol,_ in items]
        used=process_time()-cpu
        wall=perf_counter()-t
        require(all(abs(r-ref["worst_cmax"][k])<=EPS for r,(_,_,ref) in zip(result,items)), "peak")
        measurements.append(dict(kind=k,wall=wall,cpu=used))
        print(k,len(items),wall,used,flush=True)
    seconds={k:mean(m["wall"] for m in measurements if m["kind"]==k)/len(items)
             for k in ("F0","F1","F2","F3")}
    save("overhead.json",dict(seconds_per_check=seconds,measurements=measurements,
                              offset=960,ids=[x[0].iid for x in items]))


if __name__=="__main__":
    run()
