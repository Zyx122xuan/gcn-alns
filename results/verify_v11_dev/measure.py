"""One budget trajectory per input and method. Historical data are read only."""
from regress import *
from diag import alns, ticks, OFFSET, L, cpu, panel
from extra import cProfile,pstats
from probe import RC,RA,EXACT,ra_repair,moma,reactive_rows,write_csv,write_json,RATES,THREADS
from gcnalns.algorithms.rc_alns_b import RCALNSBudget,best_at
from gcnalns.experiments.run_budget_v2b import evaluate as finish
from gcnalns.core.verify_v11 import LinkReplay
from contextlib import ExitStack
from bisect import bisect_right
import os,random


class Meter:
    def __init__(self):
        self.calls=[]

    def timed(self,fn):
        def wrap(*args,**kwargs):
            start=ticks()
            val=fn(*args,**kwargs)
            self.sim+=ticks()-start
            self.count+=1
            return val
        return wrap

    def verify(self,*args,**kw):
        self.count=self.sim=0
        t0=cpu()
        start=ticks()
        r=rec.verify(*args,**kw)
        cycles=ticks()-start
        elapsed=cpu()-t0
        partial=getattr(r,"feasibility_only",False)
        check(partial or self.count==r.n_faults,"missing scenario")
        self.calls.append(dict(ns=elapsed,cycles=cycles,sim=self.sim,scenarios=self.count,
                               partial=partial,feasible=bool(r.feasible)))
        return r


def rc(inst,conf,monitor):
    s=RCALNSBudget(conf,OFFSET)
    s.schedule(inst)
    check(len(monitor.calls)==len(s.misses),"miss boundaries")
    for t,x in zip(s.misses,monitor.calls):
        x["cpu_end"]=t
    rows=[]
    for c,t in zip(RATES,s.clock.limits):
        k,ev=best_at(s.rounds,t)
        used,wall=s.clock.times[t]
        n=bisect_right(s.misses,t)
        short=sum(x["partial"] for x in monitor.calls[:n])
        rows.append(dict(c=c,budget=t,cpu=used,wall=wall,best_round=k,
                    iterations=bisect_right(s.iterations,t),cache_hits=bisect_right(s.hits,t),
                    full_verifications=n-short,misses=n,early=short,**finish(inst,conf,ev)))
    return rows,dict(cpu=s.cpu,iterations=len(s.iterations),rounds=len(s.rounds),
                     events=[(r.k,x[0],x[4],x[2],dep(x[3])) for r in s.rounds for x in r.events])


def job(task):
    e,method=task
    check(all(os.environ[k]=="1" for k in THREADS),"threads")
    inst=load(e)
    conf=cfg(2)
    meter=Meter()
    with ExitStack() as stack:
        stack.enter_context(patch.object(alns,"verify",meter.verify))
        stack.enter_context(patch.object(ra_repair,"verify",meter.verify))
        if method==RC:
            stack.enter_context(patch.object(rec,"simulate_fault",meter.timed(rec.simulate_fault)))
            stack.enter_context(patch.object(LinkReplay,"propagate",meter.timed(LinkReplay.propagate)))
            # Independent final checks use budget_panel.verify outside the search.
            rows,history=rc(inst,conf,meter)
        else:
            # The non-RC methods use only full calls. No per-scenario observer needed.
            def whole(*args,**kw):
                t=cpu()
                r=rec.verify(*args,**kw)
                meter.calls.append(dict(ns=cpu()-t,scenarios=r.n_faults,partial=False,
                                        feasible=bool(r.feasible)))
                return r
            stack.enter_context(patch.object(alns,"verify",whole))
            stack.enter_context(patch.object(ra_repair,"verify",whole))
            rows,history=(moma if method==EXACT else reactive_rows)(inst,conf,OFFSET)
            for x in rows:
                x.update(early=0,misses=x["full_verifications"])
    info=dict(iid=inst.iid,method=method,source=e["source"],scale=e["scale"],tasks=int(e["tasks"]),
              offset=OFFSET,workflow=e["workflow"],sla=e["sla"])
    return dict(info,rows=[dict(info,**r) for r in rows],calls=meter.calls,history=history)


def profile(e):
    inst=load(e)
    data=raw(e)
    d=data["deploy"][0]
    seq=d[0]
    sol=solution(d)
    call=json.loads((D/"measured"/(inst.iid+".json")).read_bytes())["calls"][seq]
    check(dep(sol)==call["solution"],inst.iid)
    conf=cfg(2)
    fac=get_factory(inst,conf)
    base=compute_schedule(inst,sol,fac,conf)
    pr=cProfile.Profile()
    r=pr.runcall(rec.verify,inst,sol,fac,conf,base)
    actual=parts(inst,sol,base,fac,conf,r)
    for k,x in dict(actual,feasible=r.feasible,r_max=r.r_max).items():
        same(call[k],x,inst.iid,k)
    same([x[6:8] for x in data["samples"] if x[0]==seq],
          [list(z) for z in zip(r.per_fault_cmax.values(),r.per_fault.values())],inst.iid,seq)
    return [dict(iid=inst.iid,seq=seq,solution=dep(sol),file=Path(f).name,line=l,function=k,
                 calls=n,primitive=p,self_s=t,cum_s=c)
            for (f,l,k),(p,n,t,c,_) in pstats.Stats(pr).stats.items()]


def main():
    for action,n in (("archive",3458),("sample",6400),("frozen1",975),("frozen2",975),("trajectory",360)):
        check(len(read(OUT/(action+".csv")))==n,action)
    es=[e for e in panel() if e["scale"]!="small"]
    tasks=[(e,m) for e in es for m in ((RC,EXACT,RA) if e["scale"]=="large" else (RC,))]
    random.Random(2026).shuffle(tasks)
    tasks.sort(key=lambda x:x[0]["scale"]!="large")
    start=time.perf_counter()
    rows=[]
    with (OUT/"journal.jsonl").open("x",encoding="utf8",newline="\n") as f, mp.Pool(26) as pool:
        for j,r in enumerate(pool.imap_unordered(job,tasks),1):
            f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
            f.flush()
            rows.extend(r["rows"])
            print(j,r["method"],r["iid"],round(time.perf_counter()-start),flush=True)
    wall=time.perf_counter()-start
    check(len(rows)==99,"rows")
    write_csv(OUT/"runs.csv",rows)
    profiles=[row for e in es if e["source"]=="synthetic" for row in profile(e)]
    write_csv(OUT/"profile.csv",profiles)
    write_json(OUT/"execution.json",dict(workers=26,threads=1,offset=OFFSET,wall=wall,
                tasks=len(tasks),python=sys.version,config=file_hash(DEV),frozen=file_hash(FROZEN_CONFIG_PATH)))
    print("PASS measurement",len(rows),round(wall))


if __name__=="__main__":
    main()
