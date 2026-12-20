"""Full verification of each rejection; independent original RA and fixed-start RC trials."""
from observe import *
from gcnalns.algorithms.ra_repair import ra_repair
from gcnalns.experiments.budget_panel import exact,Cutoff,Clock
from gcnalns.algorithms.rc_alns_b import _Start
from gcnalns.data.links import get_factory
from gcnalns.experiments.run_budget_v2c import reactive_rows
from functools import lru_cache
from regress import same
from statistics import median
import csv


def rejects(e):
    with gzip.open(RAW/(e["iid"]+".jsonl.gz"),"rt",encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


@lru_cache(maxsize=2)
def resources(iid):
    ins=instance(by_id[iid])
    cfg=load_config(CONF)
    return ins,cfg,get_factory(ins,cfg)


def replay(rows):
    ins,cfg,fac=resources(rows[0]["iid"])
    for r in rows:
        sol=decode(r.pop("deployment"))
        tag=(ins.iid,r["seq"])
        check(dep(sol)==r["solution"],tag)
        base=alns.compute_schedule(ins,sol,fac,cfg)
        est=rec.estimate_rmax(ins,sol,base,fac,cfg)
        price=alns.compute_cost(ins,sol,base,fac,cfg).total
        result=rec.verify(ins,sol,fac,cfg,base)
        same(r["delay"],result.per_fault[r["label"]],tag)
        same(r["r_eff"],result.r_eff,tag)
        check(not result.feasible and r["delay"]>r["r_eff"]+1e-9,tag)
        r.update(estimate=est,rmax=result.r_max,error=est-result.r_max,
                 cheap=price,est_pass=est<=result.r_eff+1e-9)
    return rows


def batches(cases):
    for e in sorted(cases,key=lambda x:-int(x["n"])):
        size=1 if int(e["n"])>=500 else 16
        batch=[]
        for r in rejects(e):
            batch.append(r)
            if len(batch)==size:
                yield batch
                batch=[]
        if batch:
            yield batch


def init(source):
    global by_id
    by_id={e["iid"]:e for e in source}


def full_replay(cases):
    expected=sum(int(e["early"]) for e in cases)
    count=0
    print("full replay",expected,flush=True)
    with (G/"certificates.csv").open("x",encoding="utf8",newline="") as f, mp.Pool(
            26,initializer=init,initargs=(cases,)) as pool:
        for block in pool.imap_unordered(replay,batches(cases)):
            if not count:
                writer=csv.DictWriter(f,fieldnames=list(block[0]),lineterminator="\n")
                writer.writeheader()
            writer.writerows(block)
            if (count+len(block))//500>count//500 or count<3:
                f.flush()
                print(count+len(block),flush=True)
            count+=len(block)
    check(count==expected,count,expected)


def fixed_start(inst,cfg,sol,remaining):
    class Trial(_Start):
        def _initial_solution(self,*args):
            return sol.clone()
    s=Trial(cfg,400)
    s.clock=Clock(inst.workflow.num_tasks)
    s.clock.limits=[remaining]
    s.events,s.shared=[],None
    try:
        s.schedule(inst)
    except Cutoff:
        pass
    cpu,_=s.clock.finish()
    best=s.events[-1] if s.events else None
    if best:
        metrics=exact(inst,best[3],cfg)
        same(best[2],metrics["cost"],inst.iid,"trial price")
        check(metrics["feasible"],inst.iid,"trial feasibility")
    return cpu,(best[2] if best else None),len(s.iterations)


def trial(task):
    from gcnalns.data.links import pair_factors
    pair_factors.cache_clear()
    e,kind,snap=task
    inst=instance(e)
    cfg=load_config(CONF)
    info=dict(iid=e["iid"],kind=kind)
    if kind=="reactive":
        rows,_=reactive_rows(inst,cfg,400)
        r=rows[0]
        return dict(info,cpu=r["cpu"],accepted=r["ra_accepted"],feasible=r["feasible"],
                    cost=r["cost"],calls=r["full_verifications"],solution=r["solution"])
    if snap is None:
        return dict(info,reason="no rejection")
    sol=decode(snap["deployment"])
    check(dep(sol)==snap["solution"],info)
    repaired=ra_repair(inst,sol,cfg)
    before=float(e["budget"]) if kind=="current" else snap["cpu"]
    remaining=max(0.,float(e["budget"])-before-repaired.cpu_seconds)
    out=dict(info,obtained=snap["cpu"],prefix=before,input_hash=dep(sol),
             solution=dep(repaired.solution),cpu=repaired.cpu_seconds,accepted=repaired.accepted,
             reason=repaired.reason,feasible=repaired.feasible,cost=repaired.cost,
             calls=repaired.verify_calls,remaining=remaining)
    if repaired.feasible:
        tc,found,n=fixed_start(inst,cfg,repaired.solution,remaining) if remaining>0 else (0.,None,0)
        best=min(found,repaired.cost) if found is not None else repaired.cost
        out.update(search_cpu=tc,search_cost=found,iterations=n,final=best,
                   change=100*(best-repaired.cost)/repaired.cost)
    return out


def plans(cases):
    by=defaultdict(list)
    for r in read(G/"certificates.csv"):
        by[r["iid"]].append(r)
    tasks=[]
    stats=[]
    for e in sorted(cases,key=lambda x:-int(x["n"])):
        i=e["iid"]
        rows=sorted(by[i],key=lambda r:int(r["seq"]))
        check(len(rows)==int(e["early"]),i)
        keys=Counter(r["key"] for r in rows)
        types=Counter(r["kind"] for r in rows)
        snapshots=json.loads((RAW/(i+".json")).read_bytes())
        lowest=None
        if rows:
            target=min(rows,key=lambda r:float(r["cheap"]))
            lowest=next(r for r in rejects(e) if r["seq"]==int(target["seq"]))
        common=keys.most_common(1)
        stats.append(dict(iid=i,early=len(rows),node=types["node"],task=types["task"],
            link=types["link"],keys=len(keys),repeated=len(rows)-len(keys),
            max_key=common[0][0] if common else "",max_hits=common[0][1] if common else 0,
            optimistic=sum(float(x["error"])<0 for x in rows),
            estimate_pass=sum(x["est_pass"]=="True" for x in rows),
            median_error=median(float(x["error"]) for x in rows) if rows else None,
            cheapest_seq=lowest["seq"] if lowest else None))
        for k,snap in [("initial",snapshots["initial"]),("current",snapshots["current"]),
                       ("cheapest",lowest),("reactive",None)]:
            tasks.append((e,k,snap))
    write_csv(G/"diagnosis.csv",stats)
    return tasks


def main():
    cases=read(G/"observations.csv")
    full_replay(cases)
    tasks=plans(cases)
    with mp.Pool(26,maxtasksperchild=1) as pool:
        results=[]
        for r in pool.imap_unordered(trial,tasks):
            results.append(r)
            print(r["iid"],r["kind"],r.get("feasible"),r.get("remaining"),flush=True)
    write_csv(G/"repairs.csv",results)


if __name__=="__main__":
    main()
