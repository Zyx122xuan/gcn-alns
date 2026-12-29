"""Reproduce all F1-to-F2 SLA flips, including strictly interior fault times."""
from dataclasses import replace
import json
from t0_env import require, HERE, ROOT, save
from time_audit import jobs, NEW, restore, get_factory, compute_schedule, load_instance, ct, EPS
from reference_audit import Oracle, observe, equal


def independent(c):
    # Oracle assumes topological identifiers 0..n-1. Relabel without changing the schedule.
    ids = {i:a for a,i in enumerate(c.order)}
    wf = c.inst.workflow
    wf2 = replace(wf, tasks={ids[i]: replace(wf.tasks[i],tid=ids[i]) for i in c.order},
                  edges=[(ids[i],ids[j]) for i,j in wf.edges],
                  data={(ids[i],ids[j]):wf.data.get((i,j),0.) for i,j in wf.edges})
    sol = replace(c.sol, placement={ids[i]: c.copies[i] for i in c.order},
                  mode={ids[i]: c.sol.mode[i] for i in c.order},order={})
    oracle = Oracle(replace(c.inst,workflow=wf2),sol,c.fac,cfg=NEW)
    require(all(equal(c.base.start[i,k],oracle.start[ids[i],k])
                and equal(c.base.finish[i,k],oracle.finish[ids[i],k]) for i,k in c.base.start),
            "independent nominal replay mismatch")
    return oracle,ids


def recheck(r,job):
    j,_,payload=job
    sol = restore(payload)
    inst = load_instance(ROOT/j["path"],NEW)
    fac = get_factory(inst,NEW)
    base = compute_schedule(inst,sol,fac,NEW)
    c=ct.Context(inst,sol,base,fac,NEW)
    oracle,ids = independent(c)
    ends = []
    for k in c.hosted:
        last=max(base.finish[i,k] for i in c.hosted[k])
        grid = sorted({t for t in base.start.values() if t<=last+EPS}
                      |{base.finish[i,k] for i in c.hosted[k]})
        for t in grid:
            v = ct.replay(c,t,node=k)
            if v>r["max_allowed"]+EPS:
                ends.append((v,k,t))
    worst,k,t=max(ends)
    require(equal(worst,r["worst_cmax"]["F2"]),"not global worst")
    times=sorted({0., *base.start.values(), *base.finish.values()})
    prev=max((e for e in times if e<t),default=0.)
    i0=min(c.starts[k])
    probes=[]
    delta=min((t-prev)/2, (worst-r["max_allowed"])/2)
    for tau in sorted({t,t-delta,t-1e-6,t+1e-6,t-0.001,t-0.01,t-1.0}):
        if tau<0:
            continue
        slow,trace=observe(c,tau,dict(node=k))
        fast=ct.replay_fast(c,tau,node=k)
        independent_end,fin,chosen,removed,_ = oracle.solve(tau,node=k)
        require(equal(slow,fast) and equal(slow,independent_end),"disagreement")
        require({ids[i]:q for i,q in trace["moved"].items()}==chosen and
                {(ids[i],q) for i,q in trace["removed"]}==removed and
                len(trace["ends"])==len(fin) and
                all(equal(val,fin[ids[i],q]) for (i,q),val in trace["ends"].items()),
                "event discrepancy")
        probes.append(dict(t=tau,end=slow,oracle=independent_end,
                           fail=slow>r["max_allowed"]+EPS, starts_after_node_activation=tau>i0,
                           off_boundary=min(abs(tau-x) for x in times)>1e-8))
    return dict(iid=r["iid"],offset=r["offset"],node=k,first=i0,peak_time=t,
                trigger_tasks=[(i,q) for (i,q),s in base.start.items() if s==t],
                f1=r["worst_cmax"]["F1"],f2=worst,limit=r["max_allowed"],deadline=r["deadline"],
                over=worst-r["max_allowed"], within_active=t>=i0,
                deadline_miss=worst>r["deadline"]+EPS, probes=probes,
                interior_miss=any(p["fail"] and p["off_boundary"] and p["t"]<t
                                  and p["end"]>r["deadline"]+EPS
                                  and p["starts_after_node_activation"] for p in probes))


if __name__=="__main__":
    rows = [json.loads(line) for line in (HERE/"timing_rows.jsonl").read_text().splitlines()]
    cases={(j["iid"],j["offset"]):(j,row,sol) for j,row,sol in jobs()}
    flips=[recheck(r,cases[r["iid"],r["offset"]]) for r in rows if r["ok"]["F1"] and not r["ok"]["F2"]]
    result=dict(flips=len(flips),instances=len({r["iid"] for r in flips}),
                probes=sum(len(r["probes"]) for r in flips),
                within_active=sum(r["within_active"] for r in flips),
                interior_misses=sum(r["interior_miss"] for r in flips),
                deadline_misses=sum(r["deadline_miss"] for r in flips))
    print(result)
    for x in flips:
        print(x["iid"],x["offset"],x["node"],x["first"],x["peak_time"],x["over"],x["interior_miss"])
    save("flips.json",dict(**result,cases=flips))
