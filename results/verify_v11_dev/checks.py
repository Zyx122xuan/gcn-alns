"""Targeted E1 checks with original E deployments and exact archive fields."""
from regress import *
from gcnalns.algorithms.alns.solver import ALNS,_ScreenCache
from gcnalns.core.verify_v11 import priority,scenario_key,indexed
from collections import OrderedDict
from gcnalns.experiments.run_budget_v2c import write_csv


def main():
    rows=[]
    e=next(e for e in read(D/"panel.csv") if e["scale"]=="medium")
    inst=load(e)
    view=indexed(inst).workflow
    for task in inst.workflow.tasks:
        for name in ("predecessors","successors"):
            same(getattr(view,name)(task),getattr(inst.workflow,name)(task),task,name)
    machine=ALNS(cfg(2))
    cache=machine._verification_cache=_ScreenCache()
    machine._order_sensitive_resources=True
    fac=get_factory(inst,machine.cfg)
    for d in raw(e)["deploy"]:
        sol=solution(d)
        base=compute_schedule(inst,sol,fac,machine.cfg)
        faults=build_fault_set(inst,sol,base)
        order=OrderedDict.fromkeys([("node",-1)]+[scenario_key(sol,x) for x in reversed(faults)])
        idx=list(priority(sol,faults,order))
        check(sorted(idx)==list(range(len(faults))) and idx[:10]==list(range(len(faults)-1,len(faults)-11,-1)),
              "priority")
        check(idx[10:]==sorted(idx[10:],key=lambda j:["node","task","link"].index(faults[j].kind)),"tail")
        cache.clear()
        machine.verification_hits=machine.verification_misses=0
        first=machine._verify_deployment(inst,sol,fac,base,pool=cache.pool)
        again=machine._verify_deployment(inst,sol,fac,base,pool=cache.pool)
        check(first is again and machine.verification_hits==1,"cache hit")
        partial=getattr(first,"feasibility_only",False)
        full=machine._verify_deployment(inst,sol,fac,base)
        ref=rec.verify(inst,sol,get_factory(inst,V1),V1,base)
        same(vars(full),vars(ref),inst.iid,d[0])
        same(first.feasible,ref.feasible,inst.iid,d[0])
        check(machine.verification_misses==1+int(partial),"recalculation")
        check(machine._verify_deployment(inst,sol,fac,base) is full,"full cache")
        if partial:
            bad={scenario_key(sol,f) for f in faults if ref.per_fault[f.label()]>ref.r_eff+1e-9}
            check(next(iter(cache.pool)) in bad,"violation moved")
        rows.append(dict(iid=inst.iid,seq=d[0],partial=partial,feasible=full.feasible,
                         misses=machine.verification_misses,pool=len(cache.pool),equal=True))
        if len(rows)>=12 and any(x["partial"] for x in rows) and any(x["feasible"] for x in rows):
            break
    write_csv(OUT/"checks.csv",rows)
    print("E1 checks",len(rows),sum(x["partial"] for x in rows),sum(x["feasible"] for x in rows))


if __name__=="__main__":
    main()
