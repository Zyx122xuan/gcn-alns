"""Reuse F's test drivers, redirect only output, and require F's original record identities."""
from full_profile import G,F,read,load_config,CONF,write_csv,Path,check
import regress as f
import trajectory as tr
import construct
import sample
from gcnalns.core.model import Workflow
from gcnalns.core.dag import topological_order,schedule_order
from gcnalns.data.links import pair_factors,LinkFactory
from gcnalns.experiments.run_budget_v2c import write_json
from functools import lru_cache
from unittest.mock import patch
from contextlib import ExitStack
from collections import Counter
import numpy as np
import sys


def controls():
    wf=Workflow("index",dict.fromkeys([0,1,2,3]),[(2,3),(0,3),(2,3),(1,3)],{})
    for i in range(5):
        for j in wf.tasks:
            pred=[a for a,b in wf.edges if b==j]
            succ=[b for a,b in wf.edges if a==j]
            f.same(pred,wf.predecessors(j),i,j)
            f.same(succ,wf.successors(j),i,j)
            wf.predecessors(j).clear()
            wf.successors(j).append(-1)
            f.same(pred,wf.predecessors(j),i,j)
            f.same(succ,wf.successors(j),i,j)
        first=topological_order(wf)
        topological_order(wf).reverse()
        f.same(first,topological_order(wf),"order")
        if i==0:
            wf.edges.reverse()
        if i==1:
            wf.edges[:]=[(0,1),(1,2),(2,3)]
        if i==2:
            wf.edges=[(3,2),(2,1),(1,0)]
        if i==3:
            wf.edges.clear()
            wf.tasks=dict.fromkeys(reversed(wf.tasks))
    count=0
    for seed in (0,2026,37):
        for low,high in ((0.8,1.2),(0.9,1.1)):
            for a in range(10):
                for b in range(a+1,25):
                    rng=np.random.default_rng((seed,a,b))
                    expected=(float(rng.uniform(low,high)),float(rng.uniform(low,high)))
                    for _ in range(2):
                        f.same(expected,pair_factors(seed,a,b,low,high),seed,a,b)
                        count+=1
    print("controls",count,flush=True)
    return count


@lru_cache(maxsize=6)
def reference(name):
    return {key(name,r):r for r in read(F/(name+".csv"))}


def key(name,r):
    fields={"sample":("method","draw"),"archive":("iid","seq"),
            "trajectory":("iid","method"),"construct":("iid","method"),
            "frozen2":("iid","rep")}
    return tuple(str(r[k]) for k in fields[name])


def worker(job):
    name,task=job
    call={"sample":sample.one_sample,"archive":f.one_e,"trajectory":tr.one,
          "construct":construct.one,"frozen2":f.one_frozen}[name]
    # Replay both versions under the original F driver. For full verify
    # comparisons additionally restore the old scans and uncached perturbations
    # on the v1 side. The workflow itself is local to each comparison.
    original=f.evaluate
    def evaluate(inst,sol,cfg):
        if cfg.get("verifier_impl")=="v1.1":
            return original(inst,sol,cfg)
        with ExitStack() as stack:
            stack.enter_context(patch.object(Workflow,"predecessors",
                lambda wf,t:[i for i,j in wf.edges if j==t]))
            stack.enter_context(patch.object(Workflow,"successors",
                lambda wf,t:[j for i,j in wf.edges if i==t]))
            stack.enter_context(patch("gcnalns.data.links.pair_factors",pair_factors.__wrapped__))
            return original(inst,sol,cfg)
    with patch.object(f,"evaluate",evaluate):
        row,=call(task)
    k=key(name,row)
    ref=reference(name)[k]
    for field,val in row.items():
        if field in ("A_seconds","B_seconds","speedup"):
            continue
        if isinstance(val,float):
            f.same(float(ref[field]),val,k,field)
        else:
            f.same(ref[field],str(val) if val is not None else "",k,field)
    return [row]


def main():
    f.OUT=G
    summary=dict(pair_checks=controls())
    f.frozen.check_configs()
    old,_=f.frozen.panel()
    jobs=tr.jobs()
    for name,total,source in [
        ("archive",3458,f.e_jobs),("sample",6400,sample.sample),
        ("frozen2",975,lambda:[(2,x) for x in old]),
        ("construct",240,lambda:[x for x in jobs if x[1] in tr.repair.CONSTRUCTIVE]),
        ("trajectory",360,lambda:jobs)]:
        items=[(name,x) for x in source()]
        check(len(items)==total,name)
        rows=f.run(name,worker,items,total)
        check(len({key(name,r) for r in rows})==total,name)
        summary[name]=len(rows)
        if name in ("archive","sample"):
            summary[name+"_scenarios"]=sum(x["scenarios"] for x in rows)
        if name=="trajectory":
            summary["records"]=sum(x["records"] for x in rows)
    write_json(G/"regression.json",summary)


if __name__=="__main__":
    main()
