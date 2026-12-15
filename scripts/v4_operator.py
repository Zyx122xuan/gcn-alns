"""Validation only. Compare cached ALNS with/without adaptive worst-node removal."""
from collections import Counter
import time

import pandas as pd

from gcnalns.algorithms.alns.operators import congested_tasks
from gcnalns.algorithms.alns.solver import deployment_key
from gcnalns.core.model import Solution
from gcnalns.core.recovery import verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory
from gcnalns.utils.provenance import code_version,content_hash,file_hash,write_manifest
from gcnalns.utils.io import load_json
from scripts.diagnose_chain import label
from scripts.v4_cache import CACHE,OUT,validation,setup,measure,run_tasks

FOLDER=OUT/"operator"
TAGS=("congested","worst_node")


class Observe:
    """Capture only pre-destroy inputs. Score them offline after timed evaluation."""
    def __init__(self):
        self.used=Counter()
        self.records=[]
        self.miss_s=0.
        self.hit_s=0.
        self.record_s=0.
        self.rank_s=0.
        self.rank_n=0

    def __call__(self,scheduler):
        original=scheduler._destroy
        check=scheduler._verify_deployment
        def monitor(inst,sol,fac,base):
            count=scheduler.verification_misses
            t=time.perf_counter()
            result=check(inst,sol,fac,base)
            self.last_s=time.perf_counter()-t
            if scheduler.verification_misses!=count:
                self.miss_s+=self.last_s
            else:
                self.hit_s+=self.last_s
            self.last_result=result
            return result
        def observe(name,inst,sol,fac,score):
            self.used[name]+=1
            if name not in TAGS:
                return original(name,inst,sol,fac,score)
            start=time.perf_counter()
            snapshot=Solution(placement=dict(sol.placement),mode=dict(sol.mode))
            t=time.perf_counter()
            removed=original(name,inst,sol,fac,score)
            end=time.perf_counter()
            selected=name=="worst_node"
            node,n=scheduler.last_worst_node if selected else (None,0)
            if selected and node is not None:
                self.rank_n+=1
                self.rank_s+=end-t-self.last_s
            self.records.append((name,snapshot,tuple(removed),node,n,
                                 self.last_result if selected else None))
            self.record_s+=t-start+time.perf_counter()-end
            return removed
        scheduler._destroy=observe
        scheduler._verify_deployment=monitor


def score(observer,inst,cfg):
    fac=get_factory(inst,cfg)
    known={}
    data={tag:Counter() for tag in TAGS}
    sizes=Counter()
    for name,sol,removed,node,count,result in observer.records:
        key=deployment_key(sol)
        if key not in known:
            base=compute_schedule(inst,sol,fac,cfg)
            if result is None:
                result=verify(inst,sol,fac,cfg,base)
            flags=label(inst,sol,base,result,fac,cfg)
            worst=0
            for item in flags["worst"]:
                if item["attributed"]:
                    worst|=item["mask"]
            known[key]=(flags["late"],flags["missing"],flags["bits"],worst)
        late,missing,bits,worst=known[key]
        c=data[name]
        c["selected"]+=1
        if name=="worst_node":
            if node is None:
                c["fallback"]+=1
            else:
                sizes[count]+=1
                if not removed or not all(node in sol.placement[i] for i in removed):
                    raise AssertionError("Removed a task outside the selected host")
        if late or missing or not bits:
            c["excluded"]+=1
            continue
        c["active_states"]+=1
        original=congested_tasks(inst,sol,len(removed))
        if len(original)!=len(removed) or (name=="congested" or node is None) and tuple(original)!=removed:
            raise ValueError("Congested control differs")
        for prefix,group in [("",removed),("shadow_",original)]:
            def hits(mask):
                return sum((mask>>int(i))&1 for i in group)
            c[prefix+"draws"]+=len(group)
            c[prefix+"hits"]+=hits(bits)
            c[prefix+"worst_hits"]+=hits(worst)
            c[prefix+"any"]+=int(hits(bits)>0)
            if node is not None:
                c[prefix+"targeted_draws"]+=len(group)
                c[prefix+"targeted_hits"]+=hits(bits)
    return data,dict(sizes)


def run_one(entry,rep,enabled):
    observer=Observe()
    row,scheduler=measure(entry,"ALNS",rep,True,dict(worst_node_removal=enabled),observer)
    # Drop wrappers, including their bound-method references, before offline replay.
    del scheduler._destroy,scheduler._verify_deployment
    from gcnalns.data.instance_builder import load_instance
    inst=load_instance(entry["path"],scheduler.cfg)
    stats,sizes=score(observer,inst,scheduler.cfg)
    if not enabled:
        old=load_json(CACHE/"runs"/f"{entry['iid']}_ALNS_{rep}.json")["rows"]
        baseline=next(r for r in old if r["cache"])
        if any(row[key]!=baseline[key] for key in ("solution","cost","rmax","feasible","c_base")):
            raise ValueError("Unexpected change to ordinary ALNS")
    return dict(**row,enabled=enabled,snapshot_s=observer.record_s,miss_s=observer.miss_s,
                hit_s=observer.hit_s,rank_s=observer.rank_s,rank_n=observer.rank_n,
                iterations=sum(observer.used.values()),frequency=dict(observer.used),sizes=sizes,stats=stats)


def pair(task):
    entry,rep,first=task
    path=FOLDER/"runs"/f"{entry['iid']}_{rep}.json"
    if not path.exists():
        write_manifest(dict(rows=[run_one(entry,rep,k) for k in (first,not first)]),path)
    rows=load_json(path)["rows"]
    if {x["enabled"] for x in rows}!={True,False} or len(rows)!=2:
        raise ValueError("Incomplete pair")
    for x in rows:
        if (x["iid"]!=entry["iid"] or x["rep"]!=rep or content_hash(x.pop("deployment"))!=x["solution"]
                or not x["cache"] or x["finals"]!=1):
            raise ValueError("Invalid pair")
    return rows


def summarize(rows,manifest):
    if len(rows)!=1350 or code_version()["sha256"]!=manifest["spec"]["source"]:
        raise ValueError("Incomplete evaluation")
    counts=Counter()
    ops=[]
    for r in rows:
        if r["enabled"]:
            counts.update({int(k):v for k,v in r["sizes"].items()})
        for name in TAGS:
            stats=r["stats"][name]
            if r["frequency"].get(name,0)!=stats.get("selected",0):
                raise ValueError("Incorrect operator counts")
            ops.append(dict(iid=r["iid"],rep=r["rep"],enabled=r["enabled"],operator=name,
                            iterations=r["iterations"],**stats))
    d=pd.DataFrame(rows).drop(columns=["stats","sizes","frequency"]).sort_values(["iid","rep","enabled"])
    table=pd.DataFrame(ops).fillna(0).sort_values(["iid","rep","enabled","operator"])
    d.to_csv(FOLDER/"runs.csv",index=False)
    table.to_csv(FOLDER/"actions.csv",index=False)
    a=d[~d.enabled]
    b=d[d.enabled]
    pairs=a.merge(b,on=["iid","rep"],suffixes=("_a","_b"),validate="one_to_one")
    if len(pairs)!=675:
        raise ValueError("Wrong matched size")
    both=pairs[pairs.feasible_a & pairs.feasible_b]
    stats=table.groupby(["enabled","operator"]).sum(numeric_only=True)
    info=dict(seconds=time.time()-manifest["started"],source=code_version()["sha256"],
              baseline=int(a.feasible.sum()),augmented=int(b.feasible.sum()),both=len(both),
              baseline_cost=both.cost_a.mean(),augmented_cost=both.cost_b.mean(),
              baseline_seconds=a.seconds.mean(),augmented_seconds=b.seconds.mean(),
              sizes=dict(sorted(counts.items())),actions_sha256=file_hash(FOLDER/"actions.csv"),
              runs_sha256=file_hash(FOLDER/"runs.csv"))
    write_manifest(info,FOLDER/"summary.json")
    print(info,flush=True)
    print(stats.to_string(),flush=True)


def main():
    check=load_json(CACHE/"acceptance.json")
    if check["mismatches"] or check["pairs"]!=1350 or check["pairs_sha256"]!=file_hash(CACHE/"pairs.csv"):
        raise ValueError("Cache acceptance required")
    entries=validation()
    manifest=setup(FOLDER,entries,"worst_node")
    script=FOLDER/"driver.json"
    fingerprint=dict(benchmark=file_hash(__file__),labels=file_hash("scripts/diagnose_chain.py"))
    if script.exists() and load_json(script)!=fingerprint:
        raise ValueError("Changed measurement script")
    write_manifest(fingerprint,script)
    tasks=[(e,r,bool((i+r)%2)) for i,e in enumerate(entries) for r in range(5)]
    pairs=run_tasks(tasks,pair)
    summarize([r for pair_rows in pairs for r in pair_rows],manifest)


if __name__=="__main__":
    main()
