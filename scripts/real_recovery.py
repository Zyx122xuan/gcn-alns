"""Read-only deployment replay and domain-fault augmentation with per-run checkpoints."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import json
from pathlib import Path
import math

import pandas as pd

from gcnalns.config import Config,_coerce_inf
from gcnalns.core.model import Solution
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.core.fault_set import build_domain_faults
from gcnalns.core.recovery import verify,simulate_fault
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.eval.metrics import fault_metrics
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import file_hash,content_hash
from scripts.real_teacher import WORKERS
from scripts.real_studies import TEST,main_frame

OLD=Path("results/independent_v1/test")


@lru_cache(maxsize=32)
def context(root,tag):
    meta=load_json(root/"manifests"/(tag+".json"))
    return (Config(_coerce_inf(meta["config"])),meta["ablation"],
            {x["iid"]:x for x in meta["instances"]},meta["experiment_id"])


def replay(args):
    root,row,domains=args
    cfg,ablation,entries,experiment=context(root,row["tag"])
    solution=root/row["solution_path"]
    entry=entries[row["iid"]]
    if (file_hash(solution)!=row["solution_sha256"] or file_hash(entry["path"])!=entry["sha256"]
            or row["instance_sha256"]!=entry["sha256"] or row["experiment_id"]!=experiment):
        raise ValueError("Changed replay input")
    inst=load_instance(entry["path"],cfg)
    saved=load_json(solution)
    sol=Solution(**{k:{int(i):v for i,v in saved[k].items()} for k in ("placement","mode","order")},
                 meta=saved["meta"])
    factory=get_factory(inst,cfg)
    base=compute_schedule(inst,sol,factory,cfg)
    rec=dict(iid=row["iid"],tag=row["tag"],rep=row["rep"],algorithm=row["algorithm"],
             solution_sha256=row["solution_sha256"],scale=row["scale"])
    if not domains:
        res=verify(inst,sol,factory,cfg,base,ablation)
        return dict(**rec,**fault_metrics(res),matches_original=(
            math.isclose(base.cmax,row["c_base"],abs_tol=1e-9) and
            math.isclose(res.r_max,row["r_max"],abs_tol=1e-9) and res.feasible==row["feasible"]))
    faults=build_domain_faults(inst,sol)
    domain_r=max([0.0]+[simulate_fault(inst,sol,base,f,factory,cfg,ablation)-base.cmax for f in faults])
    active=[repl for i,repl in sol.placement.items() if sol.is_active(i)]
    colocated=sum(len({inst.continuum.nodes[k].fault_domain for k in repl})<len(repl)
                  for repl in active)
    return dict(**rec,single=row["feasible"],augmented=row["feasible"] and domain_r<=row["r_eff"]+1e-9,
                domains=len(faults),active=len(active),colocated=colocated,r_domain=domain_r)


def checkpoint(items,folder):
    folder.mkdir(parents=True,exist_ok=True)
    def identity(x):
        return content_hash([x[k] for k in ("tag","iid","algorithm","rep","solution_sha256")])
    output={}
    for path in folder.glob("*.json"):
        row=load_json(path)
        output[identity(row)]=row
    keys=[identity(x) for _,x,_ in items]
    if len(set(keys))!=len(items):
        raise ValueError("Duplicate replays")
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        pending={pool.submit(replay,args):k for k,args in zip(keys,items) if k not in output}
        for future in as_completed(pending):
            row=future.result()
            k=pending[future]
            temporary=folder/(k+".tmp")
            temporary.write_text(json.dumps(row),encoding="utf8")
            temporary.replace(folder/(k+".json"))
            output[k]=row
            if len(output)%100==0:
                print(folder.name,len(output),"/",len(items),flush=True)
    return pd.DataFrame([output[k] for k in keys])


def fault_study():
    folder=TEST/"replay"
    old=[(OLD,r,False) for path in sorted((OLD/"raw_json").glob("*.json")) for r in load_json(path)]
    hist=checkpoint(old,folder/"independent_v1")
    hist.to_csv(folder/"independent_v1.csv",index=False)
    d=main_frame()
    cols=[f"{prefix}_{kind}" for kind in ("task","node","link") for prefix in ("r_max","avg_r")]
    stats=d.groupby(["scale","algorithm","iid"])[cols].mean().groupby(level=[0,1]).mean().reset_index()
    return stats,f"历史回放单列 {len(hist)} 份，其中 {int((~hist.matches_original).sum())} 份与旧结果不一致。无该类事件时相应统计留空。"


def domain_study(cfg):
    items=[]
    for tag in ("ablation_Full","ablation_wo_Fault-Domain"):
        items.extend((TEST,row,True) for row in load_json(TEST/"raw_json"/(tag+".json")))
    d=checkpoint(items,TEST/"replay"/"domains")
    cols=["single","augmented","domains","active","colocated"]
    stats=d.groupby(["scale","tag","iid"])[cols].mean().groupby(level=[0,1]).mean().reset_index()
    return stats,"沿用消融的全部配对部署，追加每个已用一级域整体失效的情形。"
