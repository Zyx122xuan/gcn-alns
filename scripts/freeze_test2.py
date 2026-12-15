"""Build the sealed second temporal holdout, without running solver evaluation."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gcnalns.config import load_config
from gcnalns.data.real_inputs import CACHE,base_case,cases,apply_scenario
from gcnalns.data.instance_builder import instance_to_dict
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import content_hash,file_hash,instance_record,assert_disjoint
from scripts.real_protocol3 import load_v3,ROOT,PROTOCOL3
from tools.prepare_real import save_once

OUT=Path("data/protocols/real_v1_test2")
AUDIT=ROOT/"redesign"


def encode(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()


def main():
    if (OUT/"sealed.json").exists():
        raise SystemExit("test2 is already sealed")
    old=load_v3()
    cfg=load_config(ROOT/"p5/real_config.yaml")
    lock=load_json(ROOT/"p5/frozen.json")
    manifest=load_json(CACHE.with_name("alibaba_manifest.json"))
    if manifest["cache_sha256"]!=lock["cache"] or file_hash(CACHE)!=lock["cache"]:
        raise ValueError("Changed resource source")
    trace=cfg.get("real_v1.trace")
    if manifest["config"]!=trace or trace["selection"]!="evenly_spaced_by_time":
        raise ValueError("Changed window rule")
    windows=pd.read_csv(CACHE.with_name("alibaba_windows.csv"))
    chosen={}
    eligible={}
    for tier in cfg["scales"]["load_levels"]:
        ids=sorted(windows.loc[(windows.tier==tier)&(windows.role=="unused")&
                               (windows.eligible>=trace["min_machines"]),"window"].tolist())
        eligible[tier]=len(ids)
        if len(ids)<trace["windows_per_tier"]:
            raise ValueError("Insufficient unused windows")
        positions=np.rint(np.linspace(0,len(ids)-1,trace["windows_per_tier"])).astype(int)
        chosen[tier]=[int(ids[i]) for i in positions[-cfg.get("real_v1.protocol.windows.test"):]]
    flat=sum(chosen.values(),[])
    df=pd.read_parquet(CACHE,filters=[("window","in",flat),("reason","==","eligible")])
    pools={int(k):g.sort_values("machine_id").reset_index(drop=True) for k,g in df.groupby("window")}
    for t,ws in chosen.items():
        for w in ws:
            p=pools[w]
            if (len(p)<trace["min_machines"] or not p.tier.eq(t).all() or not p.role.eq("unused").all()
                    or p.machine_id.duplicated().any()):
                raise ValueError("Window preflight failed")
    original={r["iid"]:r for r in old["splits"]["test"]}
    rows=[]
    seeds=set()
    seen=set()
    dimensions=Counter()
    usage=set()
    for k in cases(cfg,"test",chosen):
        k.update(role="test2",seed=k["seed"]+10000)
        base=base_case(cfg,k,pools,manifest,lock["references"],lock["bounds"])
        if base.meta["sampling"]!="cluster" or base.meta["cluster_cap"]!=5:
            raise ValueError("Wrong sampling")
        for tier in lock["selection"]:
            inst=apply_scenario(base,tier,lock)
            oid=inst.iid.replace("test2_","test_",1)
            ref=original[oid]
            raw=load_json(ref["path"])
            m=raw["meta"]
            for field in ("file","sha256","scale","load","rep","sla_scenario","alpha","beta",
                          "r_floor","sampling","cluster_cap","node_options","schedule_order"):
                if inst.meta[field]!=m[field]:
                    raise ValueError("Unmatched "+field)
            if len(raw["nodes"])!=len(inst.continuum.nodes) or oid in seen:
                raise ValueError("Changed composition")
            seen.add(oid)
            seeds.add(k["seed"])
            usage.add(k["window"])
            dimensions[k["scale"]+"_"+k["load"]]+=1
            path=OUT/"instances"/k["scale"]/(inst.iid+".json")
            save_once(path,encode(instance_to_dict(inst)))
            rec=instance_record(path)
            if rec["workflow_sha256"]!=ref["workflow_sha256"]:
                raise ValueError("Workflow mismatch")
            rows.append(rec)
        print("built",len(rows),flush=True)
    if (seen!=set(original) or len(rows)!=150 or len(seeds)!=50 or
            len(set(flat))!=9 or usage!=set(flat) or len({r["resource_sha256"] for r in rows})!=50):
        raise ValueError("Incomplete test2")
    assert_disjoint({"learn":old["splits"]["train"]+old["splits"]["val"],"test2":rows})
    intersections={}
    for role,records in old["splits"].items():
        metas=[load_json(r["path"])["meta"] for r in records]
        counts={f:len({r[f] for r in rows}&{r[f] for r in records}) for f in
                ("iid","sha256","resource_sha256","content_sha256","workflow_sha256")}
        counts["windows"]=len(set(flat)&{m["window"] for m in metas})
        counts["seeds"]=len(seeds&{m["seed"] for m in metas})
        if any(v!=(15 if role=="test" and f=="workflow_sha256" else 0) for f,v in counts.items()):
            raise ValueError("Unexpected overlap")
        intersections[role]=counts
    audit=dict(protocol=old["sha256"],parent=file_hash(PROTOCOL3),frozen_sla=content_hash(lock),
               input_cache=lock["cache"],config=content_hash(cfg.data),windows=chosen,eligible=eligible,
               seeds=sorted(seeds),instances=len(rows),counts=dimensions,overlaps=intersections,
               role="test2",usage="final frozen method only; one evaluation",evaluations=0)
    files=[dict(r,path=Path(r["path"]).relative_to(OUT.resolve()).as_posix()) for r in rows]
    payload=dict(audit=audit,files=files)
    payload["sha256"]=content_hash(payload)
    save_once(OUT/"sealed.json",encode(payload))
    verify=load_json(OUT/"sealed.json")
    if verify.pop("sha256")!=content_hash(verify) or any(file_hash(OUT/r["path"])!=r["sha256"] for r in files):
        raise ValueError("Incomplete freeze")
    save_once(AUDIT/"test2_audit.json",encode(dict(**audit,manifest_sha256=file_hash(OUT/"sealed.json"))))
    print(chosen,dimensions,intersections)


if __name__=="__main__":
    main()
