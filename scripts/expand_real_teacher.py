"""P6 round two. Only train and validation inputs are opened before model freeze."""
from pathlib import Path
import json
import subprocess
import time
import yaml
from gcnalns.config import load_config
from gcnalns.data.instance_builder import instance_to_dict
from gcnalns.data.protocol import write_protocol
from gcnalns.data.real_inputs import base_case,cases,apply_scenario,read_pools
from gcnalns.utils.provenance import content_hash,file_hash,write_manifest,instance_record
from gcnalns.utils.io import load_json
from scripts.real_teacher import P6,ROOT,PROTOCOL,build_demonstrations
from tools.prepare_real import save_once

V2=P6/"v2"
PLAN=P6/"PLAN2_ZH.md"
PROTOCOL2=PROTOCOL.parent.parent/"real_v1_gcn2/protocol.json"
DATA2=Path("data/real/teacher_v2")
MODEL=V2/"gcn_model.pt"


def parent_records():
    raw=load_json(PROTOCOL)
    digest=raw.pop("sha256")
    if digest!=content_hash(raw) or digest!=load_json(P6/"selection.json")["protocol_sha256"]:
        raise ValueError("Parent protocol mismatch")
    splits={}
    for role,items in raw["splits"].items():
        splits[role]=[]
        for item in items:
            path=(PROTOCOL.parent/item["path"]).resolve()
            rec={**item,"path":str(path)}
            # Test is inherited by reference only. No test instance is opened.
            if role!="test" and instance_record(path)!=rec:
                raise ValueError("Changed learning file")
            splits[role].append(rec)
    return digest,raw["metadata"],splits


def expand(cfg):
    plan_commit=subprocess.check_output(["git","rev-parse","b5950dbc^{commit}"],text=True).strip()
    if subprocess.check_output(["git","show",f"{plan_commit}:{PLAN.as_posix()}"])!=PLAN.read_bytes().replace(b"\r\n",b"\n"):
        raise ValueError("Pre-registration changed")
    parent,metadata,splits=parent_records()
    if content_hash(cfg.data)!=metadata["config_sha256"]:
        raise ValueError("Changed mapping or sampling config")
    lock=load_json(ROOT/"p5/frozen.json")
    if content_hash(lock)!=metadata["frozen_sha256"]:
        raise ValueError("SLA lock mismatch")
    windows=metadata["windows"]["train"]
    pools,m=read_pools(cfg,windows)
    if m["cache_sha256"]!=lock["cache"]:
        raise ValueError("Resource cache changed")
    train={r["iid"]:r for r in splits["train"]}
    for key in cases(cfg,"train",windows):
        for draw in (1,2):
            aug=dict(key,seed=key["seed"]+draw*100000)
            base=base_case(cfg,aug,pools,m,lock["references"],lock["bounds"])
            for tier in lock["selection"]:
                inst=apply_scenario(base,tier,lock)
                ref=train[inst.iid]
                old=load_json(ref["path"])["meta"]
                if (old["window"]!=key["window"] or old["seed"]!=key["seed"] or
                        old["sha256"]!=inst.meta["sha256"] or old["file"]!=key["file"]):
                    raise ValueError("Augmentation outside training")
                inst.meta.update(augmentation=draw,parent_iid=inst.iid)
                inst.iid=inst.iid.removesuffix("_real")+f"_draw{draw}_real"
                path=PROTOCOL2.parent/"train"/(inst.iid+".json")
                save_once(path,json.dumps(instance_to_dict(inst),separators=(",",":"),
                                          allow_nan=False).encode())
                rec=instance_record(path)
                if rec["workflow_sha256"]!=ref["workflow_sha256"]:
                    raise ValueError("Changed training DAG")
                splits["train"].append(rec)
    unique={r["resource_sha256"] for r in splits["train"]}
    if len(splits["train"])!=486 or len(unique)!=162 or len(splits["val"])!=54:
        raise ValueError("Incorrect sample multiplicity")
    roles=metadata["windows"]
    sets={k:set(sum(v.values(),[])) for k,v in roles.items()}
    if len(sets["train"])!=18 or any(sets[a]&sets[b] for a,b in
                                      [("train","val"),("train","test"),("val","test")]):
        raise ValueError("Window leakage")
    info=dict(parent=parent,train=486,val=54,training_resources=len(unique),training_hours=sorted(sets["train"]),
              offsets=[0,100000,200000],plan_commit=plan_commit,plan_sha256=file_hash(PLAN),
              config_sha256=content_hash(cfg.data),schedule_order="ranku",test_unchanged=True)
    payload=write_protocol(PROTOCOL2,splits,info)
    write_manifest(dict(**info,protocol_sha256=payload["sha256"]),V2/"inputs.json")
    print(info,flush=True)
    return dict(sha256=payload["sha256"],splits={k:sorted(splits[k],key=lambda r:r["iid"])
                                               for k in ("train","val")})


def main():
    started=time.time()
    cfg=load_config(ROOT/"p5/real_config.yaml")
    protocol=expand(cfg)
    for name,weight in [("a2_on",.5),("a2_off",0.)]:
        cfg["gcn"].update(mode_loss_weight=weight,model_path=MODEL.as_posix())
        save_once(V2/f"{name}.yaml",yaml.safe_dump(cfg.data,sort_keys=False).encode())
    build_demonstrations(protocol,cfg,DATA2,V2,started)


if __name__=="__main__":
    main()
