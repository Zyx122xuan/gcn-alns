"""V3 shares exactly five graphs within learning, without sharing test graphs."""
from itertools import combinations
from pathlib import Path
import json
import subprocess
import yaml

from gcnalns.config import load_config
from gcnalns.data.instance_builder import instance_to_dict
from gcnalns.data.protocol import load_protocol as original_protocol
from gcnalns.data.real_inputs import read_pools, cases, base_case, apply_scenario
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import (assert_disjoint, code_version, content_hash, file_hash,
                                      instance_record, write_manifest)
from scripts.real_teacher import ROOT, P6, PROTOCOL
from tools.prepare_real import save_once

V3=P6/"v3"
PLAN=P6/"PLAN3_ZH.md"
PROTOCOL3=Path("data/protocols/real_v1_gcn3/protocol.json")
MODEL3=V3/"gcn_model.pt"
DATA3=Path("data/real/teacher_v3")
SOURCE="4d0e485114281fbf2e62e78d11664ec6f06bfff590052ec174f7e861e5453fc5"
FILES={"CyberShake_30.xml","Epigenomics_24.xml","Sipht_30.xml","Montage_25.xml","Inspiral_30.xml"}


def guard():
    if code_version()["sha256"]!=SOURCE:
        raise ValueError("Changed src fingerprint")
    committed=subprocess.check_output(["git","show","4125c5ae:"+PLAN.as_posix()])
    if committed!=PLAN.read_bytes().replace(b"\r\n",b"\n"):
        raise ValueError("Pre-registration changed")
    for name in ("small","medium"):
        base=load_json(ROOT/f"test/manifests/main_{name}.json")
        if base["code"]["sha256"]!=SOURCE:
            raise ValueError("Unpaired baseline code")


def cache(folder):
    folder.mkdir(parents=True,exist_ok=True)
    save_once(folder/".gitignore",b"*\n")


def keys(cfg,role,windows):
    # Reproduce all old graph-window pairs, then add the complementary graphs.
    other="val" if role=="train" else "train"
    for origin,delta in [(role,0),(other,1000)]:
        for k in cases(cfg,origin,windows):
            seed=k["seed"]+(10000 if role=="val" else 0)-(10000 if origin=="val" else 0)+delta
            for draw in (range(3) if role=="train" else range(1)):
                yield dict(k,role=role,seed=seed+draw*100000),draw


def audit(splits,original):
    if splits["test"]!=original["splits"]["test"]:
        raise ValueError("Test set differs from P5")
    assert_disjoint({"learning":splits["train"]+splits["val"],"test":splits["test"]})
    summary={}
    fields={}
    for role,count,graphs,hours,snapshots in [("train",810,5,18,270),("val",135,5,9,45),("test",150,15,9,50)]:
        rows=splits[role]
        meta=[load_json(r["path"])["meta"] for r in rows]
        fields[role]={k:{r[k] for r in rows} for k in
                      ("iid","workflow_sha256","content_sha256","resource_sha256")}
        fields[role].update({k:{m[k] for m in meta} for k in ("file","sha256","window","seed")})
        f=fields[role]
        allowed=set(sum(original["manifest"]["metadata"]["windows"][role].values(),[]))
        if (len(rows)!=count or len(f["iid"])!=count or len(f["workflow_sha256"])!=graphs
                or len(f["sha256"])!=graphs or len(f["window"])!=hours or f["window"]!=allowed
                or len(f["seed"])!=snapshots or len(f["resource_sha256"])!=snapshots
                or any(m["role"]!=role for m in meta)):
            raise ValueError("Unexpected counts or boundaries for "+role)
        if role!="test":
            if f["file"]!=FILES:
                raise ValueError("Wrong learning workflows")
            from collections import Counter
            coverage=Counter((m["file"],m["window"],m["sla_scenario"]) for m in meta)
            if len(coverage)!=5*hours*3 or set(coverage.values())!={3 if role=="train" else 1}:
                raise ValueError("Unbalanced DAG/window/SLA coverage")
        summary[role]=dict(instances=count,graphs=graphs,hours=sorted(f["window"]),snapshots=snapshots,
                           seeds=sorted(f["seed"]),files=sorted(f["file"]))
    overlaps={}
    for a,b in combinations(("train","val","test"),2):
        common={k:len(v&fields[b][k]) for k,v in fields[a].items()}
        if any(n!=(5 if b=="val" and k in {"file","sha256","workflow_sha256"} else 0)
               for k,n in common.items()):
            raise ValueError(f"Unexpected {a}/{b} overlap {common}")
        overlaps[a+"_"+b]=common
    return dict(groups=summary,intersections=overlaps,test_sha256_unchanged=150,
                code_sha256=SOURCE,parent=original["sha256"])


def load_v3():
    guard()
    saved=load_json(PROTOCOL3)
    digest=saved.pop("sha256")
    if digest!=content_hash(saved) or saved["plan"]!=file_hash(PLAN):
        raise ValueError("V3 manifest changed")
    splits={}
    for role,rows in saved["splits"].items():
        splits[role]=[]
        for r in rows:
            rec=instance_record(PROTOCOL3.parent/r["path"])
            if any(rec[k]!=v for k,v in r.items() if k!="path"):
                raise ValueError("Changed instance "+r["iid"])
            splits[role].append(rec)
    check=audit(splits,original_protocol(PROTOCOL))
    if check!=saved["audit"]:
        raise ValueError("Changed boundaries")
    return dict(sha256=digest,splits=splits,manifest=saved)


def prepare():
    guard()
    cfg=load_config(ROOT/"p5/real_config.yaml")
    parent=original_protocol(PROTOCOL)
    meta=parent["manifest"]["metadata"]
    lock=load_json(ROOT/"p5/frozen.json")
    if (parent["sha256"]!=load_json(P6/"selection.json")["protocol_sha256"]
            or content_hash(cfg.data)!=meta["config_sha256"] or content_hash(lock)!=meta["frozen_sha256"]):
        raise ValueError("Original protocol changed")
    splits={"test":parent["splits"]["test"]}
    for role in ("train","val"):
        windows=meta["windows"][role]
        pools,manifest=read_pools(cfg,windows)
        if manifest["cache_sha256"]!=lock["cache"]:
            raise ValueError("P3 cache changed")
        rows=[]
        for key,draw in keys(cfg,role,windows):
            base=base_case(cfg,key,pools,manifest,lock["references"],lock["bounds"])
            for tier in lock["selection"]:
                inst=apply_scenario(base,tier,lock)
                if draw:
                    inst.meta.update(augmentation=draw,parent_iid=inst.iid)
                    inst.iid=inst.iid.removesuffix("_real")+f"_draw{draw}_real"
                path=PROTOCOL3.parent/role/(inst.iid+".json")
                save_once(path,json.dumps(instance_to_dict(inst),separators=(",",":"),allow_nan=False).encode())
                rows.append(instance_record(path))
        splits[role]=sorted(rows,key=lambda x:x["iid"])
        prior={r["iid"]:r["content_sha256"] for r in parent["splits"][role]}
        if not prior.items()<={r["iid"]:r["content_sha256"] for r in rows}.items():
            raise ValueError("Original learning inputs changed")
        print(role,len(rows),flush=True)
    checked=audit(splits,parent)
    relative={k:[dict(r,path=Path(r["path"]).resolve().relative_to(PROTOCOL3.parent.resolve()).as_posix()
                  if k!="test" else "../real_v1/"+Path(r["path"]).relative_to(PROTOCOL.parent.resolve()).as_posix())
                  for r in rows] for k,rows in splits.items()}
    data=dict(schema="shared-workflows-v3",plan=file_hash(PLAN),splits=relative,audit=checked)
    data["sha256"]=content_hash(data)
    save_once(PROTOCOL3,json.dumps(data,ensure_ascii=False,separators=(",",":")).encode())
    cfg["insert_cost"]["w6"]=.25
    cfg["gcn"].update(mode_loss_weight=0.,model_path=MODEL3.as_posix())
    save_once(V3/"fixed.yaml",yaml.safe_dump(cfg.data,sort_keys=False).encode())
    check=load_v3()
    write_manifest(dict(**checked,protocol_sha256=check["sha256"],config=file_hash(V3/"fixed.yaml")),
                   V3/"audit.json")
    print(checked["intersections"],flush=True)


if __name__=="__main__":
    prepare()
