"""P6. Checkpoint each train/val demonstration, including no-solution outcomes."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import pickle
import time
import yaml

from gcnalns.config import load_config
from gcnalns.data.protocol import load_protocol
from gcnalns.gcn.dataset import _build_sample_worker, _num_domains
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import code_version,content_hash,file_hash,write_manifest

ROOT = Path("results/real_v1")
P6 = ROOT/"p6"
DATA = Path("data/real/teacher_v1")
PROTOCOL = Path("data/protocols/real_v1/protocol.json")
WORKERS = 14


def save(data,path):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as f:
        pickle.dump(data,f)
    temporary.replace(path)


def main():
    start = time.time()
    decision = load_json(P6/"diagnosis/decision.json")
    if decision["restore"] or 2*decision["unknown"] > decision["nodes"]:
        raise RuntimeError("Protocol or domain revision required")
    protocol = load_protocol(PROTOCOL)
    cfg = load_config(ROOT/"p5/real_config.yaml")
    if content_hash(cfg.data)!=protocol["manifest"]["metadata"]["config_sha256"]:
        raise RuntimeError("Incorrect P5 configuration")
    for name,weight in [("a2_on",.5),("a2_off",0.)]:
        cfg["gcn"].update(mode_loss_weight=weight,model_path=str(ROOT/"gcn_model.pt"))
        dest=P6/f"{name}.yaml"
        text=yaml.safe_dump(cfg.data,sort_keys=False)
        if dest.exists() and dest.read_text(encoding="utf8")!=text:
            raise ValueError("Changed learning config")
        dest.write_text(text,encoding="utf8")
    build_demonstrations(protocol,cfg,DATA,P6,start)


def build_demonstrations(protocol,cfg,folder,out,start):
    version=code_version()
    key=content_hash([version["sha256"],protocol["sha256"],cfg.data])
    cache=folder/key
    cache.mkdir(parents=True,exist_ok=True)
    target=folder/"dataset.pkl"
    if target.exists() and (out/"teacher.json").exists():
        previous=load_json(out/"teacher.json")
        if previous["key"]!=key or file_hash(target)!=previous["sha256"]:
            raise ValueError("Changed teacher inputs")
        print("Existing dataset verified")
        return
    splits=protocol["splits"]
    records=splits["train"]+splits["val"]
    print("teacher",len(records),"workers",WORKERS,flush=True)
    samples={}
    missing=[]
    def collect(iid,s):
        if s is None:
            missing.append(iid)
        else:
            samples[iid]=s
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        pending={}
        for r in records:
            iid=r["iid"]
            p=cache/(iid+".pkl")
            if p.exists():
                collect(iid,pickle.loads(p.read_bytes()))
            else:
                pending[pool.submit(_build_sample_worker,(r["path"],cfg.data,1000,iid))]=p
        for fut in as_completed(pending):
            iid,s=fut.result()
            save(s,pending[fut])
            collect(iid,s)
            print(len(samples)+len(missing),iid,s is not None,round(time.time()-start,2),flush=True)
    split={role:[r["iid"] for r in splits[role] if r["iid"] in samples] for role in ("train","val")}
    split["test"]=[]
    if not split["train"] or not split["val"]:
        raise RuntimeError("Missing feasible training or validation demonstrations")
    data=dict(samples={k:samples[k] for k in sorted(samples)},split=split,num_domains=_num_domains(cfg),
              provenance=dict(protocol_sha256=protocol["sha256"],source_splits=splits,
                              teacher_inputs=records,config=cfg.data,config_sha256=content_hash(cfg.data),
                              code=version,alns_iter=1000))
    save(data,target)
    stats=dict(key=key,started=start,seconds=time.time()-start,workers=WORKERS,sha256=file_hash(target),
               missing=sorted(missing),counts={k:len(v) for k,v in split.items()},inputs=len(records))
    write_manifest(stats,out/"teacher.json")
    print(stats["counts"],stats["seconds"])


if __name__=="__main__":
    main()
