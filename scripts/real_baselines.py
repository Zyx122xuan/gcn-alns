"""Continue the original small journal under its immutable experiment ID, excluding GCN jobs."""
import json
import os
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import time
from gcnalns.config import load_config,_coerce_inf
from gcnalns.experiments.runner import (_run_one,_worker_init,_load_existing,_record_key,
                                        STOCHASTIC,LEGACY_V1_ALGORITHMS as DEFAULT_ALGORITHMS,run_experiment)
from gcnalns.utils.io import save_json,load_json,_NpEncoder
from gcnalns.utils.provenance import content_hash,code_version,file_hash,write_manifest
from gcnalns.data.protocol import load_protocol
from scripts.real_teacher import ROOT,P6,PROTOCOL
from scripts.real_studies import ids

TEST=ROOT/"test"

METHODS=[m for m in DEFAULT_ALGORITHMS if m!="GCN-ALNS"]
WORKERS=12
STATE=ROOT/"logs"/"baseline_status.json"


def resume(scale):
    tag="main_"+scale
    raw=TEST/"raw_json"
    manifest=load_json(TEST/"manifests"/(tag+".json"))
    fingerprint=manifest.pop("experiment_id")
    if (content_hash(manifest)!=fingerprint or manifest["code"]["sha256"]!=code_version()["sha256"]
            or manifest["protocol_sha256"]!=load_protocol(PROTOCOL)["sha256"]
            or set(e["iid"] for e in manifest["instances"])!=set(ids(scale))
            or not set(METHODS)<=set(manifest["algorithms"])
            or manifest["repeats"]!=10 or manifest["config"]["alns"]["max_iter"]!=1000):
        raise ValueError("Historical execution scope changed")
    cfg=_coerce_inf(manifest["config"])
    journal=raw/(tag+".jsonl")
    rows=_load_existing(journal,raw/(tag+".json"))
    if any(r["algorithm"] not in METHODS or r["experiment_id"]!=fingerprint or
           file_hash(TEST/r["solution_path"])!=r["solution_sha256"] for r in rows):
        raise ValueError("Unexpected historical record")
    done={_record_key(r) for r in rows}
    tasks=[]
    for method in METHODS:
        for entry in manifest["instances"]:
            for rep in range(10 if method in STOCHASTIC else 1):
                if (tag,method,entry["iid"],rep) in done:
                    continue
                ctx=dict(out_dir=str(TEST.resolve()),experiment_id=fingerprint,
                         config_sha256=manifest["config_sha256"],code_sha256=manifest["code"]["sha256"],
                         instance_sha256=entry["sha256"],model_sha256=None,evaluation_split="test",
                         protocol_sha256=manifest["protocol_sha256"])
                tasks.append((method,method,entry["path"],rep,None,None,cfg,tag,ctx))
    print("Baseline restart",len(done),"remaining",len(tasks),flush=True)
    with journal.open("a",encoding="utf8") as f, ProcessPoolExecutor(WORKERS,initializer=_worker_init) as pool:
        for future in as_completed([pool.submit(_run_one,t) for t in tasks]):
            rec=future.result()
            f.write(json.dumps(rec,cls=_NpEncoder,ensure_ascii=False)+"\n")
            f.flush()
            rows.append(rec)
            if len(rows)%20==0:
                print(tag,len(rows),flush=True)
    if len(rows)!=len(ids(scale))*40:
        raise ValueError("Incomplete baseline runs")
    save_json(rows,raw/(tag+".json"))


def main():
    started=time.time()
    cfg=load_config(P6/"a2_on.yaml")
    out=dict(pid=os.getpid(),started=started,workers=WORKERS,excluded=["GCN-ALNS"])
    write_manifest(dict(**out,stage="small"),STATE)
    resume("small")
    write_manifest(dict(**out,stage="medium"),STATE)
    if (TEST/"manifests/main_medium.json").exists():
        resume("medium")
    else:
        rows=run_experiment(None,TEST,cfg,algorithms=METHODS,repeats=10,workers=WORKERS,
                            max_iter=1000,protocol_path=PROTOCOL,split="test",instance_ids=ids("medium"),
                            tag="main_medium")
        if len(rows)!=1200:
            raise ValueError("Incomplete medium baseline runs")
    write_manifest(dict(**out,stage="complete",seconds=time.time()-started),STATE)


if __name__=="__main__":
    main()
