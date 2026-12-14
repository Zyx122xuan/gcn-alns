"""Shared-DAG study adapter. Use original solver, verifier and result identities."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from time import perf_counter
import json

from gcnalns.experiments.runner import (STOCHASTIC,_load_existing,_check_output_scope,
    _freeze_experiment,_worker_init,_run_one,_record_key,_check_test_model,aggregate)
from gcnalns.utils.io import load_json,save_json,_NpEncoder
from gcnalns.utils.provenance import code_version,content_hash,file_hash
from scripts.real_teacher import WORKERS
from scripts.real_protocol3 import guard,cache,load_v3,MODEL3,V3,SOURCE


def frozen():
    guard()
    lock=load_json(V3/"freeze.json")
    if (file_hash(MODEL3)!=lock["model_sha256"] or lock["code_sha256"]!=SOURCE or
            file_hash(V3/"fixed.yaml")!=lock["selected_config_sha256"] or
            file_hash(str(MODEL3)+".provenance.json")!=lock["provenance_sha256"] or
            lock["w6"]!=.25 or lock["epochs"]!=100 or lock["mode"]!="a2_off"):
        raise ValueError("Changed freeze")
    return lock


def run_panel(out,tag,role,methods,subset,repeats,cfg,ablation=None,suffix=""):
    started=perf_counter()
    lock=frozen()
    if role not in ("val","test") or Path(tag).name!=tag or tag in (".",".."):
        raise ValueError("Invalid scope")
    protocol=load_v3()
    if lock["protocol_sha256"]!=protocol["sha256"]:
        raise ValueError("Changed protocol")
    _check_test_model(MODEL3,protocol)
    entries=[r for r in protocol["splits"][role] if r["iid"] in subset]
    if not entries or len(entries)!=len(subset) or len(set(subset))!=len(subset):
        raise ValueError("Unknown or duplicate subset")
    out=out.resolve()
    cache(out)
    raw=out/"raw_json"
    raw.mkdir(exist_ok=True)
    journal=raw/(tag+".jsonl")
    dest=raw/(tag+".json")
    records=_load_existing(journal,dest)
    _check_output_scope(out,role,protocol["sha256"])
    model=dict(path=str(MODEL3.resolve()),sha256=lock["model_sha256"],
               provenance_sha256=lock["provenance_sha256"]) if "GCN-ALNS" in methods else None
    version=code_version()
    manifest=out/"manifests"/(tag+".json")
    if manifest.exists():
        # Brief-only commits may advance HEAD. Require the identical full src tree.
        previous=load_json(manifest)["code"]
        if previous["sha256"]!=SOURCE or previous["files"]!=version["files"]:
            raise ValueError("Resume code mismatch")
        version=previous
    payload=dict(schema_version=1,tag=tag,config=cfg.data,config_sha256=content_hash(cfg.data),
        code=version,model=model,instances=entries,protocol_sha256=protocol["sha256"],
        evaluation_split=role,algorithms=methods,repeats=repeats,ablation=ablation or {},
        instance_scales=[],algo_label_suffix=suffix)
    fingerprint=_freeze_experiment(out,tag,payload,records)
    done={_record_key(r) for r in records}
    tasks=[]
    expected=set()
    for name in methods:
        for entry in entries:
            ctx=dict(out_dir=str(out),experiment_id=fingerprint,config_sha256=payload["config_sha256"],
                     code_sha256=SOURCE,instance_sha256=entry["sha256"],evaluation_split=role,
                     model_sha256=lock["model_sha256"] if name=="GCN-ALNS" else None,
                     protocol_sha256=protocol["sha256"])
            for rep in range(repeats if name in STOCHASTIC else 1):
                key=(tag,name+suffix,entry["iid"],rep)
                expected.add(key)
                if key not in done:
                    tasks.append((name,name+suffix,entry["path"],rep,ablation,str(MODEL3.resolve()),
                                  cfg.data,tag,ctx))
    if not done<=expected or len(records)!=len(done):
        raise ValueError("Unexpected records")
    print(tag,len(done),"/",len(expected),flush=True)
    if tasks:
        if journal.exists() and journal.stat().st_size:
            with journal.open("rb") as f:
                f.seek(-1,2)
                if f.read()!=b"\n":
                    raise ValueError("Incomplete journal line")
        with journal.open("a",encoding="utf8") as sink, ProcessPoolExecutor(
                WORKERS,initializer=_worker_init) as pool:
            for fut in as_completed([pool.submit(_run_one,t) for t in tasks]):
                r=fut.result()
                sink.write(json.dumps(r,cls=_NpEncoder,ensure_ascii=False)+"\n")
                sink.flush()
                records.append(r)
                if len(records)%25==0:
                    print(tag,len(records),"/",len(expected),round(perf_counter()-started),flush=True)
    if len(records)!=len(expected) or {_record_key(r) for r in records}!=expected:
        raise ValueError("Incomplete panel")
    records.sort(key=_record_key)
    save_json(records,dest)
    if role=="test":
        aggregate(raw,out/"csv")
    return records
