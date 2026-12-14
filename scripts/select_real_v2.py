"""Single pre-registered six-way comparison. Never load solver test files here."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml

from gcnalns.config import load_config
from gcnalns.experiments.runner import _run_one,_worker_init,_load_existing
from gcnalns.utils.io import load_json,save_json,_NpEncoder
from gcnalns.utils.provenance import code_version,content_hash,file_hash,write_manifest,instance_record
from scripts.expand_real_teacher import V2,DATA2,MODEL,PLAN,PROTOCOL2
from scripts.real_teacher import WORKERS
from tools.prepare_real import save_once


OPTIONS=[(m,w) for m in ("a2_on","a2_off") for w in (.25,.50,1.)]
VAL=V2/"validation"


def checked_inputs():
    info=load_json(V2/"inputs.json")
    if file_hash(PLAN)!=info["plan_sha256"]:
        raise ValueError("Pre-registration changed")
    proto=load_json(PROTOCOL2)
    digest=proto.pop("sha256")
    if digest!=content_hash(proto) or digest!=info["protocol_sha256"]:
        raise ValueError("Protocol changed")
    teacher=load_json(V2/"teacher.json")
    if (file_hash(DATA2/"dataset.pkl")!=teacher["sha256"] or teacher["counts"]["test"]!=0
            or teacher["inputs"]!=540 or sum(teacher["counts"].values())+len(teacher["missing"])!=540):
        raise ValueError("Teacher data changed")
    if len(proto["splits"]["train"])!=486 or len(proto["splits"]["val"])!=54:
        raise ValueError("Invalid batch sizes")
    val=[]
    for entry in proto["splits"]["val"]:
        row=instance_record(PROTOCOL2.parent/entry["path"])
        if any(row[k]!=v for k,v in entry.items() if k!="path"):
            raise ValueError("Validation file changed")
        val.append(row)
    return info,teacher,val


def train_once(mode,teacher,info):
    dest=V2/(mode+".pt")
    receipt=V2/(mode+"_training.json")
    if not receipt.exists():
        start=time.time()
        subprocess.run([sys.executable,"-u","-m","gcnalns.gcn.train","--data",str(DATA2),
                        "--out",str(dest),"--config",str(V2/(mode+".yaml")),"--device","cuda:0"],check=True)
        write_manifest(dict(seconds=time.time()-start,sha256=file_hash(dest)),receipt)
    provenance=load_json(str(dest)+".provenance.json")
    training=provenance["training"]
    if (file_hash(dest)!=load_json(receipt)["sha256"] or file_hash(dest)!=provenance["checkpoint_sha256"]
            or training["dataset_sha256"]!=teacher["sha256"] or training["sample_splits"]["test"]
            or training["dataset"]["protocol_sha256"]!=info["protocol_sha256"]):
        raise ValueError("Candidate provenance mismatch")
    return dest


def panel(pool,mode,w,model,info,entries):
    tag=f"val2_{mode}_w{int(100*w):03d}"
    cfg=deepcopy(load_config(V2/(mode+".yaml")).data)
    cfg["insert_cost"]["w6"]=w
    cfg["alns"]["max_iter"]=1000
    workers=WORKERS
    identity=dict(config_sha256=content_hash(cfg),code_sha256=code_version()["sha256"],
                  model_sha256=file_hash(model),protocol_sha256=info["protocol_sha256"],
                  evaluation_split="val")
    fingerprint=content_hash([tag,identity,entries,5])
    raw=VAL/"raw_json"
    raw.mkdir(parents=True,exist_ok=True)
    journal=raw/(tag+".jsonl")
    path=raw/(tag+".json")
    rows=_load_existing(journal,path)
    expected={(r["iid"],i) for r in entries for i in range(5)}
    hashes={r["iid"]:r["sha256"] for r in entries}
    def verify_row(r):
        if (r["experiment_id"]!=fingerprint or r["algorithm"]!="GCN-ALNS" or r["tag"]!=tag
                or any(r[k]!=v for k,v in identity.items()) or hashes[r["iid"]]!=r["instance_sha256"] or
                file_hash(VAL/r["solution_path"])!=r["solution_sha256"]):
            raise ValueError("Invalid validation journal")
    for r in rows:
        verify_row(r)
    done={(r["iid"],r["rep"]) for r in rows}
    if not done<=expected or len(rows)!=len(done):
        raise ValueError("Inconsistent paired seed sets")
    write_manifest(dict(**identity,tag=tag,experiment_id=fingerprint,workers=workers,
                        config=cfg,instances=entries,repeats=5),VAL/"manifests"/(tag+".json"))
    print(tag,len(done),"of 270",flush=True)
    with journal.open("a",encoding="utf8") as sink:
        pending=[]
        for entry in entries:
            context=dict(**identity,instance_sha256=entry["sha256"],out_dir=str(VAL.resolve()),
                         experiment_id=fingerprint)
            for rep in range(5):
                if (entry["iid"],rep) in done:
                    continue
                task=("GCN-ALNS","GCN-ALNS",entry["path"],rep,None,str(model),cfg,tag,context)
                pending.append(pool.submit(_run_one,task))
        for future in as_completed(pending):
            r=future.result()
            verify_row(r)
            sink.write(json.dumps(r,cls=_NpEncoder,ensure_ascii=False)+"\n")
            sink.flush()
            rows.append(r)
            if len(rows)%30==0:
                print(tag,len(rows),"of 270",flush=True)
    if len(rows)!=270 or {(r["iid"],r["rep"]) for r in rows}!=expected:
        raise ValueError("Incomplete validation")
    rows.sort(key=lambda r:(r["iid"],r["rep"]))
    save_json(rows,path)
    costs=[float(r["cost_total"]) for r in rows if r["feasible"]]
    if not all(map(math.isfinite,costs)):
        raise ValueError("Nonfinite feasible cost")
    result=dict(tag=tag,mode=mode,w6=w,passed=len(costs),count=len(rows),
                cost=math.fsum(costs)/len(costs) if costs else None,raw_sha256=file_hash(path),
                process_seconds=sum(r["runtime"]+r["verify_time"] for r in rows))
    write_manifest(result,V2/(tag+".json"))
    return result


def choose(results):
    if [(r["mode"],r["w6"]) for r in results]!=OPTIONS or any(
            r["count"]!=270 or not 0<=r["passed"]<=270 for r in results):
        raise ValueError("Six complete paired candidates required")
    return min(results,key=lambda r:(-r["passed"],r["cost"] if r["cost"] is not None else math.inf))


def select():
    info,teacher,entries=checked_inputs()
    receipt=V2/"selection.json"
    if receipt.exists():
        frozen=load_json(receipt)
        if (file_hash(MODEL)!=frozen["model_sha256"] or
                file_hash(V2/"selected.yaml")!=frozen["selected_config_sha256"]):
            raise ValueError("Frozen result changed")
        return
    models={m:train_once(m,teacher,info) for m in ("a2_on","a2_off")}
    with ProcessPoolExecutor(max_workers=WORKERS,initializer=_worker_init) as pool:
        results=[panel(pool,m,w,models[m],info,entries) for m,w in OPTIONS]
    winner=choose(results)
    mode=winner["mode"]
    cfg=deepcopy(load_config(V2/(mode+".yaml")).data)
    cfg["insert_cost"]["w6"]=winner["w6"]
    save_once(V2/"selected.yaml",yaml.safe_dump(cfg,sort_keys=False).encode())
    for suffix in ("",".provenance.json"):
        src=Path(str(models[mode])+suffix)
        dst=Path(str(MODEL)+suffix)
        if dst.exists() and file_hash(dst)!=file_hash(src):
            raise ValueError("Existing selection differs")
        shutil.copy2(src,dst)
    elapsed=time.time()-teacher["started"]
    diff=winner["passed"]-176
    rows="\n".join("| {} | {:.2f} | {} | {:.2%} | {} |".format(
        r["mode"],r["w6"],r["passed"],r["passed"]/270,
        f"{r['cost']:.6f}" if r["cost"] is not None else "无") for r in results)
    text=f"""# P6 单轮改进简报

教师使用 486 个训练输入与 54 个验证输入，获得 {teacher['counts']['train']} 个训练示范和 {teacher['counts']['val']} 个验证示范。示范中没有测试样本。每组合 54 例各 5 次，迭代上限 1000。

|模式|w6|通过 / 270|可行率|可行运行平均总成本|
|---|---:|---:|---:|---:|
{rows}

已冻结 {mode}、w6={winner['w6']:.2f}。相对 ALNS 176/270，差 {diff/270*100:+.2f} 个百分点。{"超过" if diff>0 else "未超过"}原 ALNS 基准。单轮结束，不再调参。仅两张独立验证图，结果仅用于预注册选择。

预注册提交 `{info['plan_commit'][:8]}`。模型 SHA-256 为 `{file_hash(MODEL)}`。教师耗时 {teacher['seconds']/60:.2f} 分钟，未获得可行示范的输入有 {len(teacher['missing'])} 例，未据此删减验证面板。A2-on 与 A2-off 训练分别耗时 {load_json(V2/'a2_on_training.json')['seconds']:.1f} 秒和 {load_json(V2/'a2_off_training.json')['seconds']:.1f} 秒。

历时 {elapsed/3600:.3f} 小时，教师和验证并发上限 14。后续沿用约 1900 进程小时的规划量级，基线并行完成部分会减少剩余量，三例探针后复核。
"""
    (V2/"REPORT_ZH.md").write_text(text,encoding="utf8")
    write_manifest(dict(**info,selected=mode,w6=winner["w6"],passed=winner["passed"],
                        n=270,alns_passed=176,seconds=elapsed,workers=WORKERS,
                        model_sha256=file_hash(MODEL),code_sha256=code_version()["sha256"],
                        selected_config_sha256=file_hash(V2/"selected.yaml"),results=results),receipt)
    print(text,flush=True)


if __name__=="__main__":
    select()
