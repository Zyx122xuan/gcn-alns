"""Train the two registered candidates and freeze the winner on validation only."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from gcnalns.config import load_config
from gcnalns.data.protocol import load_protocol
from gcnalns.experiments.runner import run_experiment, _check_test_model
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import code_version,file_hash,write_manifest
from scripts.real_teacher import P6,ROOT,DATA,PROTOCOL,WORKERS


def choose(records):
    counts = {}
    pairs = None
    for name, rows in records.items():
        keys = {(r["iid"],r["rep"]) for r in rows}
        if len(keys)!=len(rows) or (pairs is not None and keys!=pairs):
            raise ValueError("Unmatched validation sample")
        if any(r["evaluation_split"]!="val" for r in rows):
            raise ValueError("Non-validation sample")
        pairs = keys
        counts[name] = sum(bool(r["feasible"]) for r in rows)
    return ("a2_on" if counts["a2_on"]>counts["a2_off"] else "a2_off"), counts


def learn():
    protocol = load_protocol(PROTOCOL)
    out=ROOT/"gcn_model.pt"
    if (P6/"selection.json").exists():
        _check_test_model(out,protocol)
        if file_hash(out)!=load_json(P6/"selection.json")["model_sha256"]:
            raise ValueError("Model changed")
        return
    teacher = load_json(P6/"teacher.json")
    if file_hash(DATA/"dataset.pkl")!=teacher["sha256"]:
        raise ValueError("Teacher checkpoint changed")
    paths, times = {}, {}
    for name in ("a2_off","a2_on"):
        dest=ROOT/"models"/(name+".pt")
        paths[name]=dest
        receipt=P6/(name+"_training.json")
        if not receipt.exists():
            t=time.time()
            subprocess.run([sys.executable,"-u","-m","gcnalns.gcn.train","--data",str(DATA),
                            "--out",str(dest),"--config",str(P6/(name+".yaml")),"--device","cuda:0"],
                           check=True)
            write_manifest(dict(seconds=time.time()-t,sha256=file_hash(dest)),receipt)
        if file_hash(dest)!=load_json(receipt)["sha256"]:
            raise ValueError("Candidate changed")
        _check_test_model(dest,protocol)
        times[name+"_training"]=load_json(receipt)["seconds"]
    records={}
    for name in ("alns","a2_off","a2_on"):
        t=time.time()
        cfg=load_config(P6/(("a2_off" if name=="alns" else name)+".yaml"))
        records[name]=run_experiment(None,ROOT/"validation",cfg,
                algorithms=["ALNS" if name=="alns" else "GCN-ALNS"],repeats=5,
                model_path=paths.get(name),tag="val_"+name,workers=WORKERS,max_iter=1000,
                protocol_path=PROTOCOL,split="val",skip_missing_gcn=False)
        if len(records[name])!=len(protocol["splits"]["val"])*5:
            raise ValueError("Incomplete panel")
        times[name+"_validation"]=time.time()-t
    winner, counts=choose(records)
    for suffix in ("",".provenance.json"):
        src=Path(str(paths[winner])+suffix)
        dst=Path(str(out)+suffix)
        if dst.exists() and file_hash(dst)!=file_hash(src):
            raise ValueError("Existing selection differs")
        shutil.copy2(src,dst)
    _check_test_model(out,protocol)
    n=len(records[winner])
    elapsed=time.time()-teacher["started"]
    result=dict(selected=winner,feasible=counts,n=n,seconds=elapsed,workers=WORKERS,times=times,
                protocol_sha256=protocol["sha256"],model_sha256=file_hash(out),
                code_sha256=code_version()["sha256"],teacher_sha256=teacher["sha256"],
                validation_hashes={k:file_hash(ROOT/"validation/raw_json"/f"val_{k}.json") for k in records})
    print(result,flush=True)
    rates="\n".join(f"| {name} | {k} / {n} | {k/n:.2%} |" for name,k in counts.items())
    report=f"""# P6 训练与选模简报

从 {teacher['inputs']} 个训练或验证输入中获得 {teacher['counts']['train']} 个训练示范、{teacher['counts']['val']} 个验证示范。测试示范为零。教师阶段耗时 {teacher['seconds']/60:.2f} 分钟。
两种配置均在 CUDA 训练，每个验证实例运行 5 次，使用全部验证实例并按相同种子配对。

|配置|通过|可行率|
|---|---:|---:|
{rates}

按预登记规则选中 {winner}。模型 SHA-256 为 `{result['model_sha256']}`。
阶段历时 {elapsed/3600:.3f} 小时，验证并发 {WORKERS}。剩余预算约 1900 进程小时，按理想并发折算约 136 小时，待大规模探针后重新估计。
"""
    (P6/"REPORT_ZH.md").write_text(report,encoding="utf8")
    write_manifest(result,P6/"selection.json")


if __name__=="__main__":
    learn()
