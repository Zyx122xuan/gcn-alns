"""DAG-only CCR. Does not load a solver, protocol split or deployment."""
from pathlib import Path
import numpy as np
import pandas as pd

from gcnalns.config import load_config
from gcnalns.data.dax_parser import parse_with_metadata
from gcnalns.data.synthetic import generate_raw_workflow
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import code_version, file_hash

ROOT=Path("results/real_v1")
OUT=ROOT/"v5/static"
DAX=Path("data/raw/pegasus_dax")
CFG=ROOT/"p6/v3/fixed.yaml"


def measure(name,source,scale,wf,work,edges,cfg):
    bw=np.mean([float(v["bw"]) for v in cfg["links"]["table"].values()])
    calc=sum(work)/cfg["f_std"]
    d=np.asarray(edges,float)
    assert calc>0 and len(d) and min(d)>=0
    q=np.percentile(d,[0,25,50,75,90,95,99,100])
    transfer=d.sum()/bw
    return dict(name=name,source=source,scale=scale,workflow=wf,n=len(work),edges=len(d),
                zeros=int((d==0).sum()),total_mb=d.sum(),bw=bw,calc_s=calc,transfer_s=transfer,
                ccr=transfer/calc,mean=d.mean(),**dict(zip(["min","p25","p50","p75","p90","p95","p99","max"],q)))


def main():
    assert code_version()["sha256"]=="8b6c7eb131b64e4132a5dc72be7215d9adb5da4ce0fd29e5646e64d2c570eab9"
    cfg=load_config(CFG)
    sizes=cfg.get("real_v1.protocol.files")
    labels={"train":"learning","val":"learning","small":"small","medium":"medium","large":"large"}
    rows=[]
    for key,scale in labels.items():
        for filename in sizes[key]:
            raw,meta=parse_with_metadata(DAX/filename)
            work=[x["runtime"]*cfg["f_std"] for x in raw["jobs"].values()]
            d=[raw["files"][e] for e in raw["edges"]]
            row=measure(filename,"DAX",scale,raw["name"],work,d,cfg)
            rows.append(dict(**row,sha=file_hash(DAX/filename),imputed=meta["imputed"]))
    assert len(rows)==20
    for p in sorted((ROOT/"v4/cost/instances").glob("cost_synthetic_*.json")):
        data=load_json(p)
        m=data["meta"]
        raw=generate_raw_workflow(m["workflow_type"],len(data["tasks"]),m["dag_seed"])
        assert raw["edges"]==[tuple(e) for e in data["edges"]]
        work=[x["runtime"]*cfg["f_std"] for x in raw["jobs"].values()]
        assert work==[data["tasks"][str(i)]["workload"] for i in range(len(work))]
        d=[raw["files"][e] for e in raw["edges"]]
        assert d==[data["data"][f"{a},{b}"] for a,b in raw["edges"]]
        row=measure(p.stem,"synthetic",m["scale"],m["workflow_type"],work,d,cfg)
        rows.append(dict(**row,sha=file_hash(p),imputed=False))
    assert len(rows)==50
    OUT.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"dags.csv",index=False)
    agg=df.groupby(["source","scale","workflow"]).agg(n=("ccr","size"),ccr=("ccr","mean"),
        lo=("ccr","min"),hi=("ccr","max"),edge_mean=("mean","mean"),median=("p50","mean"),p90=("p90","mean"))
    agg.to_csv(OUT/"workflows.csv")
    text=["# 第 2 步　DAG 静态通信强度","",
          "只读取 20 张 DAX 的工作量和依赖文件，以及上轮生成的 30 张合成图的静态输入。按各自种子重新生成合成图，逐任务和逐边核对一致。未调用求解器或读取测试求解输出。学习侧小图单列。新扩充样本在此步骤后生成。",
          "", "总计算秒数为 Σ工作量 / f_std，f_std = 1,000。六种非本地层组合的标称带宽 100、50、40、15、10、8 MB/s 等权算术平均为 37.1667 MB/s。总传输秒数为 Σ边数据量 / 平均带宽，CCR = 总传输秒数 / 总计算秒数。同一条边只算一次，所有图用同一带宽，不计固定延迟、同机放置、资源实际分层、带宽扰动或副本。换用另一个统一带宽只会同比缩放 CCR。",
          "", "DAX 采用父输出大小、控制边 0 MB 和已冻结的补全规则。单位 MB，分位数含零值。星号表示存在补全。合成图沿用生成器的边数据量。真实与合成的 large 任务数不同。CCR 不能直接换算成调度成本或可学习收益。",
          "", "## 同类型比较","", "合成列为同类型三张图的等权平均。表中 small 指真实主规模 46–60 个任务，另列的学习图为 24–30 个任务。",
          "", "|类型|真实学习小图|真实 small|真实 medium|真实 large|合成 medium|合成 large|","|---|---:|---:|---:|---:|---:|---:|"]
    order=[("DAX",k) for k in ("learning","small","medium","large")]+[("synthetic",k) for k in ("medium","large")]
    for w in cfg["workflow_types"]:
        text.append("|"+w+"|"+"|".join(f"{agg.loc[(s,k,w),'ccr']:.5g}" for s,k in order)+"|")
    for s,k in order:
        data=df[(df.source==s)&(df.scale==k)]
        text+=["",f"## {s} · {k}","","|图|任务|边|零边|总 MB|均值|P50|P90|P99|最大|计算秒|传输秒|CCR|",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in data.itertuples():
            name=r.name.replace("cost_synthetic_","").removesuffix(".xml")+("＊" if r.imputed else "")
            text.append(f"|{name}|{r.n}|{r.edges}|{r.zeros}|{r.total_mb:.5g}|{r.mean:.4g}|{r.p50:.4g}|{r.p90:.4g}|{r.p99:.4g}|{r.max:.4g}|{r.calc_s:.5g}|{r.transfer_s:.5g}|{r.ccr:.5g}|")
    text+=["","[全部逐图数据及更多分位数](dags.csv) · [按工作流统计](workflows.csv)"]
    (OUT/"STATIC_ZH.md").write_text("\n".join(text)+"\n",encoding="utf8")
    print("\n".join(text[12:17]))
    print(df.groupby(["source","scale"]).ccr.agg(["mean","median","min","max"]))


if __name__=="__main__":
    main()
