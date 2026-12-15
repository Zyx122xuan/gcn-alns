"""One pre-registered fixed-epoch fit, reference validation and the v3 study queue."""
from pathlib import Path
import math
import os
import pickle
import time
import traceback

from gcnalns.config import load_config
from gcnalns.experiments.runner import _check_test_model
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import code_version,content_hash,file_hash,write_manifest
from scripts.real_protocol3 import V3,PLAN,DATA3,MODEL3,SOURCE,load_v3,cache
from scripts.real_teacher import ROOT,WORKERS,build_demonstrations
from scripts.real_runner3 import frozen,run_panel
from scripts.real_studies import STAGES,BRIEFS,run_stage,remaining,jobs
from scripts.real_sequence import commit

STATUS=ROOT/"logs/status3.json"
CONFIG=V3/"fixed.yaml"


def preflight():
    protocol=load_v3()
    audit=load_json(V3/"audit.json")
    cfg=load_config(CONFIG)
    if (file_hash(CONFIG)!=audit["config"] or audit["protocol_sha256"]!=protocol["sha256"]
            or cfg["insert_cost"]["w6"]!=.25 or cfg["gcn"]["mode_loss_weight"]!=0
            or cfg["gcn"]["max_epochs"]!=100 or cfg["schedule"]["order"]!="ranku"):
        raise ValueError("Changed fixed inputs")
    labels=[j[0] for j in jobs("ablation",round3=True)]
    sweep=[j for j in jobs("sensitivity",round3=True) if "w6" in j[0]]
    if (len(labels)!=13 or "ablation_wo_GCN_Mode" in labels or
            [j[-1]["insert_cost.w6"] for j in sweep]!=[0,.25,.5,1,2] or
            any(j[1]!=sweep[0][1] or len(j[1])!=15 or j[3:5]!=(3,1000) for j in sweep)):
        raise ValueError("Changed ablation or sensitivity")
    if not (V3/"budget_before.json").exists():
        write_manifest(dict(scenarios=[remaining(f) for f in (.1,.3,.6)],ablations=labels,
                            excluded_from_holm=["w/o GCN Mode"],guidance=[j[0] for j in sweep]),
                       V3/"budget_before.json")
    return cfg,protocol


def train_final(cfg,protocol):
    # No validation pass or model selection. Use the existing loss and sampler unchanged.
    import numpy as np
    import torch
    from gcnalns.gcn.train import GCNScorer,_to_tensors,_sample_pairs,_instance_loss,save_model
    started=time.time()
    receipt=V3/"freeze.json"
    if receipt.exists():
        frozen()
        _check_test_model(MODEL3,protocol)
        return
    teacher=load_json(V3/"teacher.json")
    path=DATA3/"dataset.pkl"
    if (file_hash(path)!=teacher["sha256"] or teacher["counts"]["test"]!=0 or teacher["inputs"]!=945):
        raise ValueError("Invalid demonstrations")
    data=pickle.loads(path.read_bytes())
    prov=data["provenance"]
    split=data["split"]
    if (prov["protocol_sha256"]!=protocol["sha256"] or prov["code"]["sha256"]!=SOURCE
            or prov["config_sha256"]!=content_hash(cfg.data) or split["test"]
            or set(split["train"]) & set(split["val"]) or
            set(split["train"]+split["val"])!=set(data["samples"])):
        raise ValueError("Incorrect learning data")
    for role in ("train","val"):
        ids={r["iid"] for r in protocol["splits"][role]}
        if not split[role] or not set(split[role])<=ids or len(set(split[role]))!=len(split[role]):
            raise ValueError("Invalid sample assignment")
    seed=int(cfg.get("seeds.gcn_training",2026))
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    dev=torch.device("cuda:0")
    g=cfg["gcn"]
    tens=[_to_tensors(data["samples"][key],dev) for key in split["train"]]
    model=GCNScorer(cfg,data["num_domains"]).to(dev)
    opt=torch.optim.Adam(model.parameters(),lr=float(g["learning_rate"]),weight_decay=float(g["weight_decay"]))
    model.train()
    for epoch in range(1,101):
        steps=0
        for sample in tens:
            pairs=_sample_pairs(sample,int(g["neg_per_pos"]),int(g["batch_size"]),rng)
            if pairs is None:
                continue
            opt.zero_grad()
            loss=_instance_loss(model,sample,*pairs,float(g["rank_loss_weight"]),0.,dev)
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite training loss")
            loss.backward()
            opt.step()
            steps+=1
        if not steps:
            raise ValueError("Empty training epoch")
        if epoch%5==0:
            print("fixed epoch",epoch,"of 100",flush=True)
    training=dict(dataset=prov,sample_splits=split,config=cfg.data,config_sha256=content_hash(cfg.data),
                  code=code_version(),dataset_sha256=teacher["sha256"],epochs=100,
                  optimized_iids=split["train"],validation_passes=0,selection="none")
    meta=dict(num_domains=data["num_domains"],has_mode_head=False,provenance=training)
    save_model(model,meta,cfg,MODEL3)
    _check_test_model(MODEL3,protocol)
    write_manifest(dict(mode="a2_off",w6=.25,epochs=100,seed=seed,code_sha256=SOURCE,
                        protocol_sha256=protocol["sha256"],model_sha256=file_hash(MODEL3),
                        selected_config_sha256=file_hash(CONFIG),plan_sha256=file_hash(PLAN),
                        provenance_sha256=file_hash(str(MODEL3)+".provenance.json"),
                        parent=load_json(V3/"audit.json")["parent"],seconds=time.time()-started,
                        frozen_at=time.time()),receipt)
    frozen()


def paired(rows,subset):
    names=("GCN-ALNS","ALNS")
    expected={(iid,r) for iid in subset for r in range(5)}
    groups={name:{} for name in names}
    for row in rows:
        key=row["iid"],row["rep"]
        group=groups[row["algorithm"]]
        if row["evaluation_split"]!="val" or key in group:
            raise ValueError("Invalid validation scope or duplicate key")
        group[key]=row
    if any(set(group)!=expected for group in groups.values()):
        raise ValueError("Incomplete matched panel")
    if any(groups[names[0]][k]["instance_sha256"]!=groups[names[1]][k]["instance_sha256"] for k in expected):
        raise ValueError("Unpaired inputs")
    matched=[k for k in sorted(expected) if all(t[k]["feasible"] for t in groups.values())]
    passed={n:sum(bool(row["feasible"]) for row in group.values()) for n,group in groups.items()}
    costs={n:math.fsum(float(group[k]["cost_total"]) for k in matched)/len(matched)
           if matched else None for n,group in groups.items()}
    if matched and not all(math.isfinite(v) for v in costs.values()):
        raise ValueError("Nonfinite paired cost")
    return dict(n=len(expected),passed=passed,paired=len(matched),mean_cost=costs,
                difference=costs[names[0]]-costs[names[1]] if matched else None)


def validate(cfg,protocol):
    if (V3/"reference.json").exists():
        return
    subset=[r["iid"] for r in protocol["splits"]["val"]]
    rows=run_panel(V3/"validation","reference","val",["GCN-ALNS","ALNS"],subset,5,cfg)
    ref=paired(rows,subset)
    if ref["n"]!=675:
        raise ValueError("Wrong reference size")
    teacher=load_json(V3/"teacher.json")
    lock=frozen()
    elapsed=time.time()-teacher["started"]
    est=remaining()
    def fmt(x):
        return "无" if x is None else f"{x:.6f}"
    table="\n".join(f"| {name} | {passed}/675 | {passed/675:.2%} | {fmt(ref['mean_cost'][name])} |"
                    for name,passed in ref["passed"].items())
    report=f"""# 第三轮训练与参考验证

预注册提交 `4125c5ae`。基于代码审查决定本轮调整，决定时未查看第二版测试指标。固定 A2-off、w6=0.25，仅使用训练示范优化 100 轮，冻结末轮。教师得到 {teacher['counts']['train']} 个训练示范、{teacher['counts']['val']} 个验证示范，测试示范为零。验证示范不参与优化、早停或选择。

|算法|通过|可行率|共同可行配对平均总成本|
|---|---:|---:|---:|
{table}

每组 135 例各 5 次，上限 1000 次迭代。双方共同可行 {ref['paired']} 对，配对平均成本差（GCN-ALNS 减 ALNS）为 {fmt(ref['difference'])}。可行率分母包含全部运行。验证仅供参考。

训练 810 例和验证 135 例共享五张小图。18 个训练小时、9 个验证小时和 9 个测试小时互不重叠，三侧机器抽样种子、资源快照、实例标识与实例内容交集均为零。测试 150 例逐文件哈希与 P5 相同，15 张测试图与两侧的原文件及图结构哈希交集均为零。验证衡量同图换资源，不能代替独立图测试。

源码 SHA-256 `{SOURCE}`。模型 SHA-256 `{lock['model_sha256']}`。教师耗时 {teacher['seconds']/60:.2f} 分钟，训练 {lock['seconds']/60:.2f} 分钟，本阶段共 {elapsed/3600:.3f} 小时。

按 P5 分规模单次计时和中间验证开销假设，至三例探针结束约 {est['through_probe']:.1f} 进程小时，含待确认的大规模余量共 {est['total']:.1f} 进程小时。14 路理想折算分别为 {est['through_probe']/14:.1f} 和 {est['total']/14:.1f} 小时。三例探针后暂停。大规模单次计时由短运行外推，长任务尾部、队列竞争及并发不足均可能增加实际耗时。

13 组消融含 Full，w/o GCN Mode 不适用且不进入 Holm 校正。w6 五档各 45 次。估算按 1000 步上限计入短迭代敏感性开销，故障域重放按照两组完整运行预留。大规模只计 8 种构造基线各 1 次及两种搜索算法各 3 次。
"""
    (V3/"REPORT_ZH.md").write_text(report,encoding="utf8")
    write_manifest(dict(**ref,seconds=elapsed,budget=est,model=lock["model_sha256"],
                        validation_sha256=file_hash(V3/"validation/raw_json/reference.json")),
                   V3/"reference.json")
    print(report,flush=True)


def status(stage,**kwargs):
    write_manifest(dict(stage=stage,pid=os.getpid(),updated=time.time(),workers=WORKERS,**kwargs),STATUS)


def run():
    if (ROOT/"redesign"/"PAUSED.md").exists():
        raise SystemExit("Paused for redesign. Do not resume without a new decision.")
    stage="preflight"
    try:
        status(stage)
        cfg,proto=preflight()
        stage="teacher"
        status(stage)
        cache(DATA3)
        learning=dict(sha256=proto["sha256"],splits={k:proto["splits"][k] for k in ("train","val")})
        build_demonstrations(learning,cfg,DATA3,V3,time.time())
        stage="training"
        status(stage)
        train_final(cfg,proto)
        stage="reference"
        status(stage)
        validate(cfg,proto)
        commit("P6-v3","fixed fit and paired reference",
               [V3/f for f in ("teacher.json","freeze.json","gcn_model.pt.provenance.json",
                                "reference.json","REPORT_ZH.md")])
        for stage in STAGES:
            status(stage)
            run_stage(stage)
            commit("P7-v3",stage,[BRIEFS/(stage+ext) for ext in (".json",".md",".csv")])
        status("paused_after_three_probes",report=str(BRIEFS/"probe.md"))
    except Exception:
        status(stage,error=traceback.format_exc())
        raise


if __name__=="__main__":
    import msvcrt
    with (ROOT/"sequence.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run()
