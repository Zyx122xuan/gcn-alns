"""Fixed test plan. No parameter selection, data filtering by outcome or post-probe runs."""
from copy import deepcopy
from pathlib import Path
import time

import pandas as pd

from gcnalns.config import Config,load_config
from scripts.real_protocol3 import load_v3,V3
from scripts.real_runner3 import run_panel,frozen
from gcnalns.experiments.runner import LEGACY_V1_ALGORITHMS as DEFAULT_ALGORITHMS, STOCHASTIC, run_experiment
from gcnalns.experiments.run_ablation import VARIANTS
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import file_hash,write_manifest,code_version
from scripts.real_teacher import ROOT,WORKERS
from scripts.expand_real_teacher import V2,MODEL,PROTOCOL2 as PROTOCOL

BASELINES=ROOT/"test"
TEST=ROOT/"test_v3"
BRIEFS=ROOT/"briefs"
PAIR=["ALNS","GCN-ALNS"]
LARGE=DEFAULT_ALGORITHMS[:8]+PAIR
PROBES=["test_Montage_large_medium_r0_tight_real",
        "test_LIGO_large_medium_r0_medium_real",
        "test_CyberShake_large_medium_r0_loose_real"]
STAGES=["main","ablation","loads","faults","sensitivity","domains","scaling","probe"]
TITLES=["小中规模主对比","小中规模消融","负载场景","故障类型统计","小规模敏感性",
        "故障域专项","可扩展性","大规模三例探针"]


def remaining(ratio=.3):
    from tools.estimate_real_hours import costs
    a,g,v=costs("small",ratio)
    b,h,u=costs("medium",ratio)
    al,gl,vl=costs("large",ratio)
    # Accounting uses completed baseline keys, never sealed metrics.
    from collections import Counter
    import json
    done=Counter()
    with (BASELINES/"raw_json/main_medium.jsonl").open(encoding="utf8") as f:
        for line in f:
            if line.endswith("\n"):
                done[json.loads(line)["algorithm"]]+=1
    left=sum(300-done[k] for k in ("GA-Placement","RA-MOMA","ALNS"))
    if left<0 or len(list(jobs("ablation",round3=True)))!=13:
        raise ValueError("Inconsistent work estimate")
    hours=dict(main=450*g+300*h+left*b,ablation=13*(450*g+300*h),
               loads=30*(10*(a+g+b+h)+6*(v+u)),
               faults=14400*v+5700*u+450*vl,
               # m_max x2, recovery x4, iterations x5 (upper bound), w6 x5
               sensitivity=45*(11*(a+g)+5*g)+3*15*(3*a+2*v),
               domains=2*(450*g+300*h),scaling=0.,
               probe=45*(al+gl)+15*8*2*vl)
    return dict(hours=hours,baseline_remaining=left,through_probe=sum(hours.values())-
                (42*(al+gl)+12*8*2*vl),total=sum(hours.values()),workers=WORKERS,
                probe_only=3*(al+gl)+3*8*2*vl,verification_fraction=ratio)



def ids(scale=None,loads=("medium",),rep=None,family=None,scenario=None):
    df=pd.read_csv(ROOT/"p5/inventory.csv")
    df=df[(df.role=="test") & df.tier.isin(loads)]
    df=df[df.scale==scale] if scale else df[df.scale.isin(["small","medium"])]
    if rep is not None:
        df=df[df.iid.str.contains(f"_r{rep}_")]
    if family:
        df=df[df.iid.str.startswith("test_"+family+"_")]
    if scenario:
        df=df[df.scenario==scenario]
    return sorted(df.iid.tolist())


def jobs(stage, *, round3=False):
    """Retain the original registered catalogue for historical plan tests."""
    """(tag, IDs, algorithms, repeats, iterations, ablation, one-factor override)."""
    def run(tag, subset, algs=PAIR, repeat=3, iterations=1000, ablation=None, overrides=None):
        return (tag, subset, algs, repeat, iterations, ablation, overrides or {})
    if stage=="main":
        for scale in ("small","medium"):
            yield run("main_"+scale,ids(scale),["GCN-ALNS"],10)
    elif stage=="ablation":
        for label,variant in VARIANTS.items():
            tag="ablation_"+label.replace("/","").replace(" ","_")
            if round3 and tag=="ablation_wo_GCN_Mode":
                continue
            yield run(tag,ids(),["GCN-ALNS"],10,ablation=variant)
    elif stage=="loads":
        for tier in ("low","high"):
            yield run("load_"+tier,ids(loads=(tier,)),PAIR+["Reactive-Only","Full-Proactive","HEFT"],10)
    elif stage=="sensitivity":
        subset=ids("small",rep=0)
        for key,values,methods in [("alns.m_max",[2,3],PAIR),
                                    ("alns.max_iter",[50,100,200,500,1000],PAIR),
                                    ("insert_cost.w6",[0.,.25,.5,1.,2.] if round3 else [0.,.5,1.,2.],["GCN-ALNS"]),
                                    ("alns.recovery_penalty_weight",[10.,50.,100.,200.],PAIR)]:
            for value in values:
                tag="sens_"+key.replace(".","_")+"_"+str(value)
                yield run(tag,subset,methods,iterations=value if key=="alns.max_iter" else 1000,
                          overrides={key:value})
    elif stage=="probe":
        yield run("large_probe",PROBES,LARGE,1,800)


def run_job(job,cfg):
    tag,subset,methods,repeats,iterations,ablation,overrides=job
    configured=Config(deepcopy(cfg.data))
    for k,v in overrides.items():
        section,entry=k.split(".")
        configured[section][entry]=v
    suffix=" ["+tag+"]" if tag.startswith(("sens_","ablation_")) else ""
    configured["alns"]["max_iter"]=iterations
    result=run_panel(TEST,tag,"test",methods,subset,repeats,configured,ablation,suffix)
    expected={(i,m+suffix,r) for i in subset for m in methods
              for r in range(repeats if m in STOCHASTIC else 1)}
    if len(result)!=len(expected) or {(r["iid"],r["algorithm"],r["rep"]) for r in result}!=expected:
        raise ValueError("Incomplete experiment "+tag)
    return pd.DataFrame(result)


def main_frame():
    selection=frozen()
    rows=[]
    for scale in ("small","medium"):
        for root,methods,key in [(BASELINES,DEFAULT_ALGORITHMS[:-1],"parent"),
                                 (TEST,["GCN-ALNS"],"protocol_sha256")]:
            part=load_json(root/"raw_json"/f"main_{scale}.json")
            expected={(iid,m,r) for iid in ids(scale) for m in methods
                      for r in range(10 if m in STOCHASTIC else 1)}
            if (len(part)!=len(expected) or
                    {(r["iid"],r["algorithm"],r["rep"]) for r in part}!=expected or
                    any(r["evaluation_split"]!="test" or r["protocol_sha256"]!=selection[key]
                        or r["code_sha256"]!=selection["code_sha256"] or
                        (root==TEST and r["model_sha256"]!=selection["model_sha256"]) for r in part)):
                raise ValueError("Unexpected main records")
            rows.extend(part)
    df=pd.DataFrame(rows)
    if df.groupby("iid").instance_sha256.nunique().max()!=1:
        raise ValueError("Unpaired test inputs")
    return df


def wait_baselines():
    import psutil
    path=ROOT/"logs"/"baseline_status.json"
    while (state:=load_json(path))["stage"]!="complete":
        if not psutil.pid_exists(state["pid"]):
            from scripts.real_baselines import main
            main()
            continue
        time.sleep(30)
    return state


def estimate_probe(frame):
    """Budget only the unseen repetitions. The first three rep=0 rows are reused."""
    rows=[]
    for name, group in frame.groupby("algorithm"):
        observed=group.runtime+group.verify_time
        left=(45 if name in PAIR else 15)-3
        rows.append(dict(algorithm=name,observations=len(group),mean_s=observed.mean(),
                         min_s=observed.min(),max_s=observed.max(),remaining_runs=left,
                         hours=observed.mean()*left/3600))
    return pd.DataFrame(rows)


def resource_controls(cfg):
    """Isolated, read-only derivations from the 15 registered small test snapshots."""
    from gcnalns.data.real_inputs import partition,read_pools,cases,base_case,apply_scenario
    from gcnalns.data.instance_builder import instance_to_dict
    from gcnalns.utils.provenance import assert_disjoint,collect_instances
    from tools.prepare_real import save_once
    import json
    lock=load_json(ROOT/"p5/frozen.json")
    windows=partition(cfg)["test"]
    pools,manifest=read_pools(cfg,windows)
    splits=load_v3()["splits"]
    registered=set(ids("small",rep=0))
    primary={row["iid"]:row for row in splits["test"] if row["iid"] in registered}
    records=[]
    for name,options in [("absolute",dict(capacity_mode="absolute")),
                         ("random",dict(sampling="random")),("trace2",dict(fd_source="trace2"))]:
        paths=[]
        for key in cases(cfg,"test",windows):
            if (key["scale"],key["load"],key["rep"])!=("small","medium",0):
                continue
            base=base_case(cfg,key,pools,manifest,lock["references"],lock["bounds"],**options)
            for tier in lock["selection"]:
                inst=apply_scenario(base,tier,lock)
                original=load_json(primary[inst.iid]["path"])["meta"]
                for attr in ("window","seed","sha256","sla_scenario"):
                    if original[attr]!=inst.meta[attr]:
                        raise ValueError("Control pairing error")
                if name!="random" and original["machine_ids"]!=inst.meta["machine_ids"]:
                    raise ValueError("Machine selection changed")
                inst.meta.update(parent_iid=inst.iid,control=name)
                inst.iid=name+"_"+inst.iid
                path=Path("data/real/paired_controls")/name/(inst.iid+".json")
                save_once(path,json.dumps(instance_to_dict(inst),separators=(",",":")).encode())
                paths.append(path)
        if len(paths)!=15:
            raise ValueError("Incomplete resource control")
        assert_disjoint(dict(learning=splits["train"]+splits["val"],test=collect_instances(paths)))
        # No unseen second-level labels are fed to the primary GCN. Keep the
        # control panel identical for all three one-factor contrasts.
        directory=ROOT/"resource_controls"/name
        write_manifest(dict(role="test-derived",protocol=lock["registration"],
                            parents=sorted(registered),overrides=options),directory/"parents.json")
        rows=run_experiment(paths,directory,cfg,algorithms=["HEFT","ALNS"],repeats=3,
                            workers=WORKERS,max_iter=1000,tag="control_"+name)
        if len(rows)!=60:
            raise ValueError("Missing control runs")
        records.append(pd.DataFrame(rows))
    main=main_frame()
    primary=main[main.iid.isin(registered)&main.algorithm.isin(["ALNS","HEFT"])&(main.rep<3)].copy()
    primary["tag"]="control_primary"
    return pd.concat([primary,*records],ignore_index=True)


def study(stage,cfg):
    from scripts.real_recovery import fault_study,domain_study
    if stage=="faults":
        return fault_study()
    if stage=="domains":
        return domain_study(cfg)
    if stage=="scaling":
        d=main_frame()
        sub=ids(rep=0,family="LIGO",scenario="medium")
        selected=d[d.iid.isin(sub)&d.algorithm.isin(PAIR+["HEFT","Criticality-Based Hybrid"])].copy()
        if len(selected)!=44:
            raise ValueError("Missing scaling runs")
        selected["total_s"]=selected.runtime+selected.verify_time
        columns=["total_s","verify_time","gcn_infer_time","prune_ratio"]
        return selected.groupby(["scale","algorithm"])[columns].mean().reset_index(),"复用中负载 LIGO 的 small 和 medium 主运行。大规模仅参加主对比。"
    frame=pd.concat([run_job(j,cfg) for j in jobs(stage,round3=True)],ignore_index=True)
    if stage=="probe":
        costs=estimate_probe(frame)
        return costs,"三例各一次已完成，计入第一次重复。已暂停，等待用户确认剩余机时。"
    group=["tag","scale","algorithm"]
    extra=""
    if stage=="ablation":
        extra="w/o GCN Mode 不适用。A2-off 未启用模式头，该项与 Full 等价，排除于 Holm 校正之外。13 组含 Full，共 12 个消融对照。"
    if stage=="main":
        baseline=wait_baselines()
        frame=main_frame()
        frame.to_csv(TEST/"csv"/"main_combined.csv",index=False)
        extra=(f"非 GCN 共 3000 条，切换保留 1307 条。基线续跑 {baseline['seconds']/3600:.3f} 小时，"
               "与第二、三轮教师、训练和验证部分并行。新模型独立运行 750 条，按相同测试实例哈希合并。")
    if stage=="loads":
        other=main_frame()
        matched=other[other.iid.isin(ids(rep=0))&other.algorithm.isin(frame.algorithm.unique())]
        frame=pd.concat([frame,matched],ignore_index=True)
        group=["load","scale","algorithm"]
        extra="中负载复用 r0 配对组。排队等待为就绪后等候串行节点的时间。"
    if stage=="sensitivity":
        group+=["sla_scenario"]
        frame=pd.concat([frame,resource_controls(cfg)],ignore_index=True)
        extra="仅报告预先指定的设置，不调整冻结参数。三档 SLA 配对。资源对照基于 small 中负载 r0 的 15 个实例，三种变体分别改变算力、抽样和域标签，统一用 HEFT 和 ALNS，避免把二级域输入一级域模型。"
    values=["feasible","runtime","verify_time","avg_queue_wait","active_backup_ratio"]
    stats=frame.groupby(group+["iid"])[values].mean().groupby(level=group).mean().reset_index()
    return stats,extra


def run_stage(stage):
    BRIEFS.mkdir(exist_ok=True)
    idx=STAGES.index(stage)
    receipt=BRIEFS/(stage+".json")
    report=BRIEFS/(stage+".md")
    table=BRIEFS/(stage+".csv")
    if receipt.exists():
        old=load_json(receipt)
        if old["table"]!=file_hash(table) or old["report"]!=file_hash(report):
            raise ValueError("Completed stage changed")
        return
    selection=frozen()
    cfg=load_config(V3/"fixed.yaml")
    if cfg["insert_cost"]["w6"]!=selection["w6"]:
        raise ValueError("Wrong guidance strength")
    if idx and not (BRIEFS/(STAGES[idx-1]+".json")).exists():
        raise ValueError("Earlier stage unfinished")
    if load_v3()["sha256"]!=selection["protocol_sha256"]:
        raise ValueError("Protocol changed")
    start=time.time()
    print("Starting",stage,"workers",WORKERS,flush=True)
    results,extra=study(stage,cfg)
    results.to_csv(table,index=False)
    elapsed=time.time()-start
    remain=results.hours.sum() if stage=="probe" else sum(remaining()["hours"][name] for name in STAGES[idx+1:])
    headline=f"# {TITLES[idx]}简报\n\n阶段实测 {elapsed/3600:.3f} 小时，并发上限 {WORKERS}。"
    headline+=f"剩余预算约 {remain:.1f} 进程小时，理想并发折合 {remain/WORKERS:.1f} 小时。"
    if stage!="probe":
        headline+="大规模暂按 P5 的中间估计，待三例探针后更新。"
    rows=["| "+" | ".join(results.columns)+" |","|"+"---|"*len(results.columns)]
    for values in results.round(5).itertuples(index=False,name=None):
        rows.append("| "+" | ".join(map(str,values))+" |")
    report.write_text(headline+"\n\n"+extra+"\n\n"+"\n".join(rows)+"\n",encoding="utf8")
    write_manifest(dict(stage=stage,seconds=elapsed,started=start,remaining_hours=remain,
                        workers=WORKERS,report=file_hash(report),table=file_hash(table),
                        code_sha256=code_version()["sha256"],protocol=selection["protocol_sha256"],
                        model_sha256=selection["model_sha256"],w6=selection["w6"]),receipt)
    print(headline,flush=True)
