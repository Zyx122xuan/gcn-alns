"""Post-freeze budget using timings and keys only. No access to retired tests."""
from collections import defaultdict
import json
from statistics import mean
from datetime import datetime,timezone,timedelta
from gcnalns.utils.provenance import write_manifest
from scripts.real_studies import BASELINES,TEST,V3,WORKERS,remaining
from scripts.real_runner3 import frozen


def times(path):
    groups=defaultdict(list)
    with path.open(encoding="utf8") as f:
        for line in f:
            if not line.endswith("\n"):
                continue
            r=json.loads(line)
            if r["algorithm"] in ("ALNS","GCN-ALNS"):
                key=(r["algorithm"],r["iid"].split("_")[1])
                groups[key].append(r["runtime"]+r["verify_time"])
    return groups


def report(after_main=False):
    frozen()
    val=times(V3/"validation/raw_json/reference.jsonl")
    families=sorted({family for _,family in val})
    if len(families)!=5 or any(len(x)!=135 for x in val.values()):
        raise ValueError("Incomplete reference timing")
    factor={f:mean(val["GCN-ALNS",f])/mean(val["ALNS",f]) for f in families}
    forecast={}
    pending=0.
    counts={}
    for scale,n in (("small",90),("medium",60)):
        by=times(BASELINES/f"raw_json/main_{scale}.jsonl")
        live=TEST/f"raw_json/main_{scale}.jsonl"
        new=times(live) if live.exists() else defaultdict(list)
        for family in families:
            group=by["ALNS",family]
            runs=new["GCN-ALNS",family]
            a=mean(group)/3600
            g=mean(runs)/3600 if len(runs)==n else a*factor[family]
            pending+=(n-len(group))*a+(n-len(runs))*g
            counts[scale+"_"+family]=dict(baseline=len(group),v3=len(runs))
            forecast[scale,family]=a,g
    def rates(scale):
        return [mean(forecast[scale,f][k] for f in families) for k in (0,1)]
    a,g=rates("small")
    b,h=rates("medium")
    profiles=[]
    for ratio in (.1,.3,.6):
        p5=remaining(ratio)
        hours=p5["hours"].copy()
        hours.update(main=pending,ablation=13*(450*g+300*h),loads=300*(a+g+b+h)+.046,
                     sensitivity=45*((6+1.85)*(a+g)+5*g)+135*a+.005,
                     domains=2*(450*g+300*h))
        total=sum(hours.values())
        profiles.append(dict(ratio=ratio,stages=hours,total=total,through_probe=total-hours["probe"]+p5["probe_only"]))
    t=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    report=["# 第三轮机时复核", "", f"截至 {t}。仅使用本轮验证耗时、原非 GCN 基线耗时及本轮任务进度，不读取封存文件。",
            "", "已按工作流分别估算。每类用测试 ALNS 实耗与同类参考验证中的 GCN-ALNS / ALNS 时间比推算新模型耗时。若同类新版主对比已完成则用其实耗。运行中项目按整次计，已完成项目扣除。",
            "",f"五类等权均值，small 每次 ALNS {3600*a:.1f} 秒、GCN-ALNS {3600*g:.1f} 秒，medium 分别为 {3600*b:.1f} 秒和 {3600*h:.1f} 秒。",
            "", "13 组消融共 9750 次，统一按 Full 预留。w6 五档共 225 次。迭代敏感性按五档上限之和折为 1.85 个千步组。域专项按两组完整求解保守预留，实际只回放。可扩展性复用主实验。大规模沿用 P5 短计时，按不同验证开销比例列情景，三例实测后更新。",
            "", "|验证开销假设|至探针结束的进程小时|理想并发小时|含后续大规模的进程小时|理想并发小时|",
            "|---:|---:|---:|---:|---:|"]
    for r in profiles:
        u,v=r["through_probe"],r["total"]
        report.append(f"|{r['ratio']:.0%}|{u:.1f}|{u/WORKERS:.1f}|{v:.1f}|{v/WORKERS:.1f}|")
    report+=["",f"理想并发按 {WORKERS} 路折算。单组探针只有 6 条长搜索任务，并发利用率受限。中间情景的阶段预算如下。",""]
    report.extend(f"- {k} 约 {v:.1f} 进程小时" for k,v in profiles[1]["stages"].items())
    report+=["","最后一项含待确认的大规模剩余运行。队列在三例探针后暂停。因实际 medium 基线耗时明显高于 P5 短计时，近期排期优先参考本复核表。"]
    folder=V3
    if after_main:
        if pending or sum(r["v3"] for r in counts.values())!=750:
            raise ValueError("Main panel not complete")
        folder=TEST.parent/"briefs"
        report[0]="# 小中主对比完成后的剩余机时"
        report[2]=f"以主对比完成为计时起点，复核于 {t}。不扣除已启动的消融零星进度。"
        report[4]="依据新模型和 ALNS 各 750 次正式运行记录的调度和验证耗时，按规模和工作流分别取均值。消融与负载场景耗时按同规模主对比推算。"
        report[-1]="最后一项含待确认的大规模剩余运行。队列在三例探针后暂停。主对比简报的自动预算仍使用 P5 计时，排期以本复核为准。"
    if (folder/"BUDGET_ZH.md").exists():
        raise ValueError("Keep estimates immutable")
    write_manifest(dict(at=t,completed=counts,ratios=factor,profiles=profiles),folder/"timing_update.json")
    (folder/"BUDGET_ZH.md").write_text("\n".join(report)+"\n",encoding="utf8")
    print(profiles[1])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--after-main",action="store_true")
    report(parser.parse_args().after_main)
