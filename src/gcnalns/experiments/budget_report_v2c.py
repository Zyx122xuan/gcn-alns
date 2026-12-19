"""Real-medium development estimates and prospective, stratified panel resampling."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from ..config import REPO_ROOT
from ..utils.provenance import file_hash
from .budget_panel import check, RATES
from .budget_report import paired, weights
from .run_budget_v2c import (CAL, DEST, EXACT, INPUTS, METHODS, OLD, RA, RC, SLAS, WORKERS,
                             verify_inputs, write_csv, write_json)

SIZES = {"small": 9, "real_medium": 4, "medium60": 4}
SIMULATIONS = 5000


def collect():
    verify_inputs()
    check(not (DEST/"STOP.json").exists(), "previous verification failed")
    execution = json.loads((DEST/"execution.json").read_bytes())
    check(execution["panel_sha"] == file_hash(DEST/"panel.csv"), "panel identity")
    with (DEST/"panel.csv").open(encoding="utf8") as f:
        meta = {r["iid"]: r for r in csv.DictReader(f)}
    rows, seen = [], set()
    with (DEST/"journal.jsonl").open(encoding="utf8") as f:
        for job in map(json.loads, f):
            raw = job.pop("rows")
            iid, m, r = job["iid"], job["method"], job["rep"]
            key = iid, m, r
            check(key not in seen and job["workers"] == WORKERS and job["offset"] == 300+r, key)
            seen.add(key)
            check(all(job[k] == meta[iid][k] for k in ("workflow","sla","sha"))
                  and job["n"] == int(meta[iid]["tasks"]), iid)
            check([x["c"] for x in raw] == list(RATES), key)
            for x in raw:
                check(x["budget"] == (None if m == RA else round(job["n"]*x["c"], 9)), key)
                check(not x["feasible"] or (x["cost"] is not None and x["solution"]), key)
                rows.append(dict(group="real_medium", **{k:v for k,v in job.items()
                                                        if k not in ("rounds","events")}, **x))
            if m == RC:
                history = [(d["k"], e) for d in job["rounds"] for e in d["events"]]
                for x in raw:
                    best = min(((e["cost"], k) for k,e in history if e["cpu"] <= x["budget"]),
                               default=(None,None))
                    check((x["cost"], x["best_round"]) == best, "event endpoint", key, x["c"])
    check(len(meta) == 45 and seen == {(i,m,r) for i in meta for m in METHODS for r in range(3)},
          "trajectory coverage")
    rows.sort(key=lambda x: (x["iid"],x["method"],x["rep"],x["c"]))
    index = {(x["iid"], x["method"], x["rep"], x["c"]):x for x in rows}
    for iid in meta:
        same = [index[iid,RA,r,c] for c in RATES for r in range(3)]
        check(len({(x["solution"], x["cost"], x["feasible"]) for x in same}) == 1,
              "deterministic construction", iid)
    return rows, index, meta, execution


def describe(index, ids):
    out = {}
    w = weights(len(ids))
    for c in RATES:
        values = {m:[index[i,m,r,c] for i in ids for r in range(3)] for m in METHODS}
        methods = {}
        for m, data in values.items():
            count = sum(x["feasible"] for x in data)
            methods[m] = dict(n=len(data), feasible=count, rate=100*count/len(data),
                              **{k:mean(x[k] for x in data) for k in
                                 ("cpu","wall","iterations","full_verifications","cache_hits",
                                  "final_cpu","final_wall")})
        out[c] = dict(methods=methods, paired={m:paired(values[RC],values[m],w) for m in (RA,EXACT)})
    return out


def archive(index, meta):
    # Constructive records in v2b were observed once and paired with each seed.
    with (OLD/"combined.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            m, iid = row["method"], row["iid"]
            if m not in METHODS:
                continue
            meta.setdefault(iid, row)
            check(meta[iid]["sha"] == row["sha"], "instance collision", iid)
            item = dict(feasible=row["feasible"] == "True",
                        cost=float(row["cost"]) if row["cost"] else None)
            if m == RA:
                for r in range(3):
                    for c in RATES:
                        index[iid,m,r,c] = item
            else:
                index[iid,m,int(row["rep"]),float(row["c"])] = item


def vector(index, i):
    def delta(m,c):
        return sum(int(index[i,RC,r,c]["feasible"])-int(index[i,m,r,c]["feasible"]) for r in range(3))
    costs = []
    for r in range(3):
        a,b = index[i,RC,r,2.], index[i,RA,r,2.]
        if a["feasible"] and b["feasible"]:
            costs.append(100*(a["cost"]-b["cost"])/b["cost"])
    # Feasibility columns are integral counts to make tests at zero exact.
    return [delta(RA,2.), mean(costs) if costs else 0., int(bool(costs)), delta(EXACT,2.), delta(EXACT,.5)]


def thresholds(samples, w, endpoints=None):
    # Each column block is one simulated panel. The same multinomial weights
    # reproduce the preregistered seed and 20,000 cluster draws per panel.
    batch, n, width = samples.shape
    z = (w @ samples.transpose(1,0,2).reshape(n,-1)).reshape(len(w),batch,width)
    lower = np.percentile(z[:,:,[0,3,4]], 2.5, axis=0)*(100/(n*3))
    cost = np.divide(z[:,:,1], z[:,:,2], out=np.full(z.shape[:2],np.nan), where=z[:,:,2]>0)
    upper = np.full(batch, np.inf)
    valid = np.any(z[:,:,2]>0, axis=0)
    if np.any(valid):
        upper[valid] = np.nanpercentile(cost[:,valid], 97.5, axis=0)
    h1 = (lower[:,0] > 0) & (upper < 0)
    h2 = (lower[:,1] > -3) & (lower[:,2] > 0)
    if endpoints is not None:
        endpoints.append(np.column_stack([lower[:,0],upper,lower[:,1],lower[:,2]]))
    return np.column_stack([h1,h2,h1 & h2,lower[:,0]>0,upper<0,lower[:,1]>-3,lower[:,2]>0])


def estimate(index, meta):
    archive(index, meta)
    strata = defaultdict(list)
    for i,r in sorted(meta.items()):
        strata[r["group"],r["workflow"],r["sla"]].append(vector(index,i))
    check(len(strata) == 45 and all(len(s)=={"small":9,"medium60":4,"real_medium":3}[g]
                                    for (g,_,_),s in strata.items()), "power strata")
    rng = np.random.default_rng(2026)
    samples = np.concatenate([np.asarray(s)[rng.integers(len(s),size=(SIMULATIONS,SIZES[g]))]
                              for (g,_,_),s in sorted(strata.items())], axis=1)
    check(samples.shape == (SIMULATIONS,255,5), "design")
    # Randomly permute sampled instances before applying the fixed bootstrap draws.
    order = rng.permuted(np.broadcast_to(np.arange(255), samples.shape[:2]), axis=1)
    samples = samples[np.arange(SIMULATIONS)[:,None], order]
    w = weights(255)
    endpoints = []
    results = np.concatenate([thresholds(samples[i:i+50], w, endpoints) for i in range(0,SIMULATIONS,50)])
    labels = ["H1","H2a","both","h1_feas","h1_cost","h2_noninferior","h2_superior"]
    return dict(simulations=SIMULATIONS, bootstrap=20000, seed=2026,
                sources=dict(Counter(r["group"] for r in meta.values())),
                planned={g:n*15 for g,n in SIZES.items()},
                endpoint_p05_p50_p95=dict(zip(labels[3:],
                    np.percentile(np.concatenate(endpoints), [5,50,95], axis=0).T.tolist())),
                passing={k:int(v) for k,v in zip(labels,results.sum(axis=0))},
                pass_pct={k:float(v) for k,v in zip(labels,100*results.mean(axis=0))})

def brief(s):
    groups = s["groups"]
    power = s["projection"]
    allg = groups["all"]
    text = []
    p = text.append

    def table(header, rows):
        p("| " + " | ".join(header) + " |")
        p("|:---" + "|---:"*(len(header)-1) + "|")
        for row in rows:
            p("| " + " | ".join(map(str,row)) + " |")
        p("")

    def ci(x,k):
        if x[k] is None:
            return "无共同可行对"
        return f"{x[k]:+.2f} [{x[k+'_lo']:+.2f}, {x[k+'_hi']:+.2f}]".replace("-0.00", "0.00")

    def direction(x, k):
        return "区间跨零" if x[k+"_lo"]<=0<=x[k+"_hi"] else ("区间全正" if x[k+"_lo"]>0 else "区间全负")

    p("# 真实 medium 开发试跑与正式面板预估")
    p("")
    h1,h2 = allg[2.]["paired"][RA],allg[2.]["paired"][EXACT]
    p(f"最高档 RC-ALNS-B 对 Reactive-Only+RA 的可行率差为 {h1['feasibility_pp']:+.2f} 个百分点，共同可行成本差为 {h1['pct']:+.2f}%。对 RA-MOMA-exact 的可行率差为 {h2['feasibility_pp']:+.2f} 个百分点（{direction(h2,'feasibility_pp')}），中档为 {allg[.5]['paired'][EXACT]['feasibility_pp']:+.2f} 个百分点。这里只检查开发方向，正式判定以独立合并面板为准。")
    p("")
    p("## 样本与计时")
    p("")
    p("交叉核对 v5/ccr/inputs.json、v5/removal/runs.csv 及 v5/supplement/real_medium/inputs.json 中的 135 个原始 real_medium 实例。只取 raw，验证文件 SHA-256、训练角色、开发用途、快照和 SLA。按工作流、SLA 字典序遍历各层，层内按实例 ID 排序，用 Python Random(2026) 每层无放回抽 3 例。")
    p("")
    p(f"45 个实例、{s['snapshots']} 个不同资源快照。跨 SLA 有快照复用，按实例重采样的区间不能代表完全独立的快照。DAX 图已用于开发，正式测试应使用与开发无重叠的新实例及新资源快照。")
    p("")
    p(f"[抽样清单](panel.csv) SHA-256 为 `{s['execution']['panel_sha']}`。正式面板尚未抽取，已将 [全部 135 个真实 medium 开发实例与快照](exclude_real_medium.csv) 登记为禁用来源。未打开测试或封存数据。")
    p("")
    p(f"复用本机 32 物理核的 26 进程校准。用独立 Random(2026) 打乱 405 个方法、实例、重复组合，单条运行单进程，数值库单线程。每例偏移 300–302，搜索轨迹取三个截止点。Reactive-Only+RA 每例也实跑 3 次，三档展示同一次构造与修补。每个返回解均独立末验。共 1,215 条档位记录，实验墙钟 {s['execution']['wall']/60:.1f} 分钟。")
    p("")
    p("每格为可行次数 / 总次数（可行率）和平均实际 CPU 秒。预算为 c × 任务数。末验与事后事件诊断不占搜索预算，跨界的原子操作计入实耗，越界完成的候选不计入当档。")
    p("")
    def cell(x):
        return f"{x['feasible']}/{x['n']} ({x['rate']:.1f}%) · {x['cpu']:.2f}s"
    table(["SLA","c",*METHODS],
          [[g,c,*[cell(b["methods"][m]) for m in METHODS]]
           for g,d in groups.items() for c,b in d.items()])
    p("## 配对差与区间")
    p("")
    p("差值为 RC-ALNS-B 减对照。成本差为 100 ×（RC-ALNS-B 成本 − 对照成本）/ 对照成本，只纳入共同可行重复。先在实例内平均，再实例等权。实例整组 bootstrap 20,000 次，种子 2026，报告 95% 分位区间。负成本差代表节省。精确变体的成本比较仅作描述。")
    p("")
    table(["SLA","c","对照","可行率差（百分点）","共同可行对 / 实例","相对成本差 (%)"],
          [[g,c,m,ci(x,"feasibility_pp"),f"{x['both']} / {x['used']}",ci(x,"pct")]
           for g,d in groups.items() for c,b in d.items() for m,x in b["paired"].items()])
    p("## 正式面板通过把握")
    p("")
    p("合并 v2b 的真实 small 135 例、合成 medium 60 例和本轮真实 medium 45 例。每个规模来源 × 工作流 × SLA 层分别有放回抽取 9、4、4 例，组装 255 例面板。保留同一实例的配对、三次重复及跨预算相关性。历史构造法每例一次，配对时沿用三次。")
    p("")
    p(f"模拟 {SIMULATIONS:,} 个面板，每个面板按预注册口径做 20,000 次实例整组 bootstrap，按联合判据直接计数。面板抽样和区间计算均使用种子 2026。")
    p("")
    table(["判据","通过面板数","模拟通过率"],
          [[label,power["passing"][k],f"{power['pass_pct'][k]:.2f}%"] for k,label in
           [("h1_feas","H1 可行率"),("h1_cost","H1 成本"),("H1","H1 两项同时"),
            ("h2_noninferior","H2(a) 高档非劣效"),("h2_superior","H2(a) 中档优效"),
            ("H2a","H2(a) 两项同时"),("both","两项假设均通过")]])
    p("下表是模拟面板中各判定所用区间端点的分布。可行率以百分点计，成本以百分比计。")
    p("")
    table(["判定端点","P5","中位数","P95","通过条件"],
          [[label,*[f"{x:+.2f}" for x in power["endpoint_p05_p50_p95"][k]],rule]
           for k,label,rule in [("h1_feas","H1 可行率下限","大于 0"),
                                ("h1_cost","H1 成本上限","小于 0"),
                                ("h2_noninferior","H2(a) 高档可行率下限","大于 −3"),
                                ("h2_superior","H2(a) 中档可行率下限","大于 0")]])
    p("通过率是经验分布下的规划估计。真实 medium 每层仅 3 例，历史 v2b 方法间并发条件不同。重采样无法模拟新快照的分布变化，即使模拟全部通过也不保证正式测试通过。")
    p("")
    p("[逐次 CSV](runs.csv) · [汇总 JSON](summary.json) · [运行与事件日志](journal.jsonl) · [混排顺序](dispatch.csv) · [哈希清单](SHA256SUMS)")
    p("")
    p("## 正式测试预注册全文")
    p("")
    p("**待确认，未执行**")
    p("")
    p("### 面板与隔离")
    p("")
    p("真实 small 135 例、真实 medium 60 例、合成 medium 60 例，共 255 例。各来源按 CyberShake、Epigenomics、LIGO、Montage、SIPHT 与 tight、medium、loose 交叉均衡分层，每层分别为 9、4、4 例。正式执行前先固定抽样清单、样本哈希和种子，按实例 ID、内容哈希与资源快照排除所有开发实例，包括本轮抽样母体。判定基于合并面板，分规模及 SLA 仅作描述。")
    p("")
    p("### 方法与预算")
    p("")
    p("主方法 RC-ALNS-B 使用冻结配置 config/frozen/rc_alns_v1.yaml。首轮沿用冻结种子和初始解生成规则。自然终止且预算尚有剩余时，独立启动下一轮。第 k 轮（k≥2）使用 content_hash([\"rc-alns-b-v1\", 实例 ID, 原种子偏移, k]) 的低 64 位为新偏移。仅在同一运行的轮次之间共享精确验证缓存。取截止前已确认的最低精确成本可行解，同价保留最早解。越界完成的验证不计，无可行解记失败。")
    p("")
    p("主表另列 RA-MOMA-exact，以及 HEFT、PEFT、Reactive-Only、Critical-Path Backup、Criticality-Based Hybrid、Reliability-Aware、RECR-D、HFWPF、Standard-GA、RA-MOMA 的原版和 +RA。附表列十种 +RA+R1。固定主要对照为 Reactive-Only+RA、RA-MOMA-exact。")
    p("")
    p("搜索每例 3 次，偏移 200–202。时间按进程 CPU 秒计，c 为 0.1、0.5、2.0，预算为 c × 任务数，最高档为主档。同一条轨迹取三个截止点，RC 每 0.1 CPU 秒采样。构造法每例一次，配对时匹配对应实例的三次搜索。原版与后处理共用同一基线输出。搜索基线用余额修补，已耗尽则另给 1 CPU 秒，额外实耗单列。附表 R1 和独立末验另计。")
    p("")
    p("### 调度与核验")
    p("")
    p("全部方法在同一台已校准机器上统一使用 26 进程。方法 × 实例 × 重复按种子 2026 混排，单次运行内部单进程。OMP、MKL、OPENBLAS、NUMEXPR 的线程数均为 1。记录实际 CPU 和墙钟时间、迭代数或代数、全场景验证次数、缓存命中、事件时刻、步号与成本。所有返回解用共享验证器独立末验。")
    p("")
    p("确定性复核同时核对输入哈希、自然终止的部署、可行性、总成本与五项分解、改进成本和步号。自然终止比较完整序列，有截断比较逐位公共前缀，仅截断侧允许较短。各时点状态须属于公共前缀或尚未可行状态，沿时间轴单调不退。计时漂移与跨界单列。")
    p("")
    p("### 主指标与判定")
    p("")
    p("以 RC-ALNS-B 减对照计算可行率差（百分点）。相对成本差以对照成本为分母，仅用共同可行重复。各指标先实例内平均，再实例等权。按实例整组有放回抽样 20,000 次，种子 2026，使用双侧 95% 分位区间，报告共同可行对数与实例数。两条假设分别按下列规则判定。")
    p("")
    p("**H1** 对 Reactive-Only+RA，在 c=2.0 同时满足可行率差区间下限大于 0、共同可行成本差区间上限小于 0 才通过，无共同可行配对不能通过。")
    p("")
    p("**H2(a)** 对 RA-MOMA-exact，c=2.0 可行率差 95% 区间下限必须严格大于 −3 个百分点（非劣效），且 c=0.5 可行率差 95% 区间下限必须严格大于 0（优效）。两项同时满足才通过。对 RA-MOMA-exact 不设成本假设，成本差只作描述性报告。")
    return "\n".join(text)+"\n"


def main():
    rows, index, meta, execution = collect()
    groups = {g:describe(index, sorted(i for i,r in meta.items() if g=="all" or r["sla"]==g))
              for g in ("all", *SLAS)}
    summary = dict(execution=execution, snapshots=len({r["snapshot"] for r in meta.values()}),
                   groups=groups, projection=estimate(index,meta))
    write_csv(DEST/"runs.csv", rows)
    write_json(DEST/"summary.json", summary)
    with (DEST/"BRIEF_ZH.md").open("x",encoding="utf8",newline="\n") as f:
        f.write(brief(summary))
    with (DEST/"SHA256SUMS").open("x",encoding="utf8",newline="\n") as f:
        files = list(INPUTS) + [p for p in DEST.iterdir() if not p.name.startswith(".")
                               and p.name!="SHA256SUMS"]
        for path in sorted(files):
            print(file_hash(path),path.relative_to(REPO_ROOT).as_posix(),sep="  ",file=f)


if __name__ == "__main__":
    main()
