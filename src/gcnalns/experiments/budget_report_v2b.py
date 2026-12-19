"""Combine the v2b development journal with hash-pinned observations only."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from statistics import mean, median

import numpy as np

from ..algorithms.ra_repair import CONSTRUCTIVE
from ..utils.provenance import file_hash
from .budget_panel import OUT as OLD, RATES, check
from .budget_report import METHODS, metrics, paired, weights
from .run_budget_v2b import OUT as AUDIT, verify_inputs, write_json

ROOT = AUDIT / "shuffled"
OUT = AUDIT.parent
B = "RC-ALNS-B"
H1 = "Reactive-Only+RA"
H2 = "RA-MOMA-exact"
SERIES = [B] + [m for m in METHODS if m != "RC-ALNS"]


def csv_file(dest, rows, fields=None):
    with dest.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def batches():
    yield ROOT / "panel"
    if (ROOT / "supplement").is_dir():
        yield ROOT / "supplement"


def records(folder, filename):
    with (folder / filename).open(encoding="utf8") as f:
        yield from csv.DictReader(f) if filename.endswith(".csv") else map(json.loads, f)


def new_runs():
    for folder in batches():
        for r in records(folder, "runs.csv"):
            # Keep opaque IDs, labels and SHA-256 strings as text.
            for k, v in r.items():
                if k in ("iid", "sha", "group", "sla", "workflow", "method", "solution"):
                    r[k] = v or None
                elif k == "feasible":
                    r[k] = v == "True"
                elif v == "":
                    r[k] = None
                elif k in ("c", "budget", "cost", "cpu", "wall", "final_cpu", "final_wall",
                           "c_base", "r_max"):
                    r[k] = float(v)
                else:
                    r[k] = int(v)
            yield r


def combined():
    rows = list(new_runs())
    # Read only the old journal files whose hashes were checked. The old RC
    # values are controls for replay, not extra observations in the new table.
    for stem in ("constructive", "search", "exact", "exact_parallel"):
        with (OLD / (stem + ".jsonl")).open(encoding="utf8") as f:
            for entry in map(json.loads, f):
                info = {k: entry[k] for k in ("iid", "sha", "group", "n", "workflow", "sla")}
                for r in entry["rows"]:
                    rows.append(dict(info, workers=entry.get("workers", 1), **r))
    index = {(r["iid"], r["method"], r["rep"], r["c"]): r for r in rows}
    cases = {r["iid"]: r for r in rows if r["method"] == B}
    check(len(index) == len(rows) == 18720 and len(cases) == 195, "coverage")
    for r in rows:
        ref = cases[r["iid"]]
        check(all(ref[k] == r[k] for k in ("sha", "group", "n", "workflow", "sla")), r["iid"])
        if r["rep"] is not None:
            check(r["offset"] == r["rep"] + 100*(ref["group"] == "medium60"), r["iid"])
    return rows, index, cases


def groups(cases):
    yield "all", sorted(cases)
    for g in ("small", "medium60"):
        ids = sorted(i for i in cases if cases[i]["group"] == g)
        yield g, ids
        for sla in ("tight", "medium", "loose"):
            yield g + "/" + sla, [i for i in ids if cases[i]["sla"] == sla]


def table(index, ids):
    data = {}
    w = weights(len(ids))
    for c in RATES:
        a = [index[i, B, rep, c] for i in ids for rep in range(3)]
        rc = metrics(a)
        rc["budget_mean"] = mean(r["budget"] for r in a)
        rc["mean_rounds"] = mean(r["rounds"] for r in a)
        rc["best_from_first"] = sum(r["best_round"] == 1 for r in a)
        rc["first_share"] = 100*rc["best_from_first"]/rc["feasible"] if rc["feasible"] else None
        for key in ("iterations", "cache_hits", "full_verifications"):
            rc[key] = mean(r[key] for r in a)
        stats, comparisons = {B: rc}, {}
        for m in SERIES[1:]:
            once = m.split("+")[0] in CONSTRUCTIVE
            b = ([index[i, m, None, None] for i in ids] if once else
                 [index[i, m, rep, c] for i in ids for rep in range(3)])
            stats[m] = metrics(b)
            if m in (H1, H2):
                comparisons[m] = paired(a, [r for r in b for _ in range(3)] if once else b, w)
        data[c] = dict(methods=stats, paired=comparisons)
    return data


def truncation(key, label, a, b, n):
    common = min(len(a), len(b))
    affected = []
    for c in RATES:
        t = round(c*n, 9)
        if sum(e[0] <= t for e in a) != sum(e[0] <= t for e in b):
            affected.append(str(c))
    return dict(key, comparison=label, before=len(a), after=len(b),
                last_common_delta=b[common-1][0]-a[common-1][0] if common else None,
                changed_cutoffs=", ".join(affected) or "无")


def replay_stats(cases):
    first, jumps, deltas = [], [], []
    events = defaultdict(list)
    truncated = []
    prior = json.loads((AUDIT / "STOP.json").read_bytes()) if (AUDIT / "STOP.json").exists() else {}
    for folder in batches():
        for entry in records(folder, "rounds.jsonl"):
            key = dict(iid=entry["iid"], rep=entry["rep"])
            old, new = entry["old_events"], entry["new_events"]
            n = cases[entry["iid"]]["n"]
            if len(old) != len(new):
                truncated.append(truncation(key, "v2 → 本轮", old, new, n))
            if all(prior.get(k) == v for k, v in key.items()):
                stopped = prior["new_events"]
                if len(old) != len(stopped):
                    truncated.append(truncation(key, "v2 → 上次中止", old, stopped, n))
                if len(stopped) != len(new):
                    truncated.append(truncation(key, "上次中止 → 补跑", stopped, new, n))
            first.append(dict(key, **{k: entry[k] for k in
                              ("first_complete", "old_complete", "first_cpu_end", "old_cpu_end",
                               "cpu_relative", "flag_cpu", "matched_ticks")},
                              matches=len(entry["matched_cutoffs"]), events=len(entry["deltas"]),
                              old_count=len(old), new_count=len(new),
                              **(entry["event_timing"] or {})))
            jumps.extend(dict(key, **x) for x in entry["crossings"])
            deltas.extend(entry["deltas"])
            for pos, delta in enumerate(entry["deltas"], 1):
                events[pos].append(delta)
    check(len(first) == 585, "first rounds")
    csv_file(OUT / "audit.csv", first)
    csv_file(OUT / "truncations.csv", truncated, fields=[
        "iid", "rep", "comparison", "before", "after", "last_common_delta", "changed_cutoffs"])
    csv_file(OUT / "crossings.csv", jumps)
    csv_file(OUT / "cpu_over_10pct.csv", [r for r in first if r["flag_cpu"]] or [],
             fields=list(first[0]))
    per_event = []
    for i, values in sorted(events.items()):
        p10, p50, p90 = np.percentile(values, [10, 50, 90])
        per_event.append(dict(event=i, n=len(values), minimum=min(values), p10=p10,
                              median=p50, p90=p90, maximum=max(values), max_abs=max(map(abs, values))))
    csv_file(OUT / "event_timing.csv", per_event)
    drift = np.asarray([r["cpu_relative"] for r in first])
    return dict(passed=len(first), complete=sum(r["first_complete"] for r in first),
                differing_lengths=sum(r["old_count"] != r["new_count"] for r in first),
                changed_feasibility=sum(x["feasibility_changed"] for x in jumps if x["kind"] == "cutoff"),
                truncated=truncated, p90_relative=float(np.percentile(drift, 90)),
                max_relative=float(drift.max()), median_abs_relative=float(np.median(abs(drift))),
                p90_abs_relative=float(np.percentile(abs(drift), 90)),
                events=len(deltas), median_delta=median(deltas), max_delta=max(deltas),
                median_abs=median(map(abs, deltas)), max_abs=max(map(abs, deltas)),
                median_relative=median(r["cpu_relative"] for r in first),
                max_abs_relative=max(abs(r["cpu_relative"]) for r in first),
                flagged=sum(r["flag_cpu"] for r in first),
                crossings=dict(Counter(kind for _, _, kind, _ in {
                    (x["iid"], x["rep"], x["kind"], x["cpu"]) for x in jumps})))


def anytime(index):
    """Rebuild the best-over-starts trajectory on the v2 grid, checking all cutoffs."""
    by_time = {}
    for folder in batches():
        for run in records(folder, "rounds.jsonl"):
            events = []
            for r in run["rounds"]:
                for e in r["events"]:
                    if not events or e["cost"] < events[-1]["cost"]:
                        events.append(dict(e, k=r["k"]))
            by_time[run["iid"], run["rep"]] = events
    check(len(by_time) == 585, "curve coverage")
    with (OUT / "anytime.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["iid", "rep", "cpu", "state", "feasible", "best_cost", "round", "step"])
        for (iid, rep), events in sorted(by_time.items()):
            n = index[iid, B, rep, 2.]["n"]
            cuts = {round(c*n*10): c for c in RATES}
            j = 0
            for tick in range(20*n + 1):
                t = tick / 10
                while j < len(events) and events[j]["cpu"] <= t:
                    j += 1
                winner = events[j-1] if j else {}
                if tick in cuts:
                    row = index[iid, B, rep, cuts[tick]]
                    check((j, bool(j), winner.get("cost"), winner.get("k")) ==
                          (row["state"], row["feasible"], row["cost"], row["best_round"]),
                          "cutoff state", iid, rep, t)
                writer.writerow([iid, rep, t, j, int(bool(j)), winner.get("cost"),
                                 winner.get("k"), winner.get("step")])


def h2_scenarios(index, cases):
    # Planning scenarios, not estimates on held-out instances. Simulate paired
    # instance vectors, preserving dependence between budgets/repetitions.
    def differences(ids):
        return np.array([[100*mean(int(index[i, B, r, c]["feasible"]) -
                                   int(index[i, H2, r, c]["feasible"]) for r in range(3))
                          for c in RATES] for i in ids])
    x = differences(sorted(cases))
    a, b = differences(sorted(i for i in cases if cases[i]["group"] == "small")), differences(
        sorted(i for i in cases if cases[i]["group"] == "medium60"))
    result = {}
    d = x.mean(axis=1)
    bootstrap = np.random.default_rng(2026).choice(d, (20_000, len(x)), replace=True).mean(axis=1)
    result["development"] = dict(mean=float(d.mean()), ci=np.percentile(bootstrap, [2.5,97.5]).tolist())
    for label, proxy in (("small_proxy", a), ("medium_proxy", b)):
        rng = np.random.default_rng(2026)
        values = []
        for _ in range(40):
            sampled = np.concatenate([pop[rng.integers(len(pop), size=(500, size))]
                                      for pop, size in ((a, 135), (b, 60), (proxy, 60))], axis=1)
            data = np.concatenate((sampled, sampled.mean(axis=2, keepdims=True)), axis=2)
            lower = data.mean(axis=1) - 1.96*data.std(axis=1, ddof=1)/np.sqrt(data.shape[1])
            values.append(np.column_stack([(lower[:, 2] > -3) & (lower[:, 1] > 0),
                                           (lower[:, 2] > -5) & (lower[:, 1] > 0),
                                           lower[:, 3] > 0]))
        result[label] = dict(zip(("a3", "a5", "b"), (100*np.vstack(values).mean(axis=0)).tolist()))
    return result


def projection(rows, cases, workers):
    # Constructive variants reuse a deployment; stochastic cutoffs share a trajectory.
    # Charge the largest search time once plus independent checks, repairs and R1.
    seconds = {}
    for label in ("small", "medium60"):
        jobs = {}
        for r in rows:
            if r["group"] != label:
                continue
            method = r["method"].split("+")[0]
            job = jobs.setdefault((r["iid"], method, r["rep"]), [0., 0.])
            job[0] = max(job[0], float(r["search_cpu"] if "search_cpu" in r else r["cpu"]))
            if r.get("shared_from_c") is None:
                job[1] += r["final_cpu"]
                if r["method"].endswith("+RA"):
                    job[1] += r["ra_cpu"]
                if r["method"].endswith("+R1"):
                    job[1] += r["r1_cpu"]
        seconds[label] = sum(sum(v) for v in jobs.values()) / sum(
            r["group"] == label for r in cases.values())
    # Real-medium runtime unknown. Assume similar runtime to synthetic medium.
    hours = (135*seconds["small"] + 120*seconds["medium60"])/3600
    return dict(per_case_seconds=seconds, cpu_hours=hours, ideal_hours=hours/workers,
                scenario_hours=hours/(.8*workers))


def brief(summary):
    s, cal, times = summary["groups"], summary["calibration"], summary["projection"]
    overall = s["all"]
    out = []
    p = out.append
    def table(head, lines):
        p("| "+" | ".join(head)+" |")
        p("|:---"+"|---:"*(len(head)-1)+"|")
        for line in lines:
            p("| "+" | ".join(map(str, line))+" |")
        p("")
    def ci(d, field):
        if d[field] is None:
            return "—"
        return f"{d[field]:+.2f} [{d[field+'_lo']:+.2f}, {d[field+'_hi']:+.2f}]"
    def rate(r):
        return f"{r['rate']:.1f}%"
    def method(m, c):
        return overall[c]["methods"][m]
    p("# RC-ALNS-B 固定预算开发简报")
    p("")
    high = method(B, 2.)
    small, medium = (s[g][2.]["paired"][H2] for g in ("small", "medium60"))
    p(f"**开发侧主要发现**　最高档中，RC-ALNS-B 有 {high['feasible']}/{high['n']} 条可行，比 RA-MOMA-exact 多 {high['feasible']-method(H2,2.)['feasible']} 条。两者共同可行时的总体成本差区间包含零。分规模看，真实 small 可行率接近，RC-ALNS-B 成本高 {small['pct']:.2f}%，合成 medium 可行率相差 {medium['feasibility_pp']:.1f} 个百分点，RC-ALNS-B 成本低 {-medium['pct']:.2f}%。总体优势对正式面板构成敏感。")
    p("")
    p("真实 small 135 例、合成 medium 60 例，共 585 条搜索轨迹。偏移分别为 0–2、100–102。三档均取自同一条轨迹，c 表示每个任务的 CPU 秒。除 RC-ALNS-B 外，全部方法复用 3096d5ec 的开发记录。[逐次数据](combined.csv) · [组别统计](groups.csv) · [跨轮最优曲线](anytime.csv) · [完整启动日志](state_audit/shuffled/panel/rounds.jsonl)")
    p("")
    p("## 首轮核验")
    p("")
    p("26 进程批次已完成的 582 条保持原样并核对哈希。[补跑日志](state_audit/shuffled/supplement/rounds.jsonl)仅含缺失的 3 条，实际并发 3。根目录 runs.csv、rounds.jsonl、STOP.json、shuffled 和 event_audit_v2 均属早期试跑。上次中止的单条记录只用于诊断，不进入统计。最终逐次数据请使用 combined.csv。")
    p("")
    a = summary["audit"]
    p(f"历史清单 14 项哈希通过。{a['passed']} 条首轮通过改进序列核验，共比较 {a['events']} 次改进。两边自然终止时核对完整序列，遇到截断则逐位核对公共前缀，单侧截断只允许截断侧较短。历史 v2 有 5 条截断，旧日志没有步号。新日志之间另核对步号。{a['complete']} 条自然终止轨迹另核验最终部署、可行性、精确总成本与主副本计算、备份计算、通信、预留和恢复五个分项。")
    p("")
    p("**截断长度差异**。下表时间差为后者减前者，单位为 CPU 秒。列出受影响的预算系数。诊断用的上次中止轨迹按已保存事件重建截止点，不与补跑结果拼接。")
    p("")
    p(f"最终样本中有 {a['differing_lengths']} 条与 v2 改进次数不同。LIGO 补跑有 11 次改进，与 v2 的三档结果一致。上次中止的 7 次改进均与补跑的前 7 次成本、步号一致，最高档成本受截断影响，可行性未变。所有样本共 {a['changed_feasibility']} 个首轮预算截止点的可行性因计时跨界改变。")
    p("")
    table(["实例","rep","记录","改进次数","末次公共改进时间差","改变截止点 c"],
          [[x["iid"],x["rep"],x["comparison"],f"{x['before']} → {x['after']}",
            f"{x['last_common_delta']:+.6f}" if x["last_common_delta"] is not None else "—",
            x["changed_cutoffs"]] for x in a["truncated"]])
    p("**首轮 CPU 漂移**。相对漂移为本次耗时除以历史耗时再减一，包括截断轨迹。")
    p("")
    table(["统计量","中位数","P90","最大值"],
          [[label]+[f"{a[k+suffix]:+.3%}" for k in ("median","p90","max")]
           for label,suffix in (("相对漂移","_relative"),("相对漂移绝对值","_abs_relative"))])
    p(f"事件 CPU 秒新减旧的中位数 {a['median_delta']:+.6f}、最大值 {a['max_delta']:+.6f}，绝对差中位数 {a['median_abs']:.6f}、最大值 {a['max_abs']:.6f}。首轮总 CPU 相对偏差中位数 {100*a['median_relative']:+.2f}%，绝对偏差最大值 {100*a['max_abs_relative']:.2f}%，其中 {a['flagged']} 条超过 10%。见 [首轮明细](audit.csv)。")
    p("")
    p(f"逐点核查得到 {a['crossings'].get('tick',0)} 个采样点与 {a['crossings'].get('cutoff',0)} 个预算截止点跨界。按严格改进的成本确定状态，0 表示尚未可行。新旧状态均在各自时间轴上单调不退，计时偏差不用于判定失败。见 [跨界事件](crossings.csv)、[按事件序号统计](event_timing.csv) 和 [总 CPU 偏差超过 10% 的轨迹](cpu_over_10pct.csv)。步号 0 是初始化，R1 记末次迭代，同一步内依事件顺序区分。")
    p("")
    p("## 计时与校准")
    p("")
    p(f"本机 psutil 检测 {cal['physical_cores']} 个物理核，候选池 {cal['target']}。单次运行在一个进程内完成，OMP、MKL、OpenBLAS、NumExpr 各限 1 线程。按 2026 打乱后抽 24 条，开发侧仅允许新跑 RC-ALNS-B。以串行为分母，计算配对绝对相对偏差的均值，三档两项均不超过 10% 才采用。每次降低 4 个进程，最终使用 {cal['workers']} 个。两个候选池同时占用最多 24 个进程，实测差异可能受系统负载影响，校准没有直接测量满载 26 和 30 个任务的差异。重复出现的首轮日志均按改进成本及步号核对。")
    p("")
    table(["候选池","c","CPU/迭代偏差","完成迭代数偏差"],
          [[x["workers"],t["c"],f"{100*t['cpu_per_iter']:.2f}%",f"{100*t['iterations']:.2f}%"]
           for x in cal["attempts"] for t in x["stats"]])
    p("旧 RA-MOMA-exact 前 84 例串行，余下 111 例最多 24 进程。旧搜索的代数和缓存信息仅按原记录提供，未补造缺失计数。其余旧方法串行。并发会影响单位 CPU 时间内的工作量，开发差异不直接外推至正式面板。")
    p("")
    p("## 主表")
    p("")
    p("每格为可行率 / 实耗 CPU 秒均值。构造方法各实例一次，三档复用。搜索基线修补用搜索余额，耗尽后额外给予 1 CPU 秒并计入实耗。末验另计。")
    p("")
    def cell(x):
        return f"{rate(x)} / {x['cpu']:.2f}"
    head = ["方法"]+[f"c={c}" for c in RATES]
    table(head, [[m]+[cell(method(m,c)) for c in RATES] for m in SERIES if not m.endswith("+R1")])
    table(["c","平均轮数","首轮给出最佳 / 可行数","占比","平均迭代","平均全场景验证","平均缓存命中"],
          [[c,f"{x['mean_rounds']:.2f}",f"{x['best_from_first']}/{x['feasible']}",
            f"{x['first_share']:.2f}%",*[f"{x[k]:.1f}" for k in ("iterations","full_verifications","cache_hits")]]
           for c in RATES for x in [method(B,c)]])
    p("## 配对差")
    p("")
    p("RC-ALNS-B 减对照。成本差仅在共同可行的重复上计算，以对照成本为分母，负数代表节省。先实例内平均，再实例等权。实例整组 bootstrap 20,000 次，种子 2026，方括号为 95% 分位区间。")
    p("")
    table(["c","对照","可行率差 (百分点)","共同可行对 / 实例","成本差 (%)"],
          [[c,m,ci(x,"feasibility_pp"),f"{x['both']} / {x['used']}",ci(x,"pct")]
           for c in RATES for m,x in overall[c]["paired"].items()])
    p("## 预算使用")
    p("")
    p("预算和耗时均为 CPU 秒。利用率为组内实耗总和除以预算总和，允许最后一个不可中断步骤跨界。越界确认的解不进入对应截止点。首轮占比以得到可行解的轨迹为分母，成本相同保留最早确认的解。")
    p("")
    table(["规模", "c", "平均预算", "平均实耗", "利用率", "平均轮数", "首轮占比"],
          [[g,c,f"{budget:.2f}",f"{x['cpu']:.2f}",f"{100*x['cpu']/budget:.2f}%",
            f"{x['mean_rounds']:.2f}",f"{x['first_share']:.2f}%"]
           for g in ("small","medium60") for c in RATES
           for x in [s[g][c]["methods"][B]] for budget in [x["budget_mean"]]])
    p("## 规模与 SLA")
    p("")
    table(["组","c",B,H1,H2,"相对 H1 成本差 (%)","相对 H2 成本差 (%)"],
          [[g,c,*[cell(x["methods"][m]) for m in (B,H1,H2)],ci(x["paired"][H1],"pct"),ci(x["paired"][H2],"pct")]
           for g,grp in s.items() if g!="all" for c,x in grp.items()])
    p("## 附表")
    p("")
    table(head, [[m]+[cell(method(m,c)) for c in RATES] for m in SERIES if m.endswith("+R1")])
    p("## 正式测试预注册草案")
    p("")
    p("**仅为草案，未执行。H2 写法及界值待选择。**")
    p("")
    p("拟另取独立真实 small 135 例、真实 medium 60 例、合成 medium 60 例，均与开发实例无重叠，按五种工作流与三档 SLA 均衡分层。正式抽样前锁定样本量、清单、哈希和偏移 200–202。报告分规模、数据来源及合并结果。双侧 95% 区间沿用开发侧配对方法，判定基于合并面板。")
    p("")
    p("主方法 RC-ALNS-B 首轮完全沿用冻结配置。每次自然结束尚有预算便从头启动，k≥2 取 content_hash([\"rc-alns-b-v1\", 实例 ID, 原种子, k]) 低 64 位为新偏移。各轮只共享精确验证缓存。返回截止前经精确确认的最低成本可行解，同成本保留最早解，越界完成不计，始终无可行解记失败。")
    p("")
    p("方法沿用主表和附表，全体方法 × 实例 × 重复按 2026 混排。各条轨迹内部单进程，按机器复用校准并发，三档 c=0.1、0.5、2.0。实际 CPU 与墙钟、迭代或代数、全场景验证和缓存命中分别列出。搜索事件记录时刻、成本与步号，确定性复核按步号及同一步内次序进行。")
    p("")
    p("**H1** 对 Reactive-Only+RA，在 c=2.0 同时满足可行率差区间下限大于 0、共同可行成本差区间上限小于 0 才通过，无共同可行配对不能通过。")
    p("")
    p("**H2(a)** 对 RA-MOMA-exact，c=2.0 可行率差区间下限须大于预先选定的 −3 或 −5 个百分点，同时 c=0.5 下限大于 0。")
    p("")
    p("**H2(b)** 对 RA-MOMA-exact，每实例内三档可行率差等权平均后，合并区间下限大于 0 才通过。该指标是三个离散档的平均表现，未按不等距的 CPU 时间积分。")
    p("")
    p("方案 (a) 分别约束最高档和中档，需先确定最高档可接受的损失。方案 (b) 用一个指标概括三档表现，低档优势可能抵消最高档劣势。两者仅择一预注册。")
    p("")
    power = summary["power"]
    d = power["development"]
    p(f"开发侧 H2(b) 差值 {d['mean']:+.2f} 个百分点，区间 [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]。以下用 20,000 个模拟面板估算通过比例，每次以实例为单位保留各预算联合分布，按上述样本量有放回抽取，用均值减 1.96 倍标准误近似下限。真实 medium 暂无本次开发观测，以两个已有组分别代替。结果依赖代理分布，未计开发选择偏差，不构成保证。")
    p("")
    table(["真实 medium 的代理","H2(a) −3","H2(a) −5","H2(b)"],
          [[name]+[f"{power[key][x]:.2f}%" for x in ("a3","a5","b")]
           for key,name in (("small_proxy","真实 small"),("medium_proxy","合成 medium"))])
    p("100.00% 表示该代理情景下 20,000 次模拟中未观察到失败。两个代理均沿用开发侧的可行率差，无法覆盖真实 medium 出现反向差异的风险。")
    p("")
    p(f"按实测 CPU 汇总并假定真实 medium 与合成 medium 耗时相同，约需 {times['cpu_hours']:.1f} CPU 小时。并发 {cal['workers']} 时理想墙钟 {times['ideal_hours']:.1f} 小时，按 80% 利用率约 {times['scenario_hours']:.1f} 小时。不含新机器校准、输入加载和汇总。")
    return "\n".join(out)+"\n"


def main():
    verify_inputs()
    if (AUDIT / "STOP.json").exists():
        from .finish_budget_v2b import retained
        retained()
        check((ROOT / "supplement").is_dir() and not
              (ROOT / "supplement/STOP.json").exists(), "supplement required")
    rows, index, cases = combined()
    calibration = json.loads((ROOT / "calibration.json").read_bytes())
    anytime(index)
    summary = dict(samples=len(rows), seed=2026, bootstrap=20_000,
                   calibration=calibration, audit=replay_stats(cases),
                   groups={name: table(index, ids) for name, ids in groups(cases)},
                   power=h2_scenarios(index, cases),
                   projection=projection(rows, cases, calibration["workers"]))
    csv_file(OUT / "combined.csv", rows)
    groups_flat = []
    for g, data in summary["groups"].items():
        for c, points in data.items():
            for m, result in points["methods"].items():
                groups_flat.append(dict(group=g, c=c, method=m, **result,
                                        **points["paired"].get(m, {})))
    csv_file(OUT / "groups.csv", groups_flat)
    write_json(OUT / "summary.json", summary)
    with (OUT / "BRIEF_ZH.md").open("x", encoding="utf8", newline="\n") as f:
        f.write(brief(summary))
    paths = [OUT / name for name in ("BRIEF_ZH.md", "summary.json", "combined.csv", "groups.csv", "anytime.csv",
             "audit.csv", "event_timing.csv", "crossings.csv", "cpu_over_10pct.csv", "truncations.csv")]
    if (AUDIT / "STOP.json").exists():
        paths.append(AUDIT / "STOP.json")
    paths.extend(path for path in ROOT.rglob("*") if path.is_file())
    paths.extend(OUT / name for name in ("runs.csv", "rounds.jsonl", "STOP.json"))
    for previous in ("shuffled", "event_audit_v2"):
        paths.extend(path for path in (OUT / previous).rglob("*") if path.is_file())
    paths.append(OLD / "SHA256SUMS")
    with (OUT / "SHA256SUMS").open("x", encoding="utf8", newline="\n") as f:
        for path in sorted(paths):
            print(file_hash(path), path.relative_to(OUT.parents[1]).as_posix(), sep="  ", file=f)


if __name__ == "__main__":
    main()
