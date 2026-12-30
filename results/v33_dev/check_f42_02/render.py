"""Render a self-contained Chinese report from the locked decision and all 630 jobs."""
from __future__ import annotations

import csv
from html import escape
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = {"v32": "V3.2", "v33": "V3.3 · 提前 R1 开",
          "v33_noearly": "V3.3 · 提前 R1 关"}
LOAD = {"low": "低", "medium": "中", "high": "高"}
ALT = ["v33", "v33_noearly"]


def read(name):
    with (HERE / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def number(value):
    return "—" if value in (None, "") else f"{float(value):,.2f}"


def pct(value):
    if value in (None, ""):
        return "不可估"
    x = float(value)
    if 0 < abs(x) < .005:
        return f"{x:+.5f}%"
    return f"{x:+.2f}%" if x else "0.00%"


def change(value):
    c = "neutral" if value in (None, "", 0, "0.0") else ("good" if float(value) < 0 else "bad")
    return f'<strong class="{c}">{escape(pct(value))}</strong>'


def passed(ok):
    return '<b class="good">通过</b>' if ok else '<b class="bad">未通过</b>'


def band(v):
    low, high = v["interval_97_5_pct"] or (None, None)
    return f'{change(v["medium60_pct"])}<br><small>区间 [{pct(low)}, {pct(high)}]</small>'


def summary(dec):
    rows = []
    for k in ALT:
        result = dec["comparisons"][k]
        gates, rates = result["gates"], result["rates"]
        families = result["family_pct"]
        worst = max(families, key=lambda f: families[f] if families[f] is not None else float("inf"))
        counts = " · ".join(f'{rates[g][k]["instances"]}/{n}' for g, n in (("medium60", 15), ("small", 12)))
        rows.append(f'<tr><th>{LABELS[k]}</th>'
                    f'<td>{band(result)}<br>{passed(gates["lower_cost_and_interval"])}</td>'
                    f'<td>{escape(worst)} {change(families[worst])}<br>{passed(gates["every_family"])}</td>'
                    f'<td>{change(result["small_pct"])}<br>{passed(gates["small_guard"])}</td>'
                    f'<td>{counts}<br>{passed(gates["feasible_instances"])}</td>'
                    f'<td>{passed(result["passed"])}</td></tr>')
    return "".join(rows)


def details(case, seeds):
    iid = case["iid"]
    assert len(seeds) == int(case["seeds"])
    lines = []
    for s, records in sorted(seeds.items()):
        assert records.keys() == LABELS.keys()
        cells = []
        for k in LABELS:
            rec = records[k]
            url = f'raw/{int(rec["index"]):03d}.json.gz'
            price = number(rec["cost"]) if rec["feasible"] == "True" else "未达标"
            cells.append(f'<td><a href="{url}">{price}</a></td>')
        v = records["v33"]
        lines.append(f'<tr><th>{s}</th>{"".join(cells)}'
                     f'<td>{v["early_r1_calls"]} / {v["early_r1_deleted"]}</td></tr>')
    means = "".join(f'<td>{number(case[k+"_mean"])}'
                    f' <small>({case[k+"_success"]}/{case["seeds"]})</small></td>' for k in LABELS)
    changes = "".join(f'<span>{change(case[k+"_change_pct"])}</span>' for k in ALT)
    short = f'{case["family"]} · {LOAD[case["load"]]}负载 · 窗口 {case["window"]}'
    return f"""<details><summary><span>{short}</span>{changes}</summary>
      <div class="box"><code>{escape(iid)}</code><div class="scroll"><table>
      <thead><tr><th>种子</th><th>V3.2</th><th>提前 R1 开</th><th>提前 R1 关</th><th>提前裁剪调用 / 删除数</th></tr></thead>
      <tbody>{''.join(lines)}<tr><th>达标均价（成功数）</th>{means}<td>—</td></tr></tbody>
      </table></div>
      <small>与 V3.2 共同达标的种子数分别为 {case['v33_pairs']}、{case['v33_noearly_pairs']}。点击费用可读取压缩存档。</small>
      </div></details>"""


def render():
    dec = json.loads((HERE / "decision.json").read_bytes())
    audit = json.loads((HERE / "audit.json").read_bytes())["summary"]
    cases = read("instances.csv")
    runs = read("runs.csv")
    assert len(cases) == 27 and len(runs) == 630
    index = {c["iid"]: {} for c in cases}
    for r in runs:
        index[r["iid"]].setdefault(int(r["seed"]), {})[r["method"]] = r
    panels = []
    for group, title in (("medium60", "百任务主检验 · 15 例"), ("small", "小规模防退步 · 12 例")):
        inputs = [c for c in cases if c["size"] == group]
        cards = "".join(details(r, index[r["iid"]]) for r in sorted(
            inputs, key=lambda c: (c["family"], list(LOAD).index(c["load"]), c["iid"])))
        panels.append(f'<section><h2>{title}</h2><div class="labels"><span>展开查看每个种子</span>'
                      f'<span>提前 R1 开</span><span>提前 R1 关</span></div>{cards}</section>')
    selected = dec["selected"]
    title = ("保留 V3.2" if selected == "v32" else
             "选用 " + LABELS[selected] if selected else "没有唯一胜者")
    base = dec["comparisons"]["v33"]["rates"]
    fams = dec["comparisons"]["v33"]["family_pct"]
    family = "".join('<tr><th>'+f+'</th>'+''.join(
        f'<td>{change(dec["comparisons"][k]["family_pct"][f])}</td>' for k in ALT)+'</tr>' for f in fams)
    prices = "　·　".join(f'{LABELS[k]}　{v:.4f}' if v is not None else f'{LABELS[k]}　不可估'
                         for k, v in dec["medium60_common_means"].items())
    return PAGE.replace("@@PRICES@@", prices).replace("@@TITLE@@", title).replace("@@SUMMARY@@", summary(dec)).replace(
        "@@FAMILY@@", family).replace("@@PANELS@@", "".join(panels)).replace(
        "@@MED@@", str(base["medium60"]["v32"]["instances"])).replace(
        "@@SMALL@@", str(base["small"]["v32"]["instances"])).replace(
        "@@REPLAYS@@", str(audit["unique_replays"])).replace("@@LOG@@", str(audit["journal_entries"]))

PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>F4.2 · V3.3 三版本直接检验</title>
<style>
*{box-sizing:border-box}
body{margin:0 auto;padding:32px 3vw 70px;max-width:1150px;background:#f5f6f4;color:#172e43;
font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header, a{color:#04665e}header{font-size:13px;letter-spacing:.1em;font-weight:700}
h1{font-size:clamp(25px,3vw,36px);margin:4px 0}h2{font-size:19px;margin:0 0 10px}p{margin:8px 0}
section{background:white;margin:18px 0;padding:18px 22px;border:1px solid #dbe3e3;border-radius:12px}
small,.note{font-size:13px;color:#536a79}span,code{overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse}td,th{border-bottom:1px solid #dfe7eb;padding:8px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}thead,.labels{background:#f4f8f7;color:#425b68;font-size:13px}
.good{color:#007261}.bad{color:#aa3819}.neutral{color:#385467}
.scroll{overflow:auto}summary,.labels{display:grid;grid-template-columns:minmax(0,1.6fr) .8fr .8fr;gap:4px;
align-items:center;padding:10px 8px;text-align:right}span:first-child{text-align:left}
summary{border-bottom:1px solid #dae4e7;cursor:pointer}summary:hover,details[open] summary{background:#edf6f3}
summary span:first-child:before{content:"▸ ";color:#087668}details[open] summary span:first-child:before{content:"▾ "}
.box{background:#fafcfc;padding:12px}code{font-size:13px}b{font-size:13px}
@media(max-width:650px){body{padding:18px 9px;font-size:14px}section{padding:12px 9px}summary,.labels{padding:8px 3px;font-size:13px}}
</style>
<header>F4.2　/　TIGHT　/　630 次配对求解</header>
<h1>三版本检验 · @@TITLE@@</h1>
<section><h2>百任务组原单位均价</h2><p><strong>@@PRICES@@</strong></p>
<p class="note">两版都通过时，只用这 15 例的均价择优。每例在三方共同达标的种子上先平均，再对实例等权平均。下方两个区间各自以 V3.2 为对照。</p></section>
<p>两个候选都关闭故障池刷新。每任务 2 个进程 CPU 秒。<strong class="good">负数表示费用降低</strong>，
<strong class="bad">正数表示变贵</strong>。每个实例先对共同达标的种子求均价，再按实例等权计算费用变化率。</p>
<section><h2>四项判定</h2>
<div class="scroll"><table><thead><tr><th>候选</th><th>主组费用 · 97.5% 区间</th><th>最差家族 ≤ +5%</th>
<th>小组 ≤ +0.5%</th><th>达标实例 · 大 / 小</th><th>综合</th></tr></thead>
<tbody>@@SUMMARY@@</tbody></table></div>
<p class="note">主组均值和区间上界须同时低于 0。V3.2 达标实例数为 @@MED@@/15、@@SMALL@@/12，两组各自不得减少。所有门槛按未舍入数判定。</p>
</section>
<section><h2>百任务主组 · 每个家族 3 例</h2>
<table><thead><tr><th>工作流</th><th>提前 R1 开</th><th>提前 R1 关</th></tr></thead><tbody>@@FAMILY@@</tbody></table>
</section>
@@PANELS@@
<p class="note">原小试的 5 个百任务诊断输入未纳入。离线审计核对 @@LOG@@ 条日志，去重回放 @@REPLAYS@@ 份部署。</p>
<p><a href="PLAN_ZH.md">预注册</a>　<a href="decision.json">判定数据</a>　<a href="instances.csv">实例均值</a>　<a href="runs.csv">逐次费用</a>　<a href="audit.json">审计记录</a></p>
</html>"""


if __name__ == "__main__":
    out = HERE / "comparison.html"
    out.write_text(render(), encoding="utf8", newline="\n")
    print(out)
