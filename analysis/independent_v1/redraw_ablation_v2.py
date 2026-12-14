"""Redraw the affected ablations from explicit v1/v2 lineage, without rerunning.

python analysis/independent_v1/redraw_ablation_v2.py
Exports eight scientific figures as PNG/SVG/CSV, instance-level data and hashes.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
import textwrap
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/independent_v1_policyfix_v2"
sys.path.insert(0, str(SOURCE / "source/src"))
OUT = SOURCE / "figures_corrected"
FULL = "ablation_Full"
ACTIVE = "ablation_wo_Hybrid_(all-active)"
PASSIVE = "ablation_wo_Hybrid_(all-passive)"
ORDER = [FULL, "ablation_wo_GCN", "ablation_wo_GCN_Destroy", "ablation_wo_GCN_Mode",
         "ablation_wo_Warm_Start", "ablation_wo_Init-Diversify", "ablation_wo_Feasibility-First",
         "ablation_wo_Restart", "ablation_wo_Recovery_Penalty", "ablation_wo_Deployment_Risk",
         "ablation_wo_Fault-Domain", "ablation_wo_Dynamic_Resched", ACTIVE, PASSIVE]
LABELS = dict(zip(ORDER, ["Full (hybrid)", "w/o all GCN guidance", "w/o learned destroy",
    "w/o learned replica ranking", "w/o learned warm start", "w/o init. diversification",
    "w/o feasibility-first", "w/o restart", "w/o recovery penalty", "w/o deployment risk",
    "No domain isolation in repair", "Local-domain recovery", "Strict all-active", "Strict all-passive"]))
METRICS = ("feasible", "cost_total", "safety_margin", "first_feasible_iter")
BLUE, ORANGE, GRAY, LIGHT = "#0072B2", "#D55E00", "#5F6368", "#B9C5CD"
SOURCE_NOTE = "Source: independent_v1 + strict-policy v2; 75 fixed small/medium instances, 10 seeds per configuration."
VERSION_NOTE = "Only the 2 pure-policy groups are rerun; Full and 11 unaffected groups retain their original records."
PAIR_NOTE = ("Points are means of instance-level paired differences; bars are unadjusted 95% instance-bootstrap intervals. "
             "pH is the paired t-test p adjusted by Holm over all 13 comparisons within each metric; n counts paired instances. "
             "A bootstrap interval excluding zero does not by itself imply Holm significance.")
CONDITION_NOTE = ("Cost, recovery margin and first-feasible iteration use only matched instance/seed runs where both methods succeed, "
                  "then average within each instance. Sample populations differ across comparisons.")
INPUT_HASHES, FIGURES = {}, {}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "regular", "svg.fonttype": "none",
                     "savefig.facecolor": "white"})


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    INPUT_HASHES[path.relative_to(ROOT).as_posix()] = sha(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def p_text(p):
    if p is None:
        return "undefined"
    if p >= .9995:
        return "1.00"
    return f"{p:.2e}" if p < .001 else f"{p:.4f}"


def interval(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, np.nan, 0
    mean = float(values.mean())
    if len(values) < 2 or np.allclose(values, values[0], rtol=0, atol=1e-12):
        return mean, np.nan, np.nan, len(values)
    draws = np.random.default_rng(2026).choice(values, (2000, len(values)), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975])
    return mean, float(lo), float(hi), len(values)


def assert_same(actual, expected, label):
    if expected is None:
        assert actual is None, label
    else:
        assert np.allclose(actual, expected, rtol=1e-10, atol=1e-10), (label, actual, expected)


def paired_instance_values(left, right, metric):
    columns = ["iid", "rep", "feasible"] + ([] if metric == "feasible" else [metric])
    paired = left[columns].merge(right[columns], on=["iid", "rep"], suffixes=("_full", "_variant"),
                                 validate="one_to_one")
    if metric != "feasible":
        paired = paired[paired.feasible_full.astype(bool) & paired.feasible_variant.astype(bool)]
    a = pd.to_numeric(paired[metric + "_full"], errors="coerce").astype(float)
    b = pd.to_numeric(paired[metric + "_variant"], errors="coerce").astype(float)
    valid = np.isfinite(a) & np.isfinite(b)
    if metric == "first_feasible_iter":
        valid &= (a >= 0) & (b >= 0)
    delta = a[valid] - b[valid]
    if metric == "feasible":
        delta *= 100
    elif metric == "cost_total":
        delta = delta / b[valid].abs().clip(lower=1e-12) * 100
    data = pd.DataFrame({"iid": paired.loc[valid, "iid"], "difference": delta})
    return data.groupby("iid").difference.agg(["mean", "count"]).reset_index()


def load_verified():
    state, summary, plan = (read(SOURCE / n) for n in ("state.json", "summary.json", "rerun_plan.json"))
    assert state["state"] == "complete" and state["completed_records"] == 1500
    assert summary["strict_policy_valid_records"] == 1500
    assert set(summary["lineage"]) == set(ORDER)
    groups = {}
    for tag, info in summary["lineage"].items():
        path = Path(info["source"])
        assert sha(path) == info["sha256"], f"Source hash mismatch: {tag}"
        frame = pd.DataFrame(read(path))
        assert len(frame) == 750 and frame.iid.nunique() == 75
        assert not frame.duplicated(["iid", "rep"]).any()
        assert set(frame.tag) == {tag} and set(frame.evaluation_split) == {"test"}
        assert set(frame.code_sha256) == {info["code_sha256"]}
        assert set(frame.protocol_sha256) == {plan["protocol_sha256"]}
        assert set(frame.model_sha256) == {plan["model"]["sha256"]}
        assert (frame.groupby("iid").size() == 10).all()
        assert frame.groupby("scale").iid.nunique().to_dict() == {"medium": 30, "small": 45}
        assert np.allclose(frame[["cost_compute", "cost_comm", "cost_reserve", "cost_recovery"]].sum(axis=1),
                           frame.cost_total, rtol=1e-10, atol=1e-8)
        if tag in (ACTIVE, PASSIVE):
            assert info["code_sha256"] == plan["new_code"]["sha256"]
            assert (frame.active_backup_ratio == (1 if tag == ACTIVE else 0)).all()
        else:
            assert info["code_sha256"] == plan["old_code_sha256"]
        groups[tag] = frame
    keys = set(zip(groups[FULL].iid, groups[FULL].rep))
    assert all(set(zip(frame.iid, frame.rep)) == keys for frame in groups.values())
    helper_path = SOURCE / "report_helpers.py"
    INPUT_HASHES[helper_path.relative_to(ROOT).as_posix()] = sha(helper_path)
    spec = importlib.util.spec_from_file_location("ablation_figure_helpers", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    tags = sorted(set(groups) - {FULL})
    paired_rows = []
    for metric in METRICS:
        results = [helper.paired(groups[FULL], groups[tag], metric, metric == "cost_total") for tag in tags]
        corrected = helper.holm([r["p_t"] for r in results])
        for tag, result, adjusted in zip(tags, results, corrected):
            result["p_t_holm"] = adjusted
            expected = summary["ablation_paired"][tag][metric]
            for field in expected:
                assert_same(result[field], expected[field], f"{tag}/{metric}/{field}")
            per_instance = paired_instance_values(groups[FULL], groups[tag], metric)
            assert len(per_instance) == result["n_instances"]
            assert int(per_instance["count"].sum()) == result["n_paired_runs"]
            assert_same(per_instance["mean"].mean(), result["mean_difference"], f"{tag}/{metric}/recomputed-instance-mean")
            for row in per_instance.to_dict("records"):
                paired_rows.append({"tag": tag, "metric": metric, "iid": row["iid"],
                                    "difference": row["mean"], "n_matched_runs": row["count"]})
    records = []
    for tag, frame in groups.items():
        for iid, rows in frame.groupby("iid"):
            success = rows[rows.feasible.astype(bool)]
            record = {"tag": tag, "iid": iid, "scale": rows.scale.iloc[0],
                      "sla_scenario": rows.sla_scenario.iloc[0], "n_runs": len(rows),
                      "n_successful_runs": len(success), "feasibility_percent": float(100 * rows.feasible.mean())}
            for metric in METRICS[1:]:
                values = pd.to_numeric(success[metric], errors="coerce")
                values = values[np.isfinite(values)]
                if metric == "first_feasible_iter":
                    values = values[values >= 0]
                record[metric] = float(values.mean()) if len(values) else np.nan
            records.append(record)
    instance = pd.DataFrame(records)
    for expected in summary["descriptive"]:
        selected = instance[instance.tag == expected["tag"]]
        if expected["scale"] != "all":
            selected = selected[selected.scale == expected["scale"]]
        assert_same(selected.feasibility_percent.mean(), expected["feasibility_percent"], "descriptive rate")
        assert int(selected.cost_total.notna().sum()) == expected["n_successful_instances"]
        actual = float(selected.cost_total.mean()) if selected.cost_total.notna().any() else None
        assert_same(actual, expected["conditional_instance_mean_cost"], "descriptive conditional cost")
    print("Verified 10,500 source records and reproduced 52 paired estimates, intervals, tests and Holm p values.", flush=True)
    return groups, instance, summary, plan, pd.DataFrame(paired_rows)


def finish(fig, name, data, title, note, purpose):
    caption = SOURCE_NOTE + " " + note + " " + VERSION_NOTE
    fig.text(.5, .012, "\n".join(textwrap.wrap(caption, 153)), ha="center", va="bottom", fontsize=8.2)
    data.to_csv(OUT / (name + ".csv"), index=False)
    fig.canvas.draw()
    fig.savefig(OUT / (name + ".png"), dpi=300)
    fig.savefig(OUT / (name + ".svg"))
    plt.close(fig)
    FIGURES[name] = {"title": title, "caption": caption, "purpose_zh": purpose,
                     "formats": ["png", "svg", "csv"]}


def color_for(tag):
    return BLUE if tag == FULL else ORANGE if tag == ACTIVE else GRAY if tag == PASSIVE else LIGHT


def policy_feasibility(instance, groups, by_scale=False):
    scales = ("small", "medium") if by_scale else ("all",)
    tags = [FULL, ACTIVE, PASSIVE]
    fig, axes = plt.subplots(1, len(scales), figsize=(12.8, 5.8) if by_scale else (10.8, 5.8),
                             squeeze=False)
    fig.subplots_adjust(left=.085, right=.97, bottom=.27, top=.82, wspace=.24)
    data = []
    for ax, scale in zip(axes.flat, scales):
        source = instance if scale == "all" else instance[instance.scale == scale]
        for x, tag in enumerate(tags):
            sub = source[source.tag == tag]
            mean, lo, hi, n = interval(sub.feasibility_percent)
            ax.bar(x, mean, width=.58, color=color_for(tag))
            if np.isfinite(lo):
                ax.errorbar(x, mean, yerr=[[max(0, mean-lo)], [max(0, hi-mean)]], fmt="none",
                            ecolor="0.15", capsize=4, linewidth=1.15)
            top = max(mean, hi) if np.isfinite(hi) else mean
            count = int(sub.n_successful_runs.sum())
            ax.text(x, top + 2.2, f"{mean:.2f}%", ha="center", va="bottom", fontsize=12, color=color_for(tag))
            ax.text(x, -8.5, f"{count}/{int(sub.n_runs.sum())} runs", ha="center", fontsize=9, color=".35")
            data.append({"tag": tag, "scale": scale, "mean_percent": mean,
                         "ci95_low": lo, "ci95_high": hi, "n_instances": n,
                         "n_successful_runs": count, "n_runs": int(sub.n_runs.sum())})
        ax.set_xticks(range(3), ["Full\n(hybrid)", "Strict\nall-active", "Strict\nall-passive"])
        ax.tick_params(axis="x", length=0, pad=24)
        ax.set_ylim(0, 100)
        ax.set_ylabel("SLA-feasible rate (instance mean, %)")
        ax.set_xlabel("Protection-policy configuration", labelpad=10)
        ax.grid(axis="y", color=".90")
        ax.set_axisbelow(True)
        if by_scale:
            ax.set_title(f"{scale.capitalize()} ({45 if scale == 'small' else 30} instances)", pad=14)
    title = "Strict protection policies: SLA feasibility" + (" by scale" if by_scale else "")
    fig.suptitle(title, y=.97, fontsize=16)
    if not by_scale:
        fig.text(.5, .89, "Full versus all-active: +38.00 pp   |   Full versus all-passive: +11.73 pp",
                 ha="center", fontsize=11, color=BLUE)
    note = ("All runs included. Average seeds within each instance, then equally weight instances. "
            "95% instance-bootstrap intervals (2,000 resamples); omit for constant samples. "
            "Counts below bars are successful/total optimizer runs, not independent sample sizes.")
    if not by_scale:
        note += " Overall paired Holm pH: all-active 2.72e-09; all-passive 5.19e-04."
    name = "fig_policy_feasibility_by_scale" if by_scale else "fig_policy_feasibility"
    finish(fig, name, pd.DataFrame(data), title, note,
           "严格纯策略与Full的可行率；" + ("按小/中规模分别展示。" if by_scale else "PPT主图，包含总体差值。"))


def ablation_feasibility(instance):
    fig, ax = plt.subplots(figsize=(12.3, 8.6))
    fig.subplots_adjust(left=.30, right=.93, top=.88, bottom=.19)
    data = []
    for y, tag in enumerate(ORDER):
        sub = instance[instance.tag == tag]
        mean, lo, hi, n = interval(sub.feasibility_percent)
        ax.barh(y, mean, height=.63, color=color_for(tag))
        if np.isfinite(lo):
            ax.errorbar(mean, y, xerr=[[max(0, mean-lo)], [max(0, hi-mean)]], fmt="none",
                        ecolor=".18", capsize=3, linewidth=.95)
        endpoint = max(mean, hi) if np.isfinite(hi) else mean
        ax.text(endpoint + 1.2, y, f"{mean:.2f}%", va="center", fontsize=10)
        data.append({"tag": tag, "mean_percent": mean, "ci95_low": lo, "ci95_high": hi,
                     "n_instances": n, "n_successful_runs": int(sub.n_successful_runs.sum())})
    baseline = float(instance[instance.tag == FULL].feasibility_percent.mean())
    ax.axvline(baseline, color=BLUE, linewidth=1, linestyle="--")
    ax.axhline(9.5, color=".8", linewidth=.8)
    ax.set_yticks(range(len(ORDER)), [LABELS[tag] for tag in ORDER])
    ax.invert_yaxis()
    ax.set_xlim(0, 75)
    ax.set_xlabel("SLA-feasible rate (instance mean, %)")
    ax.set_ylabel("Ablation / policy configuration")
    ax.grid(axis="x", color=".91")
    ax.set_axisbelow(True)
    title = "Updated ablation comparison: SLA-feasible rate"
    ax.set_title(title, pad=18, fontsize=15)
    finish(fig, "fig_ablation_feasibility", pd.DataFrame(data), title,
           "All 14 configurations; 75 instances each. Seeds averaged within instance; 95% instance-bootstrap intervals. "
           "The bottom four variants change repair constraints or recovery/protection policy, not only search heuristics.",
           "14组消融可行率总览，标明策略/约束变动与搜索组件的区别。")


def effect_frame(summary, metric, tags):
    rows = []
    for tag in tags:
        effect = summary["ablation_paired"][tag][metric]
        rows.append({"tag": tag, "metric": metric, "mean_difference": effect["mean_difference"],
                     "ci95_low": effect["ci95"][0] if effect["ci95"] else np.nan,
                     "ci95_high": effect["ci95"][1] if effect["ci95"] else np.nan,
                     "n_instances": effect["n_instances"], "n_paired_runs": effect["n_paired_runs"],
                     "p_t": effect["p_t"], "p_wilcoxon": effect["p_wilcoxon"], "p_t_holm": effect["p_t_holm"]})
    return pd.DataFrame(rows)


def forest(ax, data, xlabel, limits=None):
    for y, row in data.reset_index(drop=True).iterrows():
        significant = row.p_t_holm is not None and row.p_t_holm < .05
        unfavorable = row.metric == "cost_total" and row.mean_difference > 0
        color = (ORANGE if unfavorable else BLUE) if significant else GRAY
        if np.isfinite(row.ci95_low) and row.ci95_high > row.ci95_low:
            ax.errorbar(row.mean_difference, y,
                        xerr=[[max(0, row.mean_difference-row.ci95_low)],
                              [max(0, row.ci95_high-row.mean_difference)]],
                        fmt="none", capsize=3, color=color, linewidth=1.3)
        ax.plot(row.mean_difference, y, "o", markersize=6,
                markerfacecolor=color if significant else "white", markeredgecolor=color, markeredgewidth=1.3)
        ax.text(1.025, y, f"{int(row.n_instances):2d} / {p_text(row.p_t_holm)}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=9, clip_on=False)
    ax.text(1.025, 1.025, "n / Holm pH", transform=ax.transAxes, fontsize=9, color=".3")
    ax.set_yticks(range(len(data)), [LABELS[tag] for tag in data.tag])
    ax.set_ylim(len(data)-.45, -.7)
    ax.axvline(0, color=".45", linestyle="--", linewidth=.9)
    ax.grid(axis="x", color=".92")
    ax.set_axisbelow(True)
    if limits:
        ax.set_xlim(*limits)
    else:
        lo = min(0, float(data.ci95_low.min()))
        hi = max(0, float(data.ci95_high.max()))
        pad = max((hi-lo)*.10, .1)
        ax.set_xlim(lo-pad, hi+pad)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Variant compared with Full")


def effect_legend(fig, y):
    fig.legend(handles=[Line2D([], [], marker="o", color=BLUE, linestyle="none", label="Holm pH < 0.05"),
                        Line2D([], [], marker="o", color=GRAY, markerfacecolor="white", linestyle="none", label="Holm pH >= 0.05")],
               loc="upper center", bbox_to_anchor=(.57, y), ncol=2, frameon=False, fontsize=10)


def single_effect(summary, metric, name, title, xlabel, note, purpose):
    data = effect_frame(summary, metric, ORDER[1:])
    fig, ax = plt.subplots(figsize=(12.9, 8.5))
    fig.subplots_adjust(left=.295, right=.80, top=.85, bottom=.21)
    forest(ax, data, xlabel)
    ax.axhline(8.5, color=".82", linewidth=.8)
    fig.suptitle(title, y=.97, fontsize=15)
    effect_legend(fig, .935)
    finish(fig, name, data, title, PAIR_NOTE + " " + note, purpose)


def cost_effects(summary):
    detail = effect_frame(summary, "cost_total", ORDER[1:-2])
    policies = effect_frame(summary, "cost_total", [ACTIVE, PASSIVE])
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 10.4), gridspec_kw={"height_ratios": [11, 3]})
    fig.subplots_adjust(left=.295, right=.80, top=.87, bottom=.18, hspace=.52)
    forest(axes[0], detail, "Relative cost difference: Full minus variant (%)", limits=(-9, 5))
    forest(axes[1], policies, "Relative cost difference: Full minus policy (%)", limits=(-77, 12))
    axes[0].set_title("Search / constraint variants (detail scale)", fontsize=11, pad=15)
    axes[1].set_title("Strict protection policies (wider scale)", fontsize=11, pad=15)
    title = "Paired deployment-cost effects: lower values favor Full"
    fig.suptitle(title, y=.975, fontsize=15)
    effect_legend(fig, .946)
    note = (CONDITION_NOTE + " Cost is relative to the variant. The two panels use different x-axis ranges. "
            "Strict all-active has only 4 paired instances / 27 paired runs, all small; its unadjusted Wilcoxon p=0.125. "
            "Full costs +3.18% versus strict all-passive on 28 paired instances / 221 paired runs.")
    finish(fig, "fig_ablation_cost_effects", pd.concat([detail.assign(panel="detail"), policies.assign(panel="policy")]),
           title, PAIR_NOTE + " " + note,
           "13组配对条件成本；分面避免全主动的大效应压缩其他组件，完整更新Holm标注。")


def policy_tradeoff(summary):
    tags = [ACTIVE, PASSIVE]
    feasible = effect_frame(summary, "feasible", tags)
    costs = effect_frame(summary, "cost_total", tags)
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0), sharey=True)
    fig.subplots_adjust(left=.19, right=.97, top=.78, bottom=.30, wspace=.32)
    for ax, data, title, xlabel, limits, suffix in (
            (axes[0], feasible, "Feasibility gain (75 paired instances)", "Full minus policy (percentage points)", (-3, 55), " pp"),
            (axes[1], costs, "Cost change on matched successful runs", "Relative cost difference (%)", (-78, 14), "%")):
        for y, row in data.iterrows():
            color = ORANGE if row.metric == "cost_total" and row.mean_difference > 0 else BLUE
            ax.errorbar(row.mean_difference, y,
                        xerr=[[row.mean_difference-row.ci95_low], [row.ci95_high-row.mean_difference]],
                        fmt="o", color=color, capsize=4, markersize=7)
            ax.annotate(f"{row.mean_difference:+.2f}{suffix}", (row.mean_difference, y),
                        xytext=(0, 14), textcoords="offset points", ha="center", fontsize=12, color=color)
            ax.annotate(f"n={int(row.n_instances)}; pH={p_text(row.p_t_holm)}", (row.mean_difference, y),
                        xytext=(0, -22), textcoords="offset points", ha="center", fontsize=9, color=".3")
        ax.axvline(0, color=".5", linestyle="--", linewidth=1)
        ax.set_xlim(*limits)
        ax.set_ylim(1.55, -.65)
        ax.set_xticks(np.arange(0, 51, 10) if ax is axes[0] else [-75, -50, -25, 0])
        ax.set_title(title, fontsize=11, pad=18)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color=".91")
        ax.set_axisbelow(True)
    axes[0].set_yticks([0, 1], ["Full vs.\nstrict all-active", "Full vs.\nstrict all-passive"])
    axes[0].set_ylabel("Protection-policy comparison")
    title = "Hybrid protection: feasibility gains with a conditional-cost tradeoff"
    fig.suptitle(title, y=.96, fontsize=15)
    note = ("Full minus each strict policy. Cost is relative to that policy and conditioned on matched successes. "
            "95% instance-bootstrap intervals; pH is Holm-adjusted paired t-test p across 13 comparisons per metric. "
            "Strict all-active cost: only 4 small instances / 27 pairs (Wilcoxon p=0.125); strict all-passive: 28 instances / 221 pairs.")
    finish(fig, "fig_policy_tradeoff", pd.concat([feasible, costs]), title, note,
           "PPT主图：可行率增益和条件成本取舍并列展示，保留纯主动样本量限制。")


def contact_sheet():
    tiles = []
    for name in FIGURES:
        with Image.open(OUT / (name + ".png")) as source:
            thumb = source.convert("RGB")
            thumb.thumbnail((900, 630))
            tile = Image.new("RGB", (940, 680), "white")
            tile.paste(thumb, ((940-thumb.width)//2, 28+(630-thumb.height)//2))
            ImageDraw.Draw(tile).text((15, 8), name, fill="black")
            tiles.append(tile)
    sheet = Image.new("RGB", (1880, 680*4), "#dddddd")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % 2)*940, (index//2)*680))
    sheet.save(OUT / "preview_contact_sheet.png")


def write_readme():
    notes = """# 严格纯策略修复后的消融图（v2）

日期：2026-11-06。8张英文科学图，每张包含300 dpi PNG、可编辑SVG和逐点CSV。
数据来自75个原small/medium测试实例，每配置10次重复，共14组、10500条。
只有严格全主动/全被动两组使用新重跑的1500条；Full和其他11组复用原9000条，来源明确记录在figure_manifest.json。

## PPT优先使用

- fig_policy_feasibility：总体可行率，Full 41.87%、严格全主动3.87%、严格全被动30.13%。
- fig_policy_feasibility_by_scale：小/中规模分开展示，避免混合规模掩盖差异。
- fig_policy_tradeoff：Full可行率分别提高38.00和11.73个百分点；共同成功运行中，相对全被动条件成本高3.18%。
- fig_ablation_feasibility：14组完整消融可行率。

## 统计口径

- 实例是独立统计单位；先在实例内平均随机重复。75个实例中small=45、medium=30，不包括large。
- 误差线为2000次实例bootstrap、seed=2026的95%区间。总体描述图在75实例上直接重采样；分规模图在各自实例内重采样。
- 配对差值统一为Full减变体。可行率用百分点；相对成本以变体为分母，负值表示Full更便宜。
- 成本、恢复余量、首达可行迭代仅比较同iid/rep双方均成功的运行，再平均每实例差值。不同对比的成功子集不同。
- 图中的pH是13项Full-vs-variant配对t检验的逐指标族Holm校正值；全部52项均已从原始JSON复算并与v2汇总一致。
- 实心点表示pH<0.05，空心点表示未达该阈值。bootstrap区间本身没有做多重校正，跨不跨零不能替代pH判断。
- 严格全主动的条件成本只有4个共同成功实例（均small）、27对运行。t检验经Holm校正显著，但Wilcoxon原始p=0.125，证据受小样本和推断方法差异限制。不能把-62.81%扩展成普遍降本幅度。
- 严格全被动的条件成本比较有28个实例、221对运行：Full约高3.18%，Holm pH=0.00604。可行率优势不等于成本全面更低。
- 首达可行迭代不是实测墙钟时间；本次13项迭代比较经Holm校正均不显著。
- Local-domain recovery和域隔离修复开关改变策略/构造约束，应与纯搜索组件消融区分。
- 旧标签w/o GCN Mode在最终A2-off模型下对应学习副本排序开关，图中标为w/o learned replica ranking，不作为独立模式头研究。

## 全部图表

"""
    for name, info in FIGURES.items():
        notes += f"- [{name}]({name}.png)：{info['purpose_zh']} 同名SVG可编辑，CSV为绘图数值。\n"
    notes += """
## 文件与复现

批量预览见preview_contact_sheet.png。instance_plot_data.csv含每实例描述数据，paired_instance_effects.csv含每实例配对差值。
recomputed_paired_statistics.json保存复算后的52项统计。figure_manifest.json保存输入/输出内容指纹和明确的v1/v2来源。
复现命令（仓库根目录）：`python analysis/independent_v1/redraw_ablation_v2.py`。
代码只生成派生图表，不运行求解器、不修改模型、原始JSON或部署快照。原主实验12张修正版图及预算/主对比配对图继续使用。
"""
    (OUT / "README.md").write_text(notes, encoding="utf-8")


def main():
    groups, instance, summary, plan, per_instance = load_verified()
    OUT.mkdir(parents=True, exist_ok=True)
    instance.to_csv(OUT / "instance_plot_data.csv", index=False)
    per_instance.to_csv(OUT / "paired_instance_effects.csv", index=False)
    # Verified values, not a new statistical specification.
    (OUT / "recomputed_paired_statistics.json").write_text(
        json.dumps(summary["ablation_paired"], indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    policy_feasibility(instance, groups)
    policy_feasibility(instance, groups, by_scale=True)
    policy_tradeoff(summary)
    ablation_feasibility(instance)
    single_effect(summary, "feasible", "fig_ablation_feasibility_effects",
                  "Paired feasibility effects: Full minus each variant",
                  "Feasible-rate difference (percentage points; positive favors Full)",
                  "All 75 instances enter each feasibility comparison. The bottom four variants change constraints or recovery/protection policy.",
                  "13组可行率配对差、95%区间和最新Holm p值。")
    cost_effects(summary)
    single_effect(summary, "safety_margin", "fig_ablation_safety_margin_effects",
                  "Paired recovery-margin effects: no Holm-significant difference",
                  "Recovery safety-margin difference (seconds; positive favors Full)",
                  CONDITION_NOTE + " All 13 Holm-adjusted tests are nonsignificant. A higher conditional margin is not itself a lower violation rate.",
                  "13组恢复余量配对差；全部Holm校正后未显著，不将趋势写成已证实优势。")
    single_effect(summary, "first_feasible_iter", "fig_ablation_first_feasible_iter_effects",
                  "Paired first-feasible iteration: no Holm-significant difference",
                  "First-feasible iteration difference (iterations; negative is earlier)",
                  CONDITION_NOTE + " All 13 Holm-adjusted tests are nonsignificant. Iteration counts are not measured wall-clock time to feasibility.",
                  "13组首达可行迭代配对差，明确迭代不等于墙钟加速。")
    assert len(FIGURES) == 8
    write_readme()
    contact_sheet()
    for relative, expected in INPUT_HASHES.items():
        assert sha(ROOT / relative) == expected, f"Figure input changed during rendering: {relative}"
    protected_path = SOURCE / "historical_files_sha256.json"
    protected = json.loads(protected_path.read_text(encoding="utf-8"))
    assert all(sha(ROOT / relative) == expected for relative, expected in protected.items())
    manifest = {"schema_version": 2, "date": datetime.now(timezone(timedelta(hours=8))).isoformat(),
                "records": 10500, "new_policy_records": 1500, "reused_records": 9000,
                "instances": 75, "instance_allocation": {"small": 45, "medium": 30},
                "configurations": 14, "paired_comparisons_recomputed": 52,
                "protocol_sha256": plan["protocol_sha256"], "model_sha256": plan["model"]["sha256"],
                "lineage": summary["lineage"], "source_files_sha256": INPUT_HASHES,
                "historical_files_verified_unchanged": len(protected),
                "render_script_sha256": sha(__file__), "figures": FIGURES,
                "output_files_sha256": {p.name: sha(p) for p in sorted(OUT.iterdir())
                                         if p.is_file() and p.name != "figure_manifest.json"}}
    (OUT / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    archive = SOURCE / "ablation_figures_v2.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(OUT.iterdir()):
            if path.is_file():
                bundle.write(path, path.name)
        bundle.write(Path(__file__), "redraw_ablation_v2.py")
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
    target = ROOT / "汇报材料_最新结果_2026-11-05/08_消融图表_严格策略v2"
    target.mkdir(parents=True, exist_ok=True)
    for path in OUT.iterdir():
        if path.is_file():
            shutil.copy2(path, target / path.name)
            assert sha(path) == sha(target / path.name)
    shutil.copy2(archive, target.parent / archive.name)
    print(f"REDRAW COMPLETE: {len(FIGURES)} figures, each PNG 300 dpi + SVG + CSV.", flush=True)
    print(f"Historical result files unchanged: {len(protected)}", flush=True)
    print(f"Output: {OUT}\nPresentation material: {target}\nArchive: {archive}", flush=True)


if __name__ == "__main__":
    main()
