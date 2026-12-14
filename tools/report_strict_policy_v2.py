"""Audit strict-policy outputs and explicitly replace two historical ablations.

No main result or historical record is overwritten. The reused Full comparator
and eleven unaffected variants retain their original version identities.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pandas as pd

from gcnalns.config import Config, _coerce_inf
from gcnalns.data.instance_builder import load_instance
from gcnalns.utils.provenance import content_hash, file_hash, write_manifest


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def audit_policy_solution(instance, solution, mode, m_max):
    """Inspect actual saved decisions, independently of solver policy metadata."""
    required = mode == "all-active"
    tasks = {str(i) for i in instance.workflow.tasks}
    placement, modes = solution["placement"], solution["mode"]
    if set(placement) != tasks or set(modes) != tasks:
        raise ValueError("Policy output does not contain exactly every workflow task")
    used_cpu = {k: 0.0 for k in instance.continuum.nodes}
    used_mem = dict(used_cpu)
    for i in tasks:
        copies = placement[i]
        if modes[i] is not required:
            raise ValueError(f"Wrong actual protection mode for task {i}")
        if len(copies) != len(set(copies)):
            raise ValueError("Duplicate replica node")
        if (required and not 2 <= len(copies) <= m_max) or (not required and len(copies) != 1):
            raise ValueError(f"Wrong actual replica count for task {i}")
        domains = []
        for k in copies:
            if k not in instance.continuum.nodes:
                raise ValueError("Unknown deployment node")
            node = instance.continuum.nodes[k]
            domains.append(node.fault_domain)
            used_cpu[k] += instance.workflow.tasks[int(i)].resource
            used_mem[k] += instance.workflow.tasks[int(i)].mem
        if required and len(domains) != len(set(domains)):
            raise ValueError("Active copies share a fault domain")
    capacity_valid = all(used_cpu[k] <= node.res_cpu + 1e-9
                         and used_mem[k] <= node.res_mem + 1e-9
                         for k, node in instance.continuum.nodes.items())
    return {"strict_policy_valid": True, "capacity_valid": capacity_valid,
            "active_tasks": len(tasks) if required else 0, "tasks": len(tasks)}


def audit_study(out, plan, mode, rows):
    study = plan["studies"][mode]
    manifest = read(out / "test/manifests" / (study["tag"] + ".json"))
    if (manifest["code"]["sha256"] != plan["new_code"]["sha256"]
            or manifest["config_sha256"] != content_hash(plan["config"])
            or manifest["protocol_sha256"] != plan["protocol_sha256"]
            or manifest["model"]["sha256"] != plan["model"]["sha256"]
            or manifest["ablation"] != study["ablation"]
            or manifest["repeats"] != plan["repeats"]
            or manifest["instances"] != plan["instances"]):
        raise ValueError("Corrected study has incompatible provenance")
    expected = {(r["iid"], rep) for r in plan["instances"] for rep in range(plan["repeats"])}
    actual = {(r["iid"], r["rep"]) for r in rows}
    if len(rows) != study["expected_records"] or len(actual) != len(rows) or actual != expected:
        raise ValueError("Corrected policy has missing, extra or duplicate runs")
    cfg = Config(_coerce_inf(plan["config"]))
    instances = {r["iid"]: load_instance(r["path"], cfg) for r in plan["instances"]}
    valid, feasible, capacity_invalid = 0, 0, 0
    for row in rows:
        if (row["evaluation_split"] != "test"
                or row["code_sha256"] != plan["new_code"]["sha256"]
                or row["model_sha256"] != plan["model"]["sha256"]
                or row["protocol_sha256"] != plan["protocol_sha256"]
                or row["experiment_id"] != manifest["experiment_id"]
                or row["tag"] != study["tag"]):
            raise ValueError("Record provenance differs from its manifest")
        target = (out / "test" / row["solution_path"]).resolve()
        if not target.is_relative_to((out / "test/solutions").resolve()):
            raise ValueError("Saved solution path escapes the study")
        if file_hash(target) != row["solution_sha256"]:
            raise ValueError("Saved solution hash mismatch")
        sol = read(target)
        if any(sol[k] != row[k] for k in ("iid", "rep", "tag", "algorithm", "experiment_id")):
            raise ValueError("Saved solution identity mismatch")
        audit = audit_policy_solution(instances[row["iid"]], sol, mode,
                                      int(plan["config"]["alns"]["m_max"]))
        if row["active_backup_ratio"] != (1.0 if mode == "all-active" else 0.0):
            raise ValueError("Recorded active ratio disagrees with the policy")
        if row["feasible"] and not audit["capacity_valid"]:
            raise ValueError("Over-capacity output was counted feasible")
        valid += 1
        feasible += bool(row["feasible"])
        capacity_invalid += not audit["capacity_valid"]
    return {"records": len(rows), "strict_policy_valid_records": valid,
            "feasible_records": feasible, "capacity_invalid_records": capacity_invalid,
            "saved_solution_hashes_verified": len(rows)}


def build_report(out):
    out = Path(out).resolve()
    plan = read(out / "rerun_plan.json")
    repo = Path(plan["repository"])
    for filename, expected in plan["frozen_inputs_sha256"].items():
        if file_hash(filename) != expected:
            raise ValueError(f"Frozen report input changed: {filename}")
    protected = read(out / "historical_files_sha256.json")
    for relative, expected in protected.items():
        if file_hash(repo / relative) != expected:
            raise ValueError(f"Historical result was changed: {relative}")
    helper_spec = importlib.util.spec_from_file_location("policyfix_helpers", out / "report_helpers.py")
    helpers = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helpers)
    historical = Path(plan["historical_root"])
    groups = {p.stem: pd.DataFrame(read(p))
              for p in (historical / "test/raw_json").glob("ablation_*.json")}
    lineage, policy_audits = {}, {}
    for mode, study in plan["studies"].items():
        path = out / "test/raw_json" / (study["tag"] + ".json")
        rows = read(path)
        policy_audits[mode] = audit_study(out, plan, mode, rows)
        groups[study["tag"]] = pd.DataFrame(rows)
        lineage[study["tag"]] = {"source": str(path), "sha256": file_hash(path),
                                 "code_sha256": plan["new_code"]["sha256"]}
    for tag in groups:
        if tag not in lineage:
            path = historical / "test/raw_json" / (tag + ".json")
            lineage[tag] = {"source": str(path), "sha256": file_hash(path),
                            "code_sha256": plan["old_code_sha256"]}
    if len(groups) != 14:
        raise ValueError("Expected Full and exactly 13 ablation comparisons")
    full = groups["ablation_Full"]
    tags = sorted(tag for tag in groups if tag != "ablation_Full")
    full_keys = set(zip(full.iid, full.rep))
    for tag, frame in groups.items():
        if len(frame) != 750 or frame.duplicated(["iid", "rep"]).any() or set(zip(frame.iid, frame.rep)) != full_keys:
            raise ValueError(f"Unpaired comparison population: {tag}")
    effects = {}
    for metric in ("feasible", "cost_total", "safety_margin", "first_feasible_iter"):
        values = [helpers.paired(full, groups[tag], metric, metric == "cost_total") for tag in tags]
        adjusted = helpers.holm([v["p_t"] for v in values])
        for tag, value, p_adj in zip(tags, values, adjusted):
            effects.setdefault(tag, {})[metric] = {**value, "p_t_holm": p_adj}
    summary_rows = []
    for tag in ["ablation_Full"] + [plan["studies"][m]["tag"] for m in plan["studies"]]:
        frame = groups[tag]
        for scale in ("all", "small", "medium"):
            selected = frame if scale == "all" else frame[frame.scale == scale]
            successful = selected[selected.feasible.astype(bool)]
            costs = successful.groupby("iid").cost_total.mean()
            summary_rows.append({"tag": tag, "scale": scale, "n_instances": selected.iid.nunique(),
                                 "n_runs": len(selected), "n_successful_instances": len(costs),
                                 "feasibility_percent": 100 * selected.groupby("iid").feasible.mean().mean(),
                                 "conditional_instance_mean_cost": float(costs.mean()) if len(costs) else None})
    policy_tags = [plan["studies"][m]["tag"] for m in plan["studies"]]
    supports_feasibility = all(effects[tag]["feasible"]["mean_difference"] > 0
                               and effects[tag]["feasible"]["p_t_holm"] is not None
                               and effects[tag]["feasible"]["p_t_holm"] < .05 for tag in policy_tags)
    claim = ("在本批75个小/中规模实例上，Full相对两种严格纯策略的可行率均有经Holm校正后的正向证据。"
             if supports_feasibility else
             "严格策略执行已核验；当前比较未同时确立Full相对两种纯策略的显著可行率优势。")
    summary = {"schema_version": 2, "records": sum(a["records"] for a in policy_audits.values()),
               "strict_policy_valid_records": sum(a["strict_policy_valid_records"] for a in policy_audits.values()),
               "historical_files_unchanged": len(protected), "policy_audits": policy_audits,
               "lineage": lineage, "ablation_paired": effects,
               "descriptive": summary_rows, "claim": claim,
               "scope": "1500 corrected runs; reuse 9000 unaffected records with explicit cross-version lineage"}
    write_manifest(summary, out / "summary.json")
    write_manifest(policy_audits, out / "policy_audit.json")
    flat = []
    for tag, fields in effects.items():
        for metric, values in fields.items():
            flat.append({"tag": tag, "metric": metric, **values})
    pd.DataFrame(flat).to_csv(out / "paired_comparisons.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(out / "descriptive_results.csv", index=False)
    table_rows = [[row[k] for k in ("tag", "scale", "n_instances", "n_runs", "n_successful_instances",
                                    "feasibility_percent", "conditional_instance_mean_cost")]
                  for row in summary_rows]
    effect_rows = [[tag.removeprefix("ablation_"), values["feasible"]["mean_difference"],
                    values["feasible"]["p_t_holm"], values["cost_total"]["mean_difference"],
                    values["cost_total"]["p_t_holm"], values["cost_total"]["n_instances"]]
                   for tag, values in effects.items()]
    report = ["# 严格纯策略局部重跑结果（v2）", "", claim, "",
              "仅重跑 all-active / all-passive 两组，各750条，共1500条。75个原测试实例、10次重复、1000次迭代及验证集选定的A2-off模型均不变。",
              "Full及其余11组复用历史记录，并明确保留两代源码指纹；这不是整批实验在同一新版本下的重跑。",
              "未受影响的Full已对一成功、一失败的小规模运行回放，部署、模式、顺序及全部非计时指标与原记录完全一致。", "",
              f"旧版本：`{plan['old_code_sha256']}`。新版本：`{plan['new_code']['sha256']}`。",
              f"原结果目录的{len(protected)}个文件内容哈希保持不变。", "",
              "## 策略执行核验", "",
              "检查全部1500份实际保存的部署和解哈希，而非仅相信算法标签或元数据。每条all-active输出均要求所有任务主动、2个不同故障域副本；all-passive均要求每任务被动、恰好1个副本。容量违规输出不得计为可行。",
              "每次求解仍由原恢复仿真器完整评估；本次事后审计不再重复全部恢复仿真。", "",
              helpers.table(["策略", "运行数", "严格策略合格", "可行运行", "容量违规运行"],
                            [[mode, a["records"], a["strict_policy_valid_records"], a["feasible_records"],
                              a["capacity_invalid_records"]] for mode, a in policy_audits.items()]), "",
              "## 分规模结果", "",
              "可行率先在实例内平均重复、再对实例等权。描述成本先平均每实例的成功重复，再平均有成功输出的实例；各方法成功集合可能不同，不能用柱高替代配对成本效应。", "",
              helpers.table(["组别", "规模", "实例数", "运行数", "成功实例数", "可行率%", "条件成本"], table_rows), "",
              "## 更新后的13组配对比较", "",
              "差值为Full减变体。可行率单位为百分点；相对成本以变体为分母，仅比较同实例/同重复双方都成功的运行，再在实例层面汇总。每个指标族的13项比较全部重新做Holm校正；其他组件的调整p也可能变化。完整95%实例bootstrap区间、t检验、Wilcoxon及样本数见summary.json和paired_comparisons.csv。", "",
              helpers.table(["变体", "可行率差pp", "Holm p", "配对成本差%", "Holm p", "成本配对实例数"], effect_rows), "",
              "## 汇报边界", "",
              "此结果检验冻结模型和搜索预算下的保护策略选择，不建立所有工作流上的理论优越性。没有共同成功样本的成本比较为未定义，不能把无可行输出写成成本为零或更便宜。",
              "新旧运行的并发数可能不同，不作跨版本墙钟加速结论。未重新训练模型、未修改SLA、未筛除失败实例，也未根据新测试结果选模型或调参。", ""]
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    # Add distinct v2 files to the previously organized presentation material.
    bundle = repo / "汇报材料_最新结果_2026-11-05"
    if bundle.is_dir():
        exports = {
            "REPORT.md": bundle / "01_先读_最新结果解读/STRICT_POLICY_V2_REPORT.md",
            "summary.json": bundle / "04_统计与原始数据/strict_policy_v2_summary.json",
            "policy_audit.json": bundle / "04_统计与原始数据/strict_policy_v2_audit.json",
            "paired_comparisons.csv": bundle / "04_统计与原始数据/strict_policy_v2_paired.csv",
            "descriptive_results.csv": bundle / "04_统计与原始数据/strict_policy_v2_descriptive.csv",
        }
        for source, target in exports.items():
            shutil.copy2(out / source, target)
    return summary
