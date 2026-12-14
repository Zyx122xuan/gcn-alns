# 严格纯策略修复与局部重跑（v2，2026-11-05）

本次修复针对 independent_v1 中 all-active / all-passive 两组名实不符的问题。
旧版两组结果保留，不再用于严格纯策略结论；新结果位于
`results/independent_v1_policyfix_v2/`。

**完成更新（北京时间2026-11-06 00:49）**：两组各750条已全部完成，1500份保存部署全部通过严格策略及解哈希核验，旧目录21021个文件内容未变。配对统计、13组Holm校正及汇报材料导出已完成，详见 [v2结果报告](../results/independent_v1_policyfix_v2/REPORT.md)。

## 实现修复

- 每个 CriticalityHybrid、HEFT、GCN 初始解在排序、验证前，所有任务统一满足指定策略。
- 五种修复算子同时约束保留任务与重新插入任务；重启使用相同约束。
- 纯主动时不得被 passive-downgrade 改回被动；纯被动时不得被 active-enhance 增加副本。
- 纯主动放置失败不再静默降级。先尝试容量可用但被截止期预筛拒绝的备份位置；仍无位置时允许保留待验证的违规候选，但不改变所要求的模式。容量、截止期或策略不合格的候选不得计为可行。
- 最终恢复验证器对这两个消融增加硬策略闸门：所有任务显式指定模式，纯被动恰好一个副本，纯主动至少两个且不超过 m_max 的不同节点副本，并满足原有故障域隔离。默认 m_max=2。
- 混合模式和其他消融不启用新闸门，不修改其SLA、恢复回放或成本定义。

物理拓扑根本无法提供两个隔离位置时，失败输出可保留主动请求及不足副本数，显式标记策略不满足并判不可行，绝不冒充被动成功。本次冻结测试集具有足够不同故障域；完成审计要求全部1500份保存部署严格合格。

## 验证

- 完整测试：79 passed，记录于 `results/independent_v1_policyfix_v2/validation_tests.xml`。
- 覆盖全部修复算子、保留/移除任务、ALNS/GCN初始化、零迭代直接返回、重启、对抗性模式预测、截止期/容量不足、无法隔离和最终闸门。
- 从历史 Full 记录选一条成功、一条失败的小规模运行，以原模型和1000次迭代完整回放：部署、模式、顺序、元数据及全部非计时指标与原记录完全一致。证据为 `unchanged_full_replay.json`。
- 原始源码已按历史manifest核对；v2只改变 solver.py、operators.py、recovery.py，并新增 protection.py。

## 冻结的重跑范围

- 原协议 train/val/test 不变；只取原75个 small/medium 测试实例。
- all-active / all-passive 各75实例 × 10次重复 = 750条；合计1500条。
- 每条最多1000次迭代，随机种子编号与旧记录相同。
- 原验证集选定的 A2-off 模型和全部配置不变，不重新训练或选择模型。
- 使用16个CPU工作进程。由于与原运行并发数可能不同，不作跨版本墙钟加速结论。
- `source/` 保存独立的源码快照，工作区以后改动不会混入已启动的工作进程。
- `rerun_plan.json` 在重跑前冻结范围、配置、源码、模型、实例及历史结果指纹。

## 完成状态与复查

`state.json` 已记录 `state=complete`、`completed_records=1500`、`strict_policy_valid_records=1500`；错误日志为空。状态复查命令：

```powershell
python results/independent_v1_policyfix_v2/run_pipeline.py --out results/independent_v1_policyfix_v2 --status
```

后台入口为 `results/independent_v1_policyfix_v2/run_pipeline.py`。运行日志为
`pipeline_stdout.log` / `pipeline_stderr.log`，逐次完成即写入 `test/raw_json/*.jsonl`，
支持断点续跑；本轮已经完成，无需再次启动。若需复核断点续跑机制，仅在确认原协调进程已经结束后执行：

```powershell
python -u results/independent_v1_policyfix_v2/run_pipeline.py --repo-root D:\zyx\gcn-alns --out results/independent_v1_policyfix_v2
```

## 已完成的自动处理

1. 检查两组各750条且 iid/rep 与原 Full 完全配对，无遗漏或重复。
2. 校验1500份保存解的身份、内容哈希、实际任务模式、副本数、故障域及可行记录的资源容量。
3. 校验整个旧 independent_v1 目录21021个文件的原始内容哈希不变。
4. 仅替换统计输入中的这两组，复用原 Full 与其他11组，并显式记录跨版本来源。对全部13个 Full-vs-variant 比较按指标族重新做 Holm 校正。
5. 生成 `REPORT.md`、`summary.json`、`policy_audit.json`、`paired_comparisons.csv` 和 `descriptive_results.csv`。
6. 以独立的 STRICT_POLICY_V2 / strict_policy_v2 文件名加入之前整理的汇报材料目录，不覆盖历史解读和数据。

## 图表更新（2026-11-06）

受影响的消融图已重画，共8张，每张含300 dpi PNG、可编辑SVG和逐点CSV。52项配对统计、区间、检验及Holm校正均从原始JSON复算一致，全部图已逐张目视检查。见 [图表说明](../results/independent_v1_policyfix_v2/figures_corrected/README.md)；已同步至汇报材料的 `08_消融图表_严格策略v2`，原主实验图不变。

在这75个小/中规模实例上，Full的可行率41.87%，严格全主动3.87%，严格全被动30.13%。Full分别提高38.00和11.73个百分点，两项实例配对检验均通过13项Holm校正。结论限于本测试配置。

成本存在取舍：在与严格全被动共同成功的28个实例、221对运行上，Full配对成本约高3.18%（Holm p=0.00604）。不能将可行率优势扩展为成本全面更低。没有共同成功样本的成本比较保持未定义。新旧版本与原始记录均保留追溯。
