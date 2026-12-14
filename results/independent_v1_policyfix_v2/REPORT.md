# 严格纯策略局部重跑结果（v2）

在本批75个小/中规模实例上，Full相对两种严格纯策略的可行率均有经Holm校正后的正向证据。

仅重跑 all-active / all-passive 两组，各750条，共1500条。75个原测试实例、10次重复、1000次迭代及验证集选定的A2-off模型均不变。
Full及其余11组复用历史记录，并明确保留两代源码指纹；这不是整批实验在同一新版本下的重跑。
未受影响的Full已对一成功、一失败的小规模运行回放，部署、模式、顺序及全部非计时指标与原记录完全一致。

旧版本：`75b407f286b90d95c3de7222a6f0aa2ad9ea59a29933083eae6c7b6f4a687696`。新版本：`7ecfe730c4739f723afec893be720d89840c3ae2ad9f8e29679c830a026d3938`。
原结果目录的21021个文件内容哈希保持不变。

## 策略执行核验

检查全部1500份实际保存的部署和解哈希，而非仅相信算法标签或元数据。每条all-active输出均要求所有任务主动、2个不同故障域副本；all-passive均要求每任务被动、恰好1个副本。容量违规输出不得计为可行。
每次求解仍由原恢复仿真器完整评估；本次事后审计不再重复全部恢复仿真。

| 策略 | 运行数 | 严格策略合格 | 可行运行 | 容量违规运行 |
| --- | --- | --- | --- | --- |
| all-active | 750 | 750 | 29 | 0 |
| all-passive | 750 | 750 | 226 | 0 |

## 分规模结果

可行率先在实例内平均重复、再对实例等权。描述成本先平均每实例的成功重复，再平均有成功输出的实例；各方法成功集合可能不同，不能用柱高替代配对成本效应。

| 组别 | 规模 | 实例数 | 运行数 | 成功实例数 | 可行率% | 条件成本 |
| --- | --- | --- | --- | --- | --- | --- |
| ablation_Full | all | 75 | 750 | 41 | 41.87 | 428 |
| ablation_Full | small | 45 | 450 | 20 | 31.33 | 224.7 |
| ablation_Full | medium | 30 | 300 | 21 | 57.67 | 621.6 |
| ablation_wo_Hybrid_(all-active) | all | 75 | 750 | 4 | 3.867 | 527.6 |
| ablation_wo_Hybrid_(all-active) | small | 45 | 450 | 4 | 6.444 | 527.6 |
| ablation_wo_Hybrid_(all-active) | medium | 30 | 300 | 0 | 0 | — |
| ablation_wo_Hybrid_(all-passive) | all | 75 | 750 | 29 | 30.13 | 411 |
| ablation_wo_Hybrid_(all-passive) | small | 45 | 450 | 13 | 22.44 | 199.4 |
| ablation_wo_Hybrid_(all-passive) | medium | 30 | 300 | 16 | 41.67 | 583 |

## 更新后的13组配对比较

差值为Full减变体。可行率单位为百分点；相对成本以变体为分母，仅比较同实例/同重复双方都成功的运行，再在实例层面汇总。每个指标族的13项比较全部重新做Holm校正；其他组件的调整p也可能变化。完整95%实例bootstrap区间、t检验、Wilcoxon及样本数见summary.json和paired_comparisons.csv。

| 变体 | 可行率差pp | Holm p | 配对成本差% | Holm p | 成本配对实例数 |
| --- | --- | --- | --- | --- | --- |
| wo_Deployment_Risk | 0.4 | 1 | 1.154 | 0.07386 | 34 |
| wo_Dynamic_Resched | 31.6 | 9.977e-08 | -3.525 | 0.8196 | 10 |
| wo_Fault-Domain | 0.4 | 1 | 0.05429 | 1 | 36 |
| wo_Feasibility-First | 6.667 | 0.01495 | 0.4395 | 1 | 31 |
| wo_GCN | 1.733 | 1 | -2.349 | 0.001744 | 35 |
| wo_GCN_Destroy | -0.4 | 1 | -1.283 | 0.1604 | 35 |
| wo_GCN_Mode | 1.733 | 1 | -0.952 | 0.3733 | 34 |
| wo_Hybrid_(all-active) | 38 | 2.725e-09 | -62.81 | 0.004925 | 4 |
| wo_Hybrid_(all-passive) | 11.73 | 0.0005193 | 3.179 | 0.006036 | 28 |
| wo_Init-Diversify | 0 | 1 | 0.2688 | 1 | 39 |
| wo_Recovery_Penalty | 0 | 1 | -2.484 | 3.425e-06 | 41 |
| wo_Restart | 3.6 | 0.01956 | -0.5839 | 0.000853 | 38 |
| wo_Warm_Start | -0.5333 | 1 | 0.1868 | 1 | 38 |

## 更新后的消融图（2026-11-06）

已基于明确的v1/v2来源重画8张图，每张提供300 dpi PNG、可编辑SVG和逐点CSV；52项配对统计及Holm校正均已复算核对。

- [全部图表说明与统计口径](figures_corrected/README.md) / [图表总览](figures_corrected/preview_contact_sheet.png)
- [严格纯策略总体可行率](figures_corrected/fig_policy_feasibility.png)
- [严格纯策略分规模可行率](figures_corrected/fig_policy_feasibility_by_scale.png)
- [可行率增益与条件成本取舍](figures_corrected/fig_policy_tradeoff.png)
- [14组消融可行率总览](figures_corrected/fig_ablation_feasibility.png)
- [图表压缩包](ablation_figures_v2.zip)

严格全主动的配对条件成本只有4个共同成功实例，Wilcoxon原始p=0.125；图中保留了这一限制。恢复余量与首达可行迭代的13项配对比较经Holm校正均不显著。

## 汇报边界

此结果检验冻结模型和搜索预算下的保护策略选择，不建立所有工作流上的理论优越性。没有共同成功样本的成本比较为未定义，不能把无可行输出写成成本为零或更便宜。
新旧运行的并发数可能不同，不作跨版本墙钟加速结论。未重新训练模型、未修改SLA、未筛除失败实例，也未根据新测试结果选模型或调参。
