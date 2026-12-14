# 严格纯策略修复后的消融图（v2）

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

- [fig_policy_feasibility](fig_policy_feasibility.png)：严格纯策略与Full的可行率；PPT主图，包含总体差值。 同名SVG可编辑，CSV为绘图数值。
- [fig_policy_feasibility_by_scale](fig_policy_feasibility_by_scale.png)：严格纯策略与Full的可行率；按小/中规模分别展示。 同名SVG可编辑，CSV为绘图数值。
- [fig_policy_tradeoff](fig_policy_tradeoff.png)：PPT主图：可行率增益和条件成本取舍并列展示，保留纯主动样本量限制。 同名SVG可编辑，CSV为绘图数值。
- [fig_ablation_feasibility](fig_ablation_feasibility.png)：14组消融可行率总览，标明策略/约束变动与搜索组件的区别。 同名SVG可编辑，CSV为绘图数值。
- [fig_ablation_feasibility_effects](fig_ablation_feasibility_effects.png)：13组可行率配对差、95%区间和最新Holm p值。 同名SVG可编辑，CSV为绘图数值。
- [fig_ablation_cost_effects](fig_ablation_cost_effects.png)：13组配对条件成本；分面避免全主动的大效应压缩其他组件，完整更新Holm标注。 同名SVG可编辑，CSV为绘图数值。
- [fig_ablation_safety_margin_effects](fig_ablation_safety_margin_effects.png)：13组恢复余量配对差；全部Holm校正后未显著，不将趋势写成已证实优势。 同名SVG可编辑，CSV为绘图数值。
- [fig_ablation_first_feasible_iter_effects](fig_ablation_first_feasible_iter_effects.png)：13组首达可行迭代配对差，明确迭代不等于墙钟加速。 同名SVG可编辑，CSV为绘图数值。

## 文件与复现

批量预览见preview_contact_sheet.png。instance_plot_data.csv含每实例描述数据，paired_instance_effects.csv含每实例配对差值。
recomputed_paired_statistics.json保存复算后的52项统计。figure_manifest.json保存输入/输出内容指纹和明确的v1/v2来源。
复现命令（仓库根目录）：`python analysis/independent_v1/redraw_ablation_v2.py`。
代码只生成派生图表，不运行求解器、不修改模型、原始JSON或部署快照。原主实验12张修正版图及预算/主对比配对图继续使用。
