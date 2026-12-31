# RA-MOMA 快速评估验收

任务 U 的 [RA-MOMA 旧参数选择](../baseline_pilot/REPORT_ZH.md)使用完整双侧报告。本次将目标评估改用单侧峰值。F4.2 和 F4.3 默认启用，`RAMOMAF2(..., fast=False)` 可复用旧路径。其他模型仍走原路径。离线复核另用 `verify_f4(fast=False)` 的慢速参考实现，二者含义不同。

## 1　部署与目标逐位相同

[compare.py](compare.py) 选取 5 个小规模 DAX、5 个百任务开发实例，均为高负载 tight。每例含 100 份随机部署、10 份实际容量超限部署和单副本、全备份各 1 份。每条路径还重复检查 20 份部署的缓存命中。使用任务 U 的机器利用率抽取，未调整输入。见[逐份核对](compare.json)。

|重读策略|相等部署|容量超限|已核对故障数|每条路径缓存命中|
|---|---:|---:|---:|---:|
|F4.2 request|1120/1120|100|368753|200|
|F4.3 file|1120/1120|100|368753|200|

分别通过两条实际目标评估路径。正常工期、费用、可行性、最坏交付、最大任务延期、违规量及逐故障峰值摘要全部一致。结构、容量不合格时沿用旧的无穷峰值和原违规量计算。通过结构与容量检查后即使已经超时限也遍历全部故障，与正常工期一起取最大值。保留原验证器的单次运行缓存、作用域和部署顺序，额外区分峰值缓存与完整报告。

## 2　搜索轨迹保持一致

[prefix.py](prefix.py) 按[规则](RULES_ZH.md)复跑旧下标 004、011、100、236，核对 [6,499 次预算内评估及 49 次最低费用事件](prefix.json)。达标标记和结构或容量不合格标记逐项相同，最低费用事件的评估序号、费用、备份数和部署摘要逐项相同。最终部署还逐项核对了映射顺序。旧预算外结束的两次评估标记也相同，未参与计分。CPU 时间戳仅用于预算判断。

## 3　其他基线未发现多余的完整报告

审查任务 U 实际调用链，并用[小型用例](../../../tests/test_ramoma_f43_fast.py)监测验证器入口。以下路径均请求 `feasibility_only=True`，无需改动。

- [最长优先搜索](../../../src/gcnalns/algorithms/longest_first_search.py)和[BA-HEFT 规则](../../../src/gcnalns/algorithms/ba_rules_f42.py)的计时类均复用 [`_Trials.check`](../../../src/gcnalns/algorithms/longest_first.py)，确定性最长优先也用相同入口。
- [R1](../../../src/gcnalns/algorithms/alns/pruning.py) 调用各自的 `_full_eval`，沿用上述入口。RA-MOMA 的独立 R1 分支用 [`ExactTrials._full_eval`](../../v3_dev/run_t1.py)，显式只判断可行性。
- [任务 U 的未裁剪 BA-HEFT 与单副本构造](../baseline_pilot/run.py)也只做可行性筛查。离线完整报告不计入搜索时间。

## 复核方式

在仓库根目录依次运行下列命令。已有核验文件会与重建结果比对。重选的运行命令与时间限制见[规则](RULES_ZH.md)。

```powershell
python -B results/f43_dev/ramoma_fast/compare.py --workers 22
python -B results/f43_dev/ramoma_fast/prefix.py
python -B results/f43_dev/ramoma_fast/offline_audit.py --workers 28
python -B results/f43_dev/ramoma_fast/analyze.py
```
