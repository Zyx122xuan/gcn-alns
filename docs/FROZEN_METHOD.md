# RC-ALNS v1 方法冻结记录

2026-12-18 起，论文主方法冻结为 **恢复约束 ALNS + R1 + 运行内精确验证缓存**，简称 **RC-ALNS**。GCN 实验线终止，v6 和 P2+Lo 计划取消。**后续所有主实验、消融、敏感性实验一律使用 config/frozen/ 下的配置**。

## 决定依据

- [低分移除诊断](../results/real_v1/redesign/DIAGNOSIS_ZH.md)中，GCN 低分移除命中违规任务的比例为 70.96%，同状态随机选择为 71.01%。
- [合成 medium 原始面板](../results/real_v1/v5/removal/OVERALL_ZH.md)上，相对 ALNS+R1，随机分数 P2+Lr、GCN 分数 P2+L 和手工通信分数 P2+Lc 的成本差依次为 −1.24%、−1.34% 和 −2.48%。
- [v4 单任务神谕上限](../results/real_v1/v4/upper/UPPER_ZH.md)为 537/675 次可行，原 ALNS 为 542/675。
- [两阶段入口核验](../results/real_v1/v5/entries/BRIEF_ZH.md)中，P1、P2、P3 到首次精确确认可行为止共用 ALNS 搜索过程。按此构造，975 对中各方法与 ALNS 的可行性逐对一致，828 次可行、147 次不可行。

历史学习代码保留在 [src/gcnalns/gcn/](../src/gcnalns/gcn/) 和 [GCN-ALNS 调度器](../src/gcnalns/algorithms/gcn_alns.py)，历史模型与记录保留在原位置，包括 `p6/`、`redesign/`、`v4/`、`v5/` 和 `v6/`（均相对 `results/real_v1/`）。论文仅在讨论节将其作为负结果引用。注册表保留显式的 `GCN-ALNS`，常规实验默认列表已移除该项。

## 方法与入口

1. **恢复约束 ALNS** 以原有破坏、修复、接受和重启规则搜索。只有通过完整恢复验证的候选才能更新可行最优解，按包含恢复成本的精确总成本择优。
2. **R1** 只在搜索返回可行解后试删非首副本。保留首副本和剩余副本的相对顺序，重新验证可行性且精确总成本严格下降才接受，重复扫描至无删除。
3. **精确验证缓存** 在一次调度内复用相同部署的验证结果，保留副本顺序、模式和必要的累加顺序信息。搜索和 R1 共用缓存，返回时释放，最终评估独立重算。

主实验使用注册名 `RC-ALNS`，自动加载主配置。单键消融用 `ALNS` 并通过 `--config` 显式加载下表对应文件。敏感性分析用 `ALNS` 从冻结主配置出发，每次仅改变指定参数。冻结别名拒绝修改搜索预算或附加消融参数。

四份文件均以 `config/default.yaml` 为基础，按 v5 开发侧的 [fixed.yaml](../results/real_v1/p6/v3/fixed.yaml) 保留 `ranku` 顺序、SLA、恢复窗口下限和资源映射。迭代上限 1,000，停滞阈值 300，最多重启 2 次。基础种子 2026。显式关闭 `worst_node_removal`、`slack_gate` 和 `phase_gcn`，入口选择器 `phase_entry` 置空。普通 ALNS 不使用 GCN 分数，`insert_cost.w6` 为 0。

## 冻结身份

- 方法提交为 `fd5a1681693f8767b5059478948f1ce80a09f3cc`，基于 `7bfab246`。
- 按 [code_version()](../src/gcnalns/utils/provenance.py) 对工作树中 `src/gcnalns/**/*.py` 的相对路径和逐文件 SHA-256 计算指纹，结果为 `6331e959a954387ce550d7847868a9ef609a4d37cb1d5a2d0d207deeac54d4f3`。该算法对换行符敏感，逐文件指纹见汇总 JSON。
- 变更前的源码指纹与 v5/entries 一致，为 `60160a00fb3e3799c5e8a01bb2ba9537d8278a774bf8d991f13e00fbd6afd297`。本次源码改动仅涉及注册、配置加载和实验入口。

| 配置文件 | 与主配置的全部差异 | SHA-256 |
|---|---|---|
| [rc_alns_v1.yaml](../config/frozen/rc_alns_v1.yaml) | 主配置 | `334a74a6c31819d71f889eb124bb5ab4c7c60ff981532d69c70dd244e4ef9376` |
| [rc_alns_v1_no_r1.yaml](../config/frozen/rc_alns_v1_no_r1.yaml) | `alns.r1` 从 true 改为 false | `32e5e505953d4b3611f5bbf3a860e072152495efc502674927ceb7e90b80c5c7` |
| [rc_alns_v1_no_cache.yaml](../config/frozen/rc_alns_v1_no_cache.yaml) | `alns.verification_cache` 从 true 改为 false，仅用于计时 | `06fb3507961dce3aad687b13eae84445327bd06dd06adbb44479e97244c756ef` |
| [rc_alns_v1_no_recpen.yaml](../config/frozen/rc_alns_v1_no_recpen.yaml) | `alns.recovery_penalty_weight` 从 100.0 改为 0 | `65f866aad97aef5b36226da6a1f5309f64b9af58fafadb88859772b834f2f9e6` |

[核验脚本](../scripts/verify_frozen.py)对每份消融配置构造只改指定键的预期完整配置，再比较整份配置的内容哈希。三份均通过，实际差异见汇总的 `ablation_diffs`。

## 开发侧等价性核验

清单指纹为 `537544621e3741f31e08942e85765750f48cffb4e5cde80e7d46c3958c035054`。真实 small 取训练内部 135 例，偏移 0–4。合成 medium 取 60 例，偏移 100–104。预检核对了 [prune 原始记录清单](../results/real_v1/v5/prune/complete_R1.json)、[entries 清单](../results/real_v1/v5/entries/complete_regression.json)、[entries 逐次记录](../results/real_v1/v5/entries/runs.csv)和输入文件哈希。

A 比较历史完整部署（含有序副本、模式、节点执行顺序与元数据）、可行性、精确总成本、首副本计算费、额外副本计算费、通信费、预留费、恢复费、`r_max` 和原工期 `c_base`。浮点数按 IEEE 754 双精度字节比较，零容差。历史 JSON 未单列原工期，因此以原部署、原实例和 v5 原配置独立调用 `compute_schedule`，取 `cmax` 作为参照。B 逐例只取 rep 0，另核对所有非计时评估字段。

每个 rep 0 配对由同一进程先跑 A 再跑 B。计时从调度开始到独立末验结束，排除加载和对照核验。C 以 B 耗时除以 A 耗时，分别报告逐对比值中位数与两组配对耗时之和的比值。比值大于 1 表示缓存加速。

| 核验 | 范围 | 结果 |
|---|---|---|
| A 开缓存对 v5 ALNS+R1 | 真实 small 675 次，合成 medium 300 次 | **975/975 逐位一致**，其中可行 828 次，不可行 147 次 |
| B 关缓存对 A | 真实 small 135 对，合成 medium 60 对 | **195/195 逐位一致**，排除计时 |
| C 缓存加速 | 同一批 195 对，28 个进程 | **中位数 2.763 倍，总耗时比 3.553 倍** |

配对运行耗时合计为 A 6,828.174 秒、B 24,257.312 秒。进程并发，以上为各次耗时之和。整轮核验墙钟耗时 1,995.61 秒（约 33 分 16 秒）。已从 CSV 独立复算两项比值并核对清单哈希。

[逐次 CSV](../results/frozen_v1/runs.csv) 每个实例和重复占一行，非 rep 0 的 B 栏留空。[汇总 JSON](../results/frozen_v1/summary.json) 记录源码、配置差异、覆盖量和未舍入计时。[SHA-256 清单](../results/frozen_v1/SHA256SUMS) 覆盖配置、脚本、历史参照清单与本次结果。原始逐次部署由 v5/prune 本地 runs 目录提供，校验须保留该目录。

## 复核与测试

在仓库根目录使用 Python 3.12，设置 `PYTHONPATH=src;.`（Windows）。开发核验使用 gcnALNS 环境，命令为 `python -m scripts.verify_frozen --workers 28 --out <新目录>`。脚本只接受尚未创建的输出目录。发生不一致时停止并写入 STOP.json。

[新增测试](../tests/test_frozen_method.py) 8 项全部通过，包含独立进程的实验入口导入检查及 3 个小实例的缓存和 R1 核验。gcnALNS 环境缺少 PyArrow，首次测试在写临时 Parquet 时中断。使用已有的 Anaconda base 环境（Python 3.12.4、PyArrow 14.0.2）重新运行，**238 项通过，0 项失败，4 项按任务约束排除**。未改动原有测试。

- `test_training_checkpoint_final_test_and_resume` 会实际构建训练样本并训练模型，排除 1 项。
- 工作区原有未跟踪测试中，`test_exact_serial_and_parallel` 的两个参数用例会调用 P2+Lo 实际评分，`test_fixed_sample_and_workloads` 会执行该计划的面板抽样，排除 3 项。

```powershell
$env:PYTHONPATH = "src;."
python -m pytest -x -ra --deselect=tests/test_protocol_and_provenance.py::test_training_checkpoint_final_test_and_resume --deselect=tests/test_lo_score.py::test_exact_serial_and_parallel --deselect=tests/test_lo_timing.py::test_fixed_sample_and_workloads
```
