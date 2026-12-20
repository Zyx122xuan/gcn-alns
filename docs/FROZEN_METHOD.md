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

## RC-ALNS v1.1 冻结记录

正式方法采用 **RC-ALNS-B + 冻结 v1.1**。主线从 `ff0e90d8` 快进至 `codex/verify-v11` 的 `24f8f90b26bde2a3bbac327ad6e8d2312a86e23b`，无冲突。该提交即本节的方法源码版本。冻结配置及回放与本节在同一提交，提交号可用 `git log -1 --diff-filter=A -- config/frozen/rc_alns_v11.yaml` 查询。上文是 v1 的历史记录。方法冻结不代表已预注册或已锁定面板。

### 配置与不变量

所有方法及独立末验须显式加载 [rc_alns_v11.yaml](../config/frozen/rc_alns_v11.yaml)。旧入口可能默认加载 v1。新文件仅更新了开发配置的说明，解析后与 [开发配置](../config/rc_alns_v11_dev.yaml) 完全相同。与冻结 v1 逐项比较只有以下两个顶层新增键。

|键|v1（未显式设置）|v1.1|
|---|---|---|
|`verifier_impl`|默认 v1|字符串 `v1.1`|
|`verifier_e1`|关闭|布尔值 `true`|

- v1.1 文件 SHA-256 为 `ab1f5b09cb13a2dd45f89993cba01f0f8c4062ba5666ab59ce76867540f2a5d7`。
- 原 v1 保持 `334a74a6c31819d71f889eb124bb5ab4c7c60ff981532d69c70dd244e4ef9376`。开发版配置文件 SHA-256 为 `642454667a31f47283babe89d61251406ad1504a3d1b35f882aca6a4a8cda068`。
- 冻结搜索、预算重启与种子规则、快速估计、算子与接受准则、R1、调度评估、成本及五个分项、故障集合、恢复语义、所有基线与 +RA 逻辑。RA-MOMA-exact 仍用 `pop_size=50`、`intensify_size=20`。实现变化保持固定步数的决策，CPU 预算下同一截止点可以完成不同步数。

### 共享实现与提前否决

|项目|计算复用与边界|
|---|---|
|S1|验证局部视图按有序边序列建立前驱、后继索引。保留重复边与原次序，返回副本。|
|S2|一次 verify 内各场景共用调度序及所需拓扑序。调度序不跨验证复用。|
|S3|链路故障从消费者向 DAG 后继和同节点队列传播，保持有效发送副本、平局顺序、重传和主动切换下限。缺任务或同任务重复节点时沿用原模拟。|
|S4|全局工作流查询使用有序邻接索引，保护返回值，边表改变后更新。所有求解器共享。|
|S5|仅复用链路扰动因子。键含固定种子、有序化节点对及上下界。局部 default_rng 不推进外部随机流。每条运行前必须调用 `pair_factors.cache_clear()`，在加载实例和启动预算钟之前清空，沿用 [G 入口](../results/v11_search_dev/panel_run.py)。不跨作业预热，同一运行的重启轮次不清空。|
|S6|按任务键序及边序列校验拓扑序缓存，返回副本。修复中只在同一任务插入前的筛选和评分间复用目标节点的通信计算，随后释放。|
|E1|只在失败时仅需布尔值的 RC 初始化、搜索、重启和 R1 试删启用。+RA 的修补本身、RA-MOMA-exact、独立末验始终使用完整验证。+RA 结束后另行 R1 的试删满足条件。|

S1–S6 对所有适用路径共享。可用 v1 验证器作完整对照，S4–S6 在合并源码中全局生效。要复现加速前的实现耗时，须另取历史源码。E1 在每条 RC 运行中共享违规场景池和验证缓存，跨预算重启保留，运行结束丢弃。任务键用任务 ID 与副本序号，节点键用节点 ID，链路键用边及两端副本序号。按最近违规优先取当前仍存在的至多 10 个键，余下依次 node、task、link，同类维持原顺序。首个 `delay > r_eff + 1e-9` 的场景移至池首并提前否决。该阈值沿用原判据，回归比较没有容差。部分结果只表示失败，缓存标注 `feasibility_only`，完整请求须重算。未提前否决时遍历全部场景并按原顺序归约、计价。完整遍历和提前否决分别计数，缓存命中另列。

### E1 调用方审计（任务 F 阶段 0 原表）

基线为 ff0e90d8。行号指该提交的非模型调度代码。E1 只允许调用方对失败结果仅询问 feasible。完整结果仍按原顺序累加。下表“缓存”指搜索验证缓存，独立末验均绕开它。

|位置|失败时读取与用途|缓存后续读取|E1|
|---|---|---|---|
|alns/solver.py 296、389、421，初始化、候选、内部重启|只看 feasible，严格降价比较均在其后。接受概率来自快速估计|同类判断只要布尔值|是|
|experiments/budget_rc.py 19、rc_alns_b.py 31，预算观察、独立轮次|只给可行改进记价与步号。跨轮择优只读可行事件|同实例跨轮共用，命中计时不看失败字段|是|
|solver.py 268、pruning.py 41，R1 入口及逐次删除|入口失败抛错，试删失败只计数|同搜索|是|
|solver.py 233，worst_node（冻结路径关闭）|要逐场景信息定位节点|可能再读完整结果|否|
|solver.py 117–149，通用验证与计价|原实现对失败也用 recovery_cost 算价，调用方未必需要|字典顺序变化会读 per_fault、n_faults 重加，不能让部分结果进入重加或计价|仅显式 E1 请求可省|
|ra_repair.py 40–136，HEFT、PEFT、Reactive-Only、Critical-Path Backup、Criticality-Based Hybrid、Reliability-Aware、RECR-D、HFWPF、Standard-GA、RA-MOMA 各自 +RA|均读 per_fault 选最坏场景，按精确 r_max 下降接受，失败也输出成本和工期|无|全部否|
|ra_repair.py 149，以上十种 +RA 后的可选 R1|只计失败，成功才比价|无|是|
|reproductions/ra_moma_exact.py 28|r_max、r_eff 决定风险和违规量，成本目标沿用原公式|专用 ALNS 缓存也须完整|否|
|Standard-GA、普通 RA-MOMA、八种原始构造法|内部无精确验证入口，分别经上述修补或下述末验|无|不适用|
|eval/metrics.py 78、experiments/budget_panel.py 76、run_budget_v2b.py 47，含 v2c、冻结复验|即使失败也有精确时延、成本及分项或逐场景统计|无|否|
|scripts/diagnose_offline.py 51/84、real_recovery.py 50、v4_operator.py 79、v4_upper.py 131/186、v6_oracle.py 56|历史诊断需场景、违规、工期或成本|v4_upper 需完整缓存|否|
|scripts/ccr_build.py 111、v5_prune_core.py 51/114/212/249|暖启动、试删及搜索只判失败|同搜索|是，历史脚本保留 v1|
|scripts/lo_score.py 51、v5_prune.py 64|失败也断言价格有限或核对原价|完整|否|
|large_probe_dev/probe.py 160、scale_diag_dev/diag.py 151、extra.py 33/36|历史计时包装、逐场景记录及对账|需保留所包接口的原始字段|保留 v1|

脚本中同名的清单核验函数不调用恢复模拟。链路参数由节点对和固定种子决定，按需取值不会推进搜索随机流。完整验证与提前否决必须分开标识，后续完整请求遇到部分条目须重算。

### 逐位证据

|阶段与提交|核验结果|
|---|---|
|[F](../results/verify_v11_dev/BRIEF_ZH.md) · `3ec1d255`、`e6cf5648`、`6aa28d90`、`161b42f8`|3,458 次实际调用、1,023,859 场景及 6,400 次抽样、907,513 场景全部一致。两阶段各 975/975，E1 轨迹 360/360、493,984/493,984 项。|
|[G](../results/v11_search_dev/BRIEF_ZH.md) · `e80de0cd`、`2013ef15`、`9b61f856`、`97a54982`、`24f8f90b`|上述两组验证和逐场景结果全同。2,340 对扰动值、975 条 v5、195 条无缓存配对、240 条构造过程（17,508 项选择）、360 条固定轨迹及 493,984 项记录全部一致。|
|[H 冻结回放](../results/frozen_v11/summary.json)|[v5](../results/frozen_v11/frozen2.csv) 975/975，828 条可行，含 195/195 无缓存配对。[v1 对照](../results/frozen_v11/trajectory.csv) 360/360，493,984/493,984 项。全部非时间列另按键核对 F、G。|

H 在 26 进程、数值库单线程下使用新冻结配置。按 `f5b25e22` 规则对开发 small 135 例 × 偏移 0–4、合成 medium 60 例 × 100–104 逐位复核部署、可行性、总成本和分项、工期及 R_max。每例首个重复另关闭缓存。轨迹为偏移 300 的 12 个主过程各 30 例（真实 small 15、真实 medium 10、合成 medium 5），覆盖两轮 RC、八种构造法、Standard-GA、RA-MOMA、适用的 +RA/+RA+R1 及 RA-MOMA-exact。含 59,931 个 RC 搜索步、480 次改进、1,020 次独立末验。逐项对照 v1 二进制决策记录及历史轨迹摘要，忽略完成顺序与计时。H 未重复进行 F/G 的全量场景抽查和单独构造过程核验。

在独立副本的空输出目录运行 [回放](../results/frozen_v11/replay.py)，保留脚本和 F/G 开发输入。已有 CSV 以独占创建方式保护。已有结果可直接执行最后一行。

```powershell
$env:PYTHONPATH='src;.;results/frozen_v11;results/v11_search_dev;results/verify_v11_dev;results/scale_diag_dev;results/large_probe_dev'
python -B results/frozen_v11/replay.py
python -B results/frozen_v11/check.py
```

### 方法源码指纹

**SHA-256** `b51bd97c7b67c56c0cc5e742b061950a4222a65f6b9e61ce3b305703d1b3562b`。取上述合并提交的求解、验证、故障与计价、基线、实例读取及预算与末验相关代码。计时包装包含 G 的清缓存入口和 large 的空前缀处理，只标识相关实现，不授权调用历史面板。配置、样本构建链与分析脚本另计。用 [identity.py](../results/frozen_v11/identity.py) 对每份 Git blob 原始字节取 SHA-256。键是正斜杠仓库相对路径，值是小写十六进制摘要。按键排序的紧凑 UTF-8 JSON 不含空白、BOM 或尾换行，再取 SHA-256。[原始映射](../results/frozen_v11/sources.json) 共 53 项。[核验清单](../results/frozen_v11/SHA256SUMS) 另含配置、说明、开发对照与回放产物。

|相对路径|Git 原始字节 SHA-256|
|---|---|
| `results/large_probe_dev/probe.py` | `f3e86c3e52027a23296f8330648f2ee31ecef2ef7309dfad58392c21e5f34cc0` |
| `results/v11_search_dev/panel_run.py` | `49ed48fb0445c7b3b62ff4d006badeebe7e76e65c57b2e33f95d46209bf3f8cb` |
| `src/gcnalns/__init__.py` | `ec59fd2bf075157aed2fadf7f4cec69fedffc73bc9c59b85a37afdda548a1024` |
| `src/gcnalns/algorithms/__init__.py` | `cd4b0482b6fc2447ca855fc9eafac152f6ac3d6fc3086f0354fd4d76659943ff` |
| `src/gcnalns/algorithms/alns/__init__.py` | `3fe50c5f40ea9141e9db823893418a5c150cc06ed4511588c53bab51b91bc67a` |
| `src/gcnalns/algorithms/alns/insertion.py` | `3c5dcf2a48af1438f183ea393fc448800521d875994fec3248c842b524a408f4` |
| `src/gcnalns/algorithms/alns/operators.py` | `7b20e08317ccc1c6d409e11cc5a6da81c6f55203b0c2e3f9d7c970abed57a3d8` |
| `src/gcnalns/algorithms/alns/pruning.py` | `61615d37910f74724c769446e955b6a01ff97e015202a847dc88ab52810c4712` |
| `src/gcnalns/algorithms/alns/solver.py` | `09f950a657a83ad4419c36edf1de8c2bc40a4daf8d2f84792b2f1b6585c581ea` |
| `src/gcnalns/algorithms/alns/worst_node.py` | `63f1245e8851870527c2cc09093ba6132f017845d16c52f57f831f5401b81333` |
| `src/gcnalns/algorithms/base.py` | `bef420d971fa589c0a723fa06a2d9a17cabdaa5a353229727d839469b8aeaa0b` |
| `src/gcnalns/algorithms/baselines.py` | `149dc24790cfc3f11bccec2db19d777aeb9c4c1423ea436cb49b44ec57341175` |
| `src/gcnalns/algorithms/heft.py` | `6c1d2794c476737648061c3458c643e2117469d2129dfa4498c402271a9f6104` |
| `src/gcnalns/algorithms/ra_repair.py` | `05a89b4aa3b03fa8481d29a0e9b2d58439eb5e4aa9e47ef4e8fc3c8ee58e38b0` |
| `src/gcnalns/algorithms/rc_alns.py` | `ccda43a5369f40345b53916d495dcff794799dcbd2693bdd8ab0c3abfff91663` |
| `src/gcnalns/algorithms/rc_alns_b.py` | `3957b01d88b54bf13e0e0da72acfaf26d8e9f890393e0a9b5515dc21122a1be0` |
| `src/gcnalns/algorithms/registry.py` | `0cfda6a24d370e4510dba2f4613f81d229ab20c596cedba7b0aecdadb988bb56` |
| `src/gcnalns/algorithms/replicas.py` | `2afbdc55ad23bc71f9d7ec5188948fe9b43dcb84124979de4066efd9d1400dad` |
| `src/gcnalns/config.py` | `800f956b87bb437e0f10ba0a195e8c3e41b4581844835b8f637e2800cc1a6971` |
| `src/gcnalns/core/__init__.py` | `ab4fcae9b185cf95fd31cac47fa0b26b10fbae69bf53ac722416d43a1e252973` |
| `src/gcnalns/core/cost.py` | `b5ca6260c0c582ea6a6a53fc8994deba70f793c09da25858519bffdb83ab66b8` |
| `src/gcnalns/core/dag.py` | `8432d8aeeaa4e4bd59d9eeb1596adce24f730c9e06eb1cb74a64a8b606103be8` |
| `src/gcnalns/core/fault_set.py` | `dc2a609e2cac831a5fad377c7eb2a4a3e309b7e7300e05015825da36da91ff9b` |
| `src/gcnalns/core/model.py` | `3ed8dfb879b6d2dd246653c070c305004e875ac27273e9ff49aa444310a6d990` |
| `src/gcnalns/core/protection.py` | `bac8d85dcf75cee270ef7b338668657f90408d7c3a40acfde5d8db05bd073a65` |
| `src/gcnalns/core/recovery.py` | `38989afcedabea556529c8bb44ae6155e6a80d51091b5e38768728f8d377c2c3` |
| `src/gcnalns/core/schedule_eval.py` | `b75f2d214c45dbd12ba32b7d7cd0027970a4a1c4bcbf2c3aa04a691fd6aca704` |
| `src/gcnalns/core/verify_v11.py` | `434c9b8d7653f17528935ec62f89cbffd5af337cd37db7ff930d9a90637c6032` |
| `src/gcnalns/data/__init__.py` | `c13eda982676def3916e1a6a94f9551a5c6560ad0a8e7ea6147f17bc52188197` |
| `src/gcnalns/data/instance_builder.py` | `a14b3b47f5beb3c56caaa987a25d7e97bb2948a0987747d145f4faccd6ae6f7b` |
| `src/gcnalns/data/layering.py` | `9191cffc20904c68419cc8260b2329528253be4f13797ff620e391b2f237745f` |
| `src/gcnalns/data/links.py` | `f67b50e53498f95a525ebf7b008c217268c4041342ee41570a8807546261f4c1` |
| `src/gcnalns/data/sla.py` | `1778265fabaf58ee9341ead858027fd48636f61c0c82ebb93c09ac39350a4a56` |
| `src/gcnalns/data/synthetic.py` | `5672a31b3a69f8a7d312151c848188f76138debef40a4218a7863fd8a43d4487` |
| `src/gcnalns/eval/__init__.py` | `d6ace831bca9191f98e869c2112d598803854c808c3d107ea0d14605fadaf962` |
| `src/gcnalns/eval/metrics.py` | `a1714cae07960047456e169afc3588dbac74bd638fe0fcbfa94a31000df6c383` |
| `src/gcnalns/experiments/__init__.py` | `e2682ef29163eea7366b1db2cb326558e0902b764c13067ed55f3eca20c5d95e` |
| `src/gcnalns/experiments/budget_panel.py` | `c18ee9f45461cb32020bf2e1477d39f4db03cd633ab0163ff1e12ec44e91973a` |
| `src/gcnalns/experiments/budget_rc.py` | `87ebf3189d5a3476010f56791a2137f0a230334492b1708a4ca45cae95ea70db` |
| `src/gcnalns/experiments/run_budget_v2.py` | `1305aefedb68e0bee1402b0617790d533891f91eb1bf2b38cc2c43688b769f70` |
| `src/gcnalns/experiments/run_budget_v2b.py` | `f422bb2dfd82ed2ffbf6a4be5a86454ff526a899bf5aa3031cd43504cc5e6c55` |
| `src/gcnalns/experiments/run_budget_v2c.py` | `a491a7bb5ddc87df46c24ae2ceaf94a94036d685a9efa9dc5f4acfe837e78736` |
| `src/gcnalns/reproductions/__init__.py` | `874451f9c76de7f335b944b1867c08a59f80d23d4e2791118deb76ccc57fd36d` |
| `src/gcnalns/reproductions/_shared.py` | `45ada9a1145a00de23a9139f9ae973d0bb03d171bd8092951c8ca1dbb423de29` |
| `src/gcnalns/reproductions/ga_placement.py` | `da6b050090b60ed70fb38878bbf59b2b0391680e62b07a6af2c412fb7935e9ea` |
| `src/gcnalns/reproductions/hfwpf.py` | `02e936365586ae2a6cb5c45c300d0a357757a33f7c34c02d369cedd66997b7b8` |
| `src/gcnalns/reproductions/ra_moma.py` | `8b45b723ef4daeb1275a8d5202cad0376bbd1a68f76166a455df88efe0ca59ef` |
| `src/gcnalns/reproductions/ra_moma_exact.py` | `a31053e6a53380f569d1b80f7cf6c861fc7d599d714641a69f2643a77d89d4f0` |
| `src/gcnalns/reproductions/recr_d.py` | `f478acc859ef4b274b644feb462b17a126936472e63eb2e9b575f1cc6d71a554` |
| `src/gcnalns/utils/__init__.py` | `f0e8d7f1eb89871e856daf09191d5a7dc2f70589986605dafdfe1b19c8bea517` |
| `src/gcnalns/utils/io.py` | `d6ed70173a4a54ef60db757b0f5e531f3f04cfc15b9ba280a9186f086b452543` |
| `src/gcnalns/utils/provenance.py` | `b121f5f7f47364ffef7a48d9941621c65ab11424618a0a427d273b21a8383fc5` |
| `src/gcnalns/utils/seeding.py` | `a9d4acb9abd4d716d9a68611e37fbbf99efa69e39936d69384c25b1ca033bec4` |
