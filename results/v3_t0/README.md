# 任务 T0 审查复现说明

本目录对任务 T 第二版代码包做离线审查。使用仓库提交 `3058896a5c862b1ee5eeda5ab8fe9694ad2c0d36`、Python 3.12.4、pytest 7.4.4 和项目依赖。请在仓库根目录运行。附件 ZIP 默认从 `D:/zyx/temp/v3/任务T代码包.zip` 读取，也可以设置环境变量 `T0_ZIP` 指向内容相同的文件。

[t0_env.py](t0_env.py) 检查压缩包摘要及 5 个文件的清单，只把指定文件写到每个进程的临时目录。它将原恢复器复制进去、统一换行后，在该目录执行 git apply，再从临时目录加载三个受审模块。默认算法、原配置、开发面板和历史结果均不写回。原始输入摘要见 [checks.json](checks.json)。本目录只交付审查代码、文档和输出。原始 ZIP、训练数据和旧部署需要由原仓库及用户附件提供。

## 运行顺序

下列命令重建本目录内同名结果。复跑前如需保留原快照，可在单独的工作副本运行。不要使用 Python 的 -O 模式，部分单元检查依赖断言。

```powershell
$env:PYTHONUTF8 = '1'
python -B results/v3_t0/t0_env.py
python -B results/v3_t0/regressions.py
python -B results/v3_t0/counterexample.py
python -B results/v3_t0/reference_audit.py
python -B results/v3_t0/operator_audit.py
python -B results/v3_t0/link_audit.py
python -B results/v3_t0/time_audit.py --workers 16
python -B results/v3_t0/recheck.py
python -B results/v3_t0/check_results.py
python -B results/v3_t0/overhead.py
```

- [回归测试](regressions.json) 分别在未加载和已加载附件的进程中运行。脚本检查新增失败。旧单测 `test_v12_round_modes_and_metadata` 因配置缺失 alternating、empty_fix 在两边均失败，原始 pytest 返回码与每项结果保存在记录里。
- [手算反例](counterexample.json)、[独立参考模拟器](reference.json)、[基线与算子](operators.json) 使用人工或固定种子的微型工作流。新增验证不修改受审程序。检查发现的预期反例会被写入输出，审查脚本正常退出不代表被审程序没有问题。
- [链路](links.json)、[时刻汇总](timing.json) 和 [逐作业结果](timing_rows.jsonl) 仅复验已存档的开发方案，时刻主审查按 16 进程执行，进程数只影响耗时。F2 使用慢回放求值并对照快速回放，F3 在所有 F2 时刻上再增加 101 点等距网格、事件两侧和段内中点，新增点用快速回放。F3 是有限采样。
- [翻转明细](flips.json) 按部署取使整体完工时间最晚的节点与时刻，对事件前后重新回放。严格内点列要求发生在故障节点首次启动后、峰值时刻前、离所有正常调度事件超过 1e-8 秒，且完工时间超过原截止期。逐作业 JSONL 的 witness 另指单个节点上 F2 相对 F1 增量最大的例子，两者不必相同。
- [汇总交叉检查](check_results.py) 对照原始部署摘要、时间汇总、8 份翻转明细、程序版本和回归记录，输出 [逐部署 CSV](deployments.csv) 与 [摘要](checks.json)。CSV 的 F0–F3 列中 1 表示满足全部规定场景，0 表示存在超限。旧档案筛选条件为所有 240 例、V2.2-floor、偏移 960/961/962、c=2.0，无缺失。一个实例的不同种子不作为独立实例。
- [验证开销](overhead.json) 按来源、SLA、工作流类型的 45 种组合各选 ID 摘要字典序最小的一例，固定偏移 960。预热后正逆各测一轮，每次重建基础调度和上下文，枚举全部规定故障，取最坏值，并与逐作业结果对照。没有搜索、可行性早退、跨部署缓存、R1、成本重算或磁盘读取计时。计时依赖机器与进程负载，不要求逐字节重现耗时。

## 其他说明

只读取代码、配置和已有开发数据。没有实施主对比、参数选择、算法重训或正式测试。附件自带的短搜索单测以及本目录的开关测试不用于报告性能。全部 240 例都参与了本次固定部署审查，应视为开发数据。附件中先前披露的 195 例复验、25 例 V3 试验与本次口径不同，不合并。
