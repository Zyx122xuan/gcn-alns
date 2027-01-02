# 任务 X 阶段一运行与核验

当前交付仅供核验。正式求解和扰动需要另行通知、登记并推送清单。正式运行的入口受登记文件检查保护。阶段一不生成 `PREREGISTERED.json`。

## 在仓库根目录复算

使用任务 W 的 Python 环境和相同的原图文件表。保留 Git 的文件属性。所有命令使用启用断言的 Python。

```powershell
python -B results/f43_followup/check_records.py
python -B results/f43_followup/inputs.py dry --check
python -B results/f43_followup/inputs.py formal --check
python -B -m pytest -o 'addopts=' -q -p no:cacheprovider results/f43_followup
python -B results/f43_followup/check_stage1.py
python -B results/f43_followup/estimate.py
```

- [参考脚本与测试摘要](REFERENCE_SHA256.txt)按原始字节核对，保留原文件末尾的换行。运行 `check_records.py` 核查 13 个源文件表和全部双模式对照记录。重新执行 `check_development.py` 会独立计算开发对照，标准输出为 JSON，进度写到标准错误。受 CPU 截止时间影响，完成对照数可能波动。请将重跑结果另存。
- [小实例说明](INPUTS_ZH.md)列出构造入口和静态检查。带 `--check` 的命令读取文件和原始图，不调用 HEFT。测试的求解及故障回放只使用合成例或开发例。
- `check_stage1.py` 核对 W 清单和逐作业归档摘要、抽查下标、已保存的复核记录、开发证明返回的见证和两份小例锁。它从存档重新生成分析，在临时目录逐字节对照全部输出。它只校验正式作业的输入及清单规模。详细口径见[回放说明](REPLAY_ZH.md)和[分析说明](ANALYSIS_ZH.md)。
- `check_prefix.py` 可独立重跑第一个 W 开发例的五个方法。按任务 W 原预算和 1901 种子，确定性方法用空种子。核对每条轨迹的前三次改进、前三次内部试探和 RA 前 32 次评估中的适用项。核对部署、步骤及非计时字段，排除 CPU 和墙钟戳。该对照与主空跑分开，未进入分析。

## 作业与依赖

[规划清单](dry/planning.json)按 W 清单及小例锁的顺序依次枚举实例、余量、方法、种子。各阶段独立以 `random.Random(20270103)` 打乱原始顺序。每个规划作业使用独立进程，七个数值库线程配置均为 1。RA 共用搜索轨迹，保留完整原始行和按 W 规则分叉的 +R1 行。

1. `archive_x.py` 读取 W 的 `manifest.json` 或 `PREREGISTERED.json`、`audit.json` 和目标作业原始压缩文件，核对摘要、作业键和已复核标志。[正式导入索引](import.json)与[开发导入索引](dry/import.json)只引用原作业。回放时从 W 原始记录恢复保序部署，不从费用表重建。
2. 开发批次以 `planning.py dry --run --workers 25` 启动。求解期间只查看进度和错误。原始结果保存在 `dry/raw`。现在的仓库已包含这批结果，直接用核验入口复算即可。原运行入口与当前入口的逐字节区别见[变更记录](DEVIATIONS.md)。
3. `pipeline.py dry --workers 28` 读取完整规划批次。对每个新作业以规划约束独立慢验全部返回部署，计费和日志检查沿用 W。小实例另按固定任务次序复算账单。稳健性阶段在原约束下做单位回放和全部 36 项扰动。每一阶段写入明细、输入摘要、计时及逐文件 SHA-256，已存在且不一致的成品会使核验停止。
4. [处理清单](dry/pipeline.json)包含审核、稳健性、证明和抽查的打乱顺序。归档中稳健性作业包含失败行，失败只返回空的扰动列表。成功记录先还原为预注册顺序，再由种子 20270104 无放回抽取，保留[原始下标及复核次序](dry/checks/sample_order.json)。慢验核对全部指标、判定、故障数及事件数。
5. 证明从慢验通过的五种方法中按规范账单选取见证。开发小例每例最多 60 个进程 CPU 秒，只检查流程和超时分类。正式预算为每例 3,600 秒。分析须在所有核验通过后运行。可使用 `python -B results/f43_followup/pipeline.py dry --verify` 单独还原开发分析。

## 中断与异常

沿用 [W 中断处理](../f43_formal/EXECUTION_ZH.md)。运行中只看进度和错误。保留完成的输出和各次异常。恢复前先按作业号和发生时间核对外部中断，仅将满足 W 条件的记录移存至 `interrupted/`，在偏离记录中逐条说明。Python 异常不移走。真实规划崩溃按原命令重试一次，再崩溃保留失败行。未归类的中断须先核实。核验矛盾中止分析，保留阶段、下标和异常，不作为规划失败或已证无解。
