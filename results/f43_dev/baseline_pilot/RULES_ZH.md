# F4.3 开发集基线小试预注册

本次只检查基线运行情况，按下文规则选出主对比使用的 RA-MOMA 配置。结果不用于调整 V3.3，也不支持关于 V3.3 优越性的结论。运行前提交代码、测试及本文件。看到结果后不改参数、不剔除实例、不增加方法。发现基线缺陷只报告。

## 输入

仅读开发面板中角色为 `train` 的实例。加载器使用独立的 F4.3 配置，从 `dev195_utilization.csv.gz` 读取开发面板抽取的机器利用率，按原始二进制文件核验 SHA-256。求解器始终接收未改动的 `load_f43_config()`。五个家族与三档 SLA 各取一个，两个规模共 30 个。小规模固定 `medium` 负载及 `draw1`，medium60 在家族和档位内按实例 ID 的字典序取首个。表内每行对应两个独立输入。

|档位|小规模|medium60|
|---|---|---|
|tight|train_CyberShake_small_medium_r5_tight_draw1_real|v5_CyberShake_medium_high_tight_0|
|medium|train_CyberShake_small_medium_r5_medium_draw1_real|v5_CyberShake_medium_high_medium_1|
|loose|train_CyberShake_small_medium_r5_loose_draw1_real|v5_CyberShake_medium_high_loose_2|
|tight|train_Epigenomics_small_medium_r4_tight_draw1_real|v5_Epigenomics_medium_high_tight_2|
|medium|train_Epigenomics_small_medium_r4_medium_draw1_real|v5_Epigenomics_medium_high_medium_0|
|loose|train_Epigenomics_small_medium_r4_loose_draw1_real|v5_Epigenomics_medium_high_loose_1|
|tight|train_LIGO_small_medium_r4_tight_draw1_real|v5_LIGO_medium_high_tight_1|
|medium|train_LIGO_small_medium_r4_medium_draw1_real|v5_LIGO_medium_high_medium_2|
|loose|train_LIGO_small_medium_r4_loose_draw1_real|v5_LIGO_medium_high_loose_0|
|tight|train_Montage_small_medium_r5_tight_draw1_real|v5_Montage_medium_high_tight_1|
|medium|train_Montage_small_medium_r5_medium_draw1_real|v5_Montage_medium_high_medium_2|
|loose|train_Montage_small_medium_r5_loose_draw1_real|v5_Montage_medium_high_loose_0|
|tight|train_SIPHT_small_medium_r3_tight_draw1_real|v5_SIPHT_medium_high_tight_0|
|medium|train_SIPHT_small_medium_r3_medium_draw1_real|v5_SIPHT_medium_high_medium_1|
|loose|train_SIPHT_small_medium_r3_loose_draw1_real|v5_SIPHT_medium_high_loose_2|

## 方法和预算

统一使用 `load_f43_config()`，底层 `revision="4.2"`，每条结果记录 `external_retry="file"`。预算为任务数乘 2 个进程 CPU 秒，数值库均单线程。用 `random.Random(20261231)` 将实例、方法、种子整体打乱，最多 29 个求解进程和 1 个调度进程。各作业使用独立的新解释器。

|方法|固定设置|每实例运行|
|---|---|---|
|V3.3|冻结的 `RCALNSV33` 和 `V33Options()`|1201、1202|
|RA-MOMA-F50|`RAMOMAF2`，种群 50，局部强化 5|1201、1202|
|RA-MOMA-F150|`RAMOMAF2`，种群 150，局部强化 30|1201、1202|
|Longest-First-Search+R1|仓库的 `LongestFirstSearch`|1201、1202|
|Longest-First+R1|`LongestFirst`|一次|
|BA-HEFT|`ba_heft()`，不裁剪|一次|
|BA-HEFT+R1|`BAHeftR1`|一次|
|BA-HEFT-Best-of-Three|`BAHeftBestOfThree`，三个分支共用预算|一次|
|HEFT|`ba_heft(backup=False)`，单副本|一次|

每个 RA-MOMA 作业输出原始及加 R1 两行。原始行使用 100% 预算内的最低费用达标事件。加 R1 行直接调用 `results/v3_dev/run_t1.py` 的 `branch(..., free=False)`，从前 90% 预算内最低费用达标事件独立启动，只计最后 10% 内通过验证的裁剪。若没有起点，加 R1 行记失败。两行共用搜索前缀，不借用未来搜索结果，不做不限时裁剪。搜索与 R1 的检查点可能在完成一次评估后才发现越界，记录实耗，只接纳预算内的事件。

确定性方法计入构造、可行性检查和定价时间。超预算整次按失败计，包括内部标记超时的部分结果。保留诊断部署，不将其费用计入比较。所有最终部署都用慢速双侧回放独立核对，复核耗时不计入求解预算。

30 个输入合计 1914 个任务，390 个作业，含 120 个 RA-MOMA 作业的加 R1 行一共 510 行。随机方法原始搜索共 30624 CPU 秒，约 8.51 小时。另计确定性方法和复用前缀后的 R1 分支，预算合计约 14.25 CPU 小时。若预计超过 20 CPU 小时，先停下确认。

## 选择和报告

1. 先比较两个 RA-MOMA **加 R1** 配置的达标次数，各 60 次。达标更多者进入主对比。
2. 若次数相等，只保留双方在同一实例、同一种子均达标的配对。对每个有配对的实例，分别将入选种子的费用取算术平均，再除以该实例的 BA-HEFT-Best-of-Three 费用。对实例等权平均，较低者进入主对比。另一配置作补充报告。若规则无法定胜负或所需分母缺失，保留全部记录并报告，不另设规则。
3. 分规模和 SLA 报告达标次数及分母、费用、CPU 秒和迭代次数。费用只对达标运行先按实例平均，再对有达标结果的实例等权平均。CPU 秒和迭代次数包含失败运行。V3.3 统计搜索迭代，Longest-First-Search 统计不同主部署数，RA-MOMA 统计完成的代数，确定性方法给出核验次数。
4. RA-MOMA 从第 0 代起记录种群状态，第 0 代不计入完成代数。记录已评估的初始个体中是否存在达标者及初始种群是否完成。每个搜索前缀按完成的目标评估统计结构或容量不合格的比例、单次目标评估进程 CPU 秒和新个体进入下一代的数量。原始行 `eval_log` 每项依次为结束时刻、耗时、结构或容量不合格标记、达标标记。加 R1 行只使用该日志在 90% 时刻之前或恰好完成的记录。百任务上不足 5 代的运行单独说明。

## 复现

在仓库根目录执行 `python results/f43_dev/baseline_pilot/run.py` 只校验选择和预算。先完成模型验收、冻结及 SLA 确认，提交后再加 `--run` 启动。首轮启动生成 `manifest.json`，记录提交号、配置及源文件哈希、输入及打乱后的作业顺序。按清单下标写入 `raw/NNN.json.gz`，保留日志和部署的原始字典顺序。重启时验证现有文件，只运行缺失的作业。
