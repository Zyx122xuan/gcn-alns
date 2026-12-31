# F4.3 输入构建与下界

按[预注册](PREREG_ZH.md)构建。开发快照和正式快照各有独立的 `instances/`、`lock.json` 和 `input_table.csv`。在仓库根目录运行 `python -B results/f43_formal/inputs.py dry` 构建开发面板，`python -B results/f43_formal/inputs.py formal` 构建正式面板。脚本只调用单副本 HEFT 求参考工期，余下诊断直接用输入数据计算。已有文件必须逐字节一致，脚本拒绝覆盖不同内容。

## 图与文件

正式图按 [graphs.json](graphs.json) 在预注册表中的顺序处理，核对预注册正文和源文件 SHA-256。开发图取此前已用的五份原始字节，按 RASflow 51、RASflow 101、1000Genome 104、RNASeqStar 83、PyPSA-Eur 48 排序。

[转换器](inputs.py)调用原有的 [parse_with_metadata](../../src/gcnalns/data/wfinstances.py) 生成任务、依赖、运行时间和替换记录。文件大小按字节读取，除以一百万得到十进制 MB。每条边只计父输出与子输入的文件交集，无共享文件时保留零体积控制边。任务输出包括全部不同的输出文件，不因下游重复引用而重复写入。

全图没有写入者的输入文件按任务的 `inputFiles` 顺序组成一次云端读取。忽略零字节文件，余下至少两个文件才添加 `files_bytes`。转换器通过 `provided` 路径传入 `meta.f4.output_mb` 和 `meta.f4.external`。运行时间为零时，原解析器优先取同类任务正运行时间的中位数，同类缺失时取全图正值中位数。替换详情保存在实例的 `meta.changes`。

## 小时、机器和种子

只读入口 `read_formal_pools` 在读取前核对负载与小时配对。沿用[先前的排除清单](../../scripts/assemble_formal_panel.py)和[已登记的正式小时](../../src/gcnalns/data/formal_pools.py)，共 56 个历史小时。新小时到该集合的最小距离如下。

|负载|小时|距历史小时的最近距离（小时）|
|---|---|---|
|低|2、47、121|2、2、4|
|中|13、76、161|2、2、2|
|高|29、99、154|3、3、2|

原只读函数按整个 Parquet 文件的字节核对来源摘要，记录查询只选请求的登记小时与 `reason=eligible`。正式池须为 `unused`，开发入口单独限定中负载训练小时 7、33、72，标记为 `selected`。开发按五图顺序循环取小时，正式按家族序号和族内图序号之和对 3 取余，再从相应负载的小时列表中取值。

正式以图为外层，低、中、高负载为内层，种子从 121000000 连续递增。开发从 120000000 连续递增。每组机器由三个 SLA 共用，任务数小于 75 用 50 个节点，其他用 150 个节点。沿用原项目的集群抽样和一级故障域，每域至多 5 台。计算速度按 [P5 冻结映射](../real_v1/p5/frozen.json) 的分层参考值和 0.5–1.5 倍界限生成。快照内嵌机器顺序及 CPU 和内存分项利用率，加载时无需再查询轨迹。

## 输入表的解释

每行对应一个实例。时间单位为秒，比例为 0 至 1 的小数。`t_ref` 是单副本 HEFT 的正常交付时间。期限 $D=\alpha T_{ref}$，最大任务延期上限 $W=\beta T_{ref}$。三档参数与预注册相同。

- **外部读取占比** `external_share` 为忽略排队和内部依赖读取时延的关键路径上，起始外部读取时间占该路径时间的比例。对任务 $i$，在能单独容纳它的机器上分别取最快的外部读取 $e_i$ 和最快的执行加写入 $p_i$。没有外部输入时 $e_i=0$。所有外部请求都可从时刻 0 开始。按拓扑顺序计算 $L_i=\max(e_i,\max_{j\to i}L_j)+p_i$，无父任务时第二项为 0。沿最大值回溯到起始读取，路径并列时选起始读取较长的一条。`critical_path_s` 记录 $\max_i L_i$，`external_read_s` 记录起始读取秒数。该比例描述输入特征，不估计实际调度的等待占比。
- **必须备份占比** `mandatory_share` 取 [RecoveryProfile.mandatory](../../src/gcnalns/algorithms/v32_profile.py) 中的任务数除以总任务数。即使忽略争用和依赖读取，检测与重规划、重读外部输入、执行和提交仍无法在 $W$ 内完成的任务必须备份。这是必要条件。
- **可证无解** `infeasible_bound` 取真时，`lock.json` 中保存了 `deadline_witness` 给出的超期路径证据，或 `missing_domains` 列出的必须备份但无法跨两个故障域放置的任务。取假仅表示上述下界没有证明无解。面板保留所有实例。

## 复核

运行 `python -B -m pytest -q results/f43_formal/test_inputs.py` 检查文件转换、小时过滤、开发面板及锁定。锁中的 `cases` 记录相对仓库根目录的路径与文件字节 SHA-256，`cases_sha256` 覆盖整个列表。正式锁还记录输入表、图清单和预注册的摘要。加载单个开发快照可使用下列代码。

```python
from results.f43_formal.inputs import HERE, ROOT, load_f43_config, load_json, file_hash
from gcnalns.data.instance_builder import load_instance

row = load_json(HERE / "dry/lock.json")["cases"][0]
path = ROOT / row["path"]
assert file_hash(path) == row["sha"]
inst = load_instance(path, load_f43_config())
```
