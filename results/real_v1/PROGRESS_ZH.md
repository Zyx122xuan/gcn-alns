# real_v1 接入记录

## P1 仓库核对与改动清单

基线提交 `21770469`，按 `gcnalns.utils.provenance.code_version()` 得到
`code_sha256 = 7ecfe730c4739f723afec893be720d89840c3ae2ad9f8e29679c830a026d3938`。
Python 3.12.4、NumPy 1.26.4、Torch 2.5.1+cu121、PyG 2.8.0，CUDA 可用。
原有 79 项测试通过，pytest 缓存目录写入警告不影响结果。

默认 generate_instances 实际生成 15 个实例。以文件名为键、原始字节的 SHA-256 为值，
对字典调用 content_hash。Windows CRLF 基线为
`85af6ee255a3fe6effea588963ec6f0e6cdb817e12496fde5b737c005a14e18a`，
仅切换为 LF 时为 `cb808f628f8f1ca237b036254f0a118c86fb5e69e405543d771a4670b59a674b`。

| 阶段 | 文件与工作 |
|---|---|
| P1 | .gitignore、本文、tests/test_synthetic_bytes.py。隔离原始数据和快照，固定合成基线 |
| P2 | src/gcnalns/data/dax_parser.py、tests/test_dax_parser.py、来源清单与 DAG 统计 |
| P3 | data 包下 alibaba_snapshot.py、config/default.yaml、tests/test_alibaba_snapshot.py、data/real/ 缓存及窗口表。汇报 A 后等待选择容量映射 |
| P4 | data 包下 layering.py、故障域和容量检查。汇报 B 后等待确认 |
| P5 | data 包下 instance_builder.py、protocol.py、协议测试及 scripts/ 下的校准和机时脚本。仅在训练与验证上校准，确认后冻结测试集。汇报 C 后等待机时方案 |
| P6–P7 | scripts/ 下训练与运行入口、eval/metrics.py、experiments/ 下实验入口、tools/ 下回放与域故障脚本、results/real_v1/。复用原有训练、选模、续跑和严格纯策略 |
| P8 | analysis/real_v1/、results/real_v1/REPORT_ZH.md、README.md 和测试。可选 WfCommons 扩展单独记录 |

已核对生成器和测试集入口都走 synthetic。原 JSON 解析器按父任务全部输出计量，旧
Alibaba 解析器对事件表取首行且缺样时会随机填值。新路径不得使用该填值。
现有模型以 CPU 与内存的平均负载同时折减两种容量，与实验文档分别折减的写法有差异。
容量全相等时，现有分层的底部 20% 修正规则会把所有并列机器划到 device。
节点故障率默认按层级和负载修正。恢复验证已提供 by_kind，评测可直接读取。

现有协议检查三组之间的工作流和资源指纹，但未检查时间窗口。小 DAG 每类只有一份时，
训练与验证也须按整张图分开。旧协议、旧结果、算法、模型计算和恢复验证逻辑均保持原样。
经典 DAX 属于科学工作流生成器基准，不能表述成真实执行日志。未下载 batch_instance，
故不可声称从 batch 日志实测排队时间。

## P2 原始输入预检（待确认，尚未转换）

取得 [WorkflowSim 固定版本](https://github.com/WorkflowSim/WorkflowSim-1.0/tree/d3ea21afd8ce6479bd292d3bd7469045d7a36089/config/dax)
的 20 份 DAX。只使用一个镜像，未做跨镜像一致性断言。
每个文件的 URL 和 SHA-256 在 data/raw/pegasus_dax/SOURCES.md，指纹也保存在
[原始文件核查表](dax_preflight.csv)。未发现重复任务 ID、未定义的依赖端点或环。
表中 longest_path_edges 是最长路径的边数，尚未计算按运行秒数加权的关键路径。

- 5,855 个任务，9,365 条依赖。CyberShake 有 1,154 条边没有同名共享文件。
- 每个依赖上按文件名求交集，共 11,944 个文件传输记录，其中 6,143 对的两端字节数不同。
  SIPHT 有 38 对涉及零字节。保留文件名标称规模与实际任务数两列的区别，例如
  Epigenomics_46 有 47 个任务，Sipht_30/60/100/1000 分别有 29/58/97/968 个任务。
- Epigenomics_997 有 57 个负运行时间和 4 个零运行时间，最小为 −1.64 秒。
  209 条 uses 标签含负字节数，其中涉及 95 对共享文件传输。未对原值取绝对值、截断或替换。
  需先确认非正运行时间、负字节数与两端冲突的处理方式。

Alibaba 的两个原始压缩包均与[官方 SHA-256](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/trace_2018.md)
相符，地址与校验值记录于 data/raw/alibaba_v2018/SOURCES.md。元数据含 17,592 条事件，
4,034 台机器，所有记录均为 96 核、归一化内存 100。USING 有 17,587 条，
IMPORT_INSTALLING 有 5 条，均在同一台机器。此处仅为元数据预检，未计算窗口或修改分层。
P2 预检时 src 代码指纹与 P1 相同。未创建测试集或运行调度实验。
