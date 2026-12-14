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
