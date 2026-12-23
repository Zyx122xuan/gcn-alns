# 任务 J2 偏离说明

## A1 未生效

任务 J 已执行的 `A1` 未生效。冻结的 v1.2 实现从未读取 `alns.verification_in_loop`，因此原消融中的 A1 实际等于 RC-ALNS-B。此前 H3 判定无效。A1 修正版补跑使用本次新增的 `src/gcnalns/ablations/v12_a1.py` 和 `scripts/run_ablation_a1.py`。补跑是在查看其他正式主测试、消融和分析结果之后进行的，属于预注册协议偏离。既有结果保留，不重写。

## 原分析脚本偏离

锁定的 `scripts/analyze_formal.py` 不符合预注册 §6、§12.2。H1、H2(a)、H3 混入了 30 个 large 实例，成本差没有先在实例内平均，再进行实例或簇汇总，缺少 K=255 的实例级敏感性区间，也没有完整报告消融成本差和 0.1、0.5、2.0 三档消融比较。新增的 `scripts/analyze_prereg.py` 原样入库，用于按登记口径重算，旧分析文件保持不变。

## 5535 硬编码与运行时补丁

`run_ablation.py` 的调度检查仍硬编码为 5535 条，与预注册规定的 6300 条不一致。任务 J 运行 6300 条时使用了运行时补丁，补丁正文和执行命令原样保存在 `results/formal_ablation/runtime_patch.py` 与 `results/formal_ablation/runtime_patch_command.txt`。本次修正补跑使用独立的 `run_ablation_a1.py`，要求 855 条正式 A1 运行和 51 条开发 A1 运行，不修改既有入口。

## S1–S10 披露更正

原简报称 S1–S10 均已生成。实际锁定分析输出中 S2、S5、S6、S7、S8 为空或未实现，只有其余项目有输出。新增分析将以原始持久化行数据和修正版 A1 行数据重新生成，旧简报不改写。
