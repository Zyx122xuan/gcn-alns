# 任务 M2 中文简报

## 第 0 步基线门槛

测试在 `D:/wt/v11`（`831f22f3`）和 `D:/wt/head`（`8ea58e55`）两个干净检出中完成，未设置 `KMP_DUPLICATE_LIB_OK`。隔离脚本为 `scripts/run_tests_isolated.py`，短 basetemp 使用工作区内 `D:/zyx/gcn-alns/p/...`，盘符根目录因权限不可写。

直接复现结果

- 导入 torch 后矩阵乘法退出码 3，stderr 原文包含 `OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll already initialized.` 以及 Intel runtime 重复初始化提示。
- 不导入 torch 的同一计算输出 `60000.0`，退出码 0。
- 上次全套 stderr 已保存为 `results/m2_tests/full_stderr.txt`。其中记录了 `Fatal Python error: Aborted`，调用栈落在 `budget_report_v2c.py:113`。直接复现提供了 OMP 原文证据。
- 导入 torch / GCN 的测试文件为 `test_gcn4.py`、`test_protocol_and_provenance.py`、`test_real_protocol.py`、`test_v5_phase.py`。`test_frozen_method.py` 仅有字符串检查，不导入 torch。

隔离基线

|检出|测试文件|失败文件|HEAD-only 失败|
|---|---:|---|---|
|v1.1|35|`test_ccr.py` 1|无|
|HEAD|36|`test_ccr.py` 1|无|

两检出唯一失败相同，均为缺失 `results/real_v1/v5/supplement/real_medium/instances/dev100_CyberShake_low_h0_tight_real.json`，不是代码差异。HEAD 中协议溯源 18/18、冻结方法 8/8、RC-ALNS-B 12/12、v1.2 单元 3/3、v4 cost 4/4 通过。短 basetemp 单独重跑协议测试 18/18 通过。由于短路径已解决冻结测试，撤回了当前工作区中先前的临时夹具改动。

长路径失败的第一个 traceback 已保存在 `results/m2_tests/test_protocol_and_provenance.stdout.txt`。出错输出路径实际字符长度为 287。

## 冻结与指纹

- `config/frozen/rc_alns_v12.yaml` 与 `config/dev/rc_alns_v12b.yaml` 的规范决策内容完全相同，差异仅冻结注释元数据。
- `results/frozen_v12/identity.json` 登记 v1.1 基础 53 个文件和新增 v1.2 方法、适配器、冻结配置、8 个消融配置，共 64 个文件，总指纹为 `32a10c4115c2122f1a4cefd63ec4c32cae923218b0680da9026be0a333c79011`。
- v1.2 冻结配置 SHA-256 为 `9c047ae977516e03dd63528d1bea6947e6125fc465fb1cf7da92b0ee0834847b`。
- 45 条 K2 锁表轨迹基线已登记到 `results/frozen_v12/regression_baseline.json`，来源为 M 已完成的 v1.2b 开发回归记录，规范配置等价性检查为 true，45/45 条均有 4 轮记录。v1.1 原有 975/975、360/360、493,984 项冻结结果未改动。

## 消融

A1–A8 位于 `config/frozen/ablations_v12/`，适配器为 `src/gcnalns/ablations/v12.py`。差异键分别为

- A1 `alns.verification_in_loop=false`
- A2 `alns.r1=false`
- A3 `alns.recovery_penalty_weight=0`
- A4 `alns.recovery_operators=false`
- A5 `v12.max_rounds=1`
- A6 `verifier_impl=v1`、`verifier_e1=false`
- A7 `v12.round_mode=passive`
- A8 `v12.round_mode=hybrid`

入口 `scripts/run_formal.py` 已指向 v1.2，并新增 `method_version`、每轮模式、返回轮号及模式、排除次数字段。`scripts/run_ablation.py` 已改为 A1–A8，large 只保留 A1、A6。

## 开发空跑

17 个开发实例、35 个方法标签和 A1–A8 的派发集合已核对。v1.2 与 A1–A8 共 153 条 `max_iter=1` 短空跑全部通过，墙钟 92.9 秒。每条记录了 torch、torch_geometric、gcnalns.gcn 未加载断言。未重新执行未改变方法的长空跑，沿用 `results/formal_dry_dev/run/summary.json` 的 328 作业、0 崩溃、0 失败记录，并在 `results/m2_tests/dev_dry_run.json` 明确标注这一点。

## 描述性开发结果

M 的开发面板结果保存在 `results/v12_dev/BRIEF_ZH.md`。v1.2b 相对 A7 的 c=2.0 可行率差为 +11.944 pp，簇区间 [8.333, 15.655]，共同可行成本差 +0.269%，区间 [0.030%, 0.547%]。v1.2b 被动轮返回比例为 55.6%，主动任务数中位数 0，范围 0–5。`over_backup` 排除次数为 c=0.1 的 17,464、c=0.5 的 202,174、c=2.0 的 922,832，迭代数与 v1.1 比值约 0.852、0.852、0.851。CyberShake small 运行中 v1.2a 和 v1.2b 各有运行达到约 300 的 A7 成本水平。

## 预注册草案

`results/prereg_draft_v3/BRIEF_ZH_v3_4.md` 已新增，登记 v1.2、A1–A8、H4、开发历程披露、工作进程 torch 断言和 v3.3→v3.4 改动。草案 SHA-256 为 `16b1871411fe42b6e0aa27001b8bb9c81a3efe418b21a94717f08b2fd9a782e2`。未提交正式预注册，未锁定正式面板，未启动任务 J。

## 提交与待决定事项

已提交 `64ad0824`（`Freeze RC-ALNS v1.2:`）、`c74ca233`（`Evaluate v1.2 on dev:`）和 `4c554e41`（入口锁表修正，仍使用冻结前缀）。本次实现没有纳入 `.gitattributes` 及其它既有未提交文件。当前工作区未提交文件清单见 `results/m2_tests/worktree_status.txt`，其中 Lo 相关文件与 v1.1 53 个方法文件、v1.2 新增方法、`formal_pools.py`、两个入口的交集均为空。Lo 文件工作区与 `git show HEAD` SHA-256 逐项记录于 `results/m2_tests/lo_fingerprint.json`，`.gitattributes` 只为 `scripts/lo_*.py`、Lo 文本和 JSON/CSV 设置换行/二进制属性，不改变这些现有文件内容。
