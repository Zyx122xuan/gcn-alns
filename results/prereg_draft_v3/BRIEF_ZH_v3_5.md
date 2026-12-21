# M2/M3 预注册草案 v3.5

冻结提交为 3261d09d992da0769ab101ac0ed1e110e012fed4。正文只描述最终状态，版本沿革在文末附录。所有登记由 scripts/check_prereg.py 从冻结提交生成。

## §4 方法与冻结状态

正式方法为 v1.2-r2。每个实例使用派生种子，轮次交替执行，偶数轮为被动轮并从被动初始解出发。启用 empty_fix、共享验证缓存和违规池。运行时检查配置、输入、64 文件方法指纹、总指纹、torch 模块禁用和结果字段。RC 轨迹登记每轮 mode、返回轮号与模式、over_backup 排除次数。配置路径为 config/frozen/rc_alns_v12_r2.yaml，SHA-256 为 b2533c1f7deca545148db663c3d4988bacbbb72d201d4fe4cf8ed0959f1a28b8。方法总指纹为 02c2c6caec24f1c1ec04e9534e94c35abfb04a1062680c1a4956fc1821ace42a，文件数为 64。

## §6 假设判定

| 假设 | 对照 | 指标 | 状态 |
|---|---|---|---|
| H1 | v1.1 | 可行率、binary64 成本 | 正式面板判定 |
| H2 | 去除 R1 | 成本与改进事件 | 正式面板判定 |
| H3 | 去除共享缓存 | 成本与可行率 | 正式面板判定 |
| H4 | A7 | alternating 与 round_mode | 正式面板判定 |

四条假设使用各自指定对照。不做多重比较校正，另报 97.5% 区间作为敏感性分析。

## §8 登记表

冻结提交中的登记文件由脚本读取。配置、rc_alns_b_v12.py、run_formal.py、run_ablation.py、v1.2 消融适配器、A1 至 A8 配置、formal_pools.py 和构建链指纹全部核对 SHA-256。

## §10 开发证据

K3 和 M 的结果属于开发数据，不参与判定。登记 v1.2b 对 v1.1 以及对 A7 的可行率、成本差和区间。开发历程为 K2 → K3 → M → M2。v1.2 采纳规则是开发阶段预先约定，不是预注册。旧冻结作废的准确原因是回归 harness 硬编码 empty_fix=False，一致性检查只比较规范化配置。v1.1 回放 harness 存在于 results/k2_dev/frozen.py、results/k_dev/frozen.py、results/frozen_v11/replay.py 和 results/verify_v11_dev/regress.py。M3 回放覆盖 975、360 和 493984，旧的 harness 缺失结论已更正。依赖版本为 Python 3.12.4、Anaconda、NumPy、PyYAML 和锁定运行时依赖。

## §11 开销

M3 主开发空跑为 345 个轨迹作业、2385 行，26 workers，CPU 31903.28125 秒，墙钟 2541.495557 秒，零崩溃和零失败。正式主测试为 5805 条、40365 行，分解为 255×21=5355 和 30×15=450。消融为 6300 条、18900 行，分解为 255×8×3=6120 和 30×2×3=180。合计 12105 条、59265 行。已有 372 个消融开发作业为 1116 行，零崩溃、字段齐全、torch 断言通过。

## §12 消融定义与差异键

A1 去除 verification-in-loop。A2 关闭 R1。A3 将 recovery penalty weight 设为 0。A4 使用非交替策略。A5 关闭 empty-fix。A6 关闭共享验证缓存。A7 是 H4 的对照。A8 关闭违规池。定义和差异键以 results/m2_tests/ablations_v12_r2.json 的运行时实际差异为准。A7、A8 的实际轮次策略由 round_mode 决定，alternating 是该策略的配置表达。登记表由脚本从冻结提交生成，不写入本地状态。

## §13 分析规格

analyze_formal.py 覆盖 H4 和 A8，报告每轮模式统计、返回解来自被动轮的比例、按 SLA 分组的统计以及 over_backup 排除次数。分析输入带有 provenance 和方法指纹。

## 版本沿革

v3.1 至 v3.4.2 的改动记录集中在本附录。M2-6 因登记代码与 c634e5bf 提交代码不一致而中止。54d3041a 是本地悬空历史，不在远端 main，保存了冻结回归和 372 个空跑实际使用的三个文件。b749cb 是另一组入口文件的指纹，02c2c6 是 64 文件方法集合的指纹，两者集合不同。M3 将已验证代码合入 main。失败的临时回放启动和被外部终止的重复轨迹均保留在 results/m3_tests 作为拒绝证据。
