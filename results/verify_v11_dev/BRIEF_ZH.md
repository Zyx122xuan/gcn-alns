# RC-ALNS v1.1 验证实现开发核验

## 阶段 0　调用方审计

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
