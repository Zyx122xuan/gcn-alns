# 开发实现前的定义

## Full-Proactive

早期入口 [runner.py](../../src/gcnalns/experiments/runner.py) 和 [registry.py](../../src/gcnalns/algorithms/registry.py) 仍登记该基线。初始实现可追溯至 4aa8e36f，2e97c652 的 scripts/real_studies.py 仍用于负载对比。2d031ea1 新建 ra_repair.CONSTRUCTIVE 时只列八种，3096d5ec 的预算开发表沿用该范围，此后 large_probe_dev、v2、v3、32202437 的 v3.1 延续。配置无单独禁用开关，历史代码、提交说明及开发简报未发现明确的删除理由。不能从旧性能推断删除意图。

[FullProactive.schedule](../../src/gcnalns/algorithms/baselines.py) 按 ranku 贪心 EFT 放置后对全体任务尝试添加异域副本，m_max=2，受容量和故障域限制，无候选者仍被动。17 例登记中的第一例原版、+RA、+RA+R1 均能运行，原版 25/25 主动。主面板复用 v2.variants，large 仅在创建 +RA 包装类时临时扩展工厂名单。原修补、R1、冻结注册器文件不变。

## A1

按 [ALNS._search](../../src/gcnalns/algorithms/alns/solver.py) 的三个入口处理初始化、一般候选与轮内停滞扰动。沿用 _quick_eval 的 est_feasible（截止违约不超过 1e-9、估计恢复不超过 R_eff+1e-9、保护策略通过），用其中的未加惩罚成本（不含恢复费）替代精确总成本。初值无穷，初始化估计可行即入选，后两处还须低于当前估计最佳成本减 1e-9。直接消费刚计算的估计值。该状态同样驱动原可行优先阶段切换、停滞扰动基点。SA 接受、奖励、温度和其他状态更新保持原代码。

自然轮末有估计可行者才发一次完整请求，不使用 E1 否决，完整缓存命中可复用，部分否决条目必须重算。无估计可行者无请求。失败不回溯、不取备选。通过先登记精确事件，原 R1 路径可复用完整结果并用 E1 试删，保留命中和违规池，跨轮仅共享冻结规则允许的缓存及池。按原 CPU 截断和独立重启，不为截止点强制收轮，不提前预留验证时间。只有截止前已完成的可行事件竞争，精确总成本严格下降才替换。末验不参与决策。

另外可考虑保留初始精验、截止强制验一次、无估计可行时验证最低惩罚解、每轮强制绕缓存重算。它们分别泄露搜索期精确信息、改变轨迹或预算、放宽门槛、改变缓存规则，均不采用。

## A4

按 [operators.py](../../src/gcnalns/algorithms/alns/operators.py) 的启用集合分类。五种破坏都清除目标任务的放置和模式，均不直接切换模式。

|算子|作用|处置|
|---|---|---|
|random|均匀抽任务|保留|
|criticality|高关键度优先|保留|
|congested|优先移出承载副本多的节点上的任务|保留|
|high_risk|关键度乘主节点执行中故障概率，并非精确恢复时间|删除|
|over_backup|从主动任务中优先移除低关键度者|删除|
|insert|多项加权插入分，含风险和恢复项|保留|
|min_cost|最小节点执行费用|保留|
|min_recdelay|最小估计恢复风险|删除|
|active_enhance|插入后再尝试把高风险被动任务提升为主动|删除|
|passive_downgrade|插入后将被动风险在预算内的主动任务降级|删除|

五种修复都调用 _repair_core，均能改变移出任务的模式和节点。后两种另可改动未移出的任务。保留的两种仍按 rec_risk > budget 尝试主动模式，由 _choose_active_replicas 在异域可行节点重选副本，否则被动。只删除专用算子，保留通用评分与模式判断、轮内扰动、初始解和 R1。low_gcn 与 worst_node 原本未启用。
