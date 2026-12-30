# F4.2 加强基线 Longest-First-Search+R1

[原版 Longest-First+R1](LONGEST_FIRST_F42_ZH.md) 一次确定所有主副本位置。[加强版](../src/gcnalns/algorithms/longest_first_search.py) 在与 V3 相同的进程 CPU 预算内搜索多组主机布局。每组布局都使用同一条最长任务优先规则添加备份。这样可以考察允许优化主机位置后，固定的保护规则能达到什么水平。

## 主机搜索

1. 先后用 [BA-HEFT](../src/gcnalns/algorithms/ba_heft.py) 构造两组无备份起点。第一组优先最早提交，第二组优先单份部署费用，同价选最早提交。某次构造因容量不足失败时跳过该起点。
2. 之后每四次提议中，前三次用原有随机移除算子选择部分任务，第四次重新放置所有任务。局部操作随机选取 1 到 $\lceil f n\rceil$ 项任务，$n$ 是任务数，$f$ 使用配置中的 `alns.max_removal_frac`。每次用 [V3 放置函数](../src/gcnalns/algorithms/rc_alns_v3.py) 的单副本模式重建，保留待重建任务的原主机容量，依次放开预留并在合法候选中选择费用低或提交早的主机。构造阶段每任务恰有一份副本。
3. 已经有可行解时，下一次提议以当前最低价可行解对应的主机布局为基础。此前沿用最近构造成功的主机布局。可行性与加备、裁剪后的总价会影响后续主机选择。每次重建都从单副本布局开始，先前选择的备份不会带入下一组。
4. 按任务 ID 排列主机编号，对重复的主机布局只核验一次。若两种构造都失败，或所有主机组合已枚举完，可提前返回。未能构造布局不代表问题无解。

## 每组主机布局的保护与计费

原版和加强版共用 [保护流程](../src/gcnalns/algorithms/longest_first.py)。先核验零备份方案。即使未通过 D 或 W，也允许继续加备份。按任务在当次主机上的纯计算时长降序添加，同长取任务 ID 较小者。备份机要满足容量及不同故障域要求，优先最早提交，无合法候选则跳过。每加一份即核验，首次达标后停止添加并调用 [R1](../src/gcnalns/algorithms/alns/pruning.py) 尝试去掉冗余备份。

总价使用 F4.2 正常排程的计算、存储和网络费用。搜索不改变保护顺序、备份选点和裁剪规则，未额外引入全备份保底。主机搜索本身会用到保护后方案的核验结果，解读时应把它归为固定保护规则下的主机搜索。

## 预算和结果

采用 [Clock](../src/gcnalns/experiments/budget_panel.py) 的原预算，每任务 2 个 CPU 秒。起点构造、邻域移动、加备份、验证、计费和 R1 使用同一时钟。每次完整的可行性判定和费用计算结束后立即检查时间。恰好在上限完成的解可计入，超过上限的结果不计入。若 R1 被打断，预算内已经核验通过的前缀或较便宜的裁剪结果仍可返回。同价保留最早记录。

用 `load_f42_config()` 加载配置及实例，`m_max=2`。入口为 `LongestFirstSearch(cfg, seed=0).schedule(instance)`，亦可通过 `get_scheduler("Longest-First-Search+R1")` 获取调度器类。每次调用只处理一个实例。

| 记录 | 含义 |
|---|---|
| `solver.feasible`、`sol.meta['found_feasible']` | 预算内是否有完整可行性证明 |
| `solver.events` | 首次可行及后续严格降价的记录。每项为 CPU 秒、墙钟秒、总价、部署快照和主机布局序号 |
| `sol.meta['longest_first_search']['stop']` | `budget` 到达预算，`all_layouts` 已枚举全部组合，`construction_failed` 两个起点均构造失败 |
| `layouts`、`feasible_layouts` | 开始处理的不同主机布局数、至少有一个预算内可行方案的布局数 |
| `checks`、`r1_checks` | 预算内完成的核验总次数及其中 R1 核验次数 |
| `best_updates`、`best_layout`、`best_stage` | 含首次可行的更新次数、最佳布局序号、最佳阶段。阶段分成 `primary`、`protected`、`r1` |
| `cost`、`budget_cpu_s`、`cpu_s`、`wall_s` | 可行总价、预算及实际耗时。核验在截止后完成时，实际 CPU 时间可能略高于预算 |

失败时费用为空，返回最后一份预算内已核验但未达标的部署。如果没有任何核验在预算内完成，则返回空部署。统计失败率时这两类情况都算失败，不能把空费用当成零成本。

[单元测试](../tests/test_longest_first_search.py)仅使用小图及虚拟时钟，覆盖主机移动、按布局重排、可行前缀保留、超时判定和无可用容量。这里没有给出实测对比结论。
