# 任务 X 小实例锁定与核对

## 样本与文件

从仓库根目录执行。开发面板位于 `results/f43_followup/dry/small/`，正式面板位于 `results/f43_followup/small/`。各面板的 `lock.json` 记录预注册文件、参考脚本、W 父清单、F4.3 配置和 `cases` 的摘要。`cases_sha256` 对排序后的规范 JSON 计算，快照的 `sha` 对文件原始字节计算。快照路径 `path` 相对仓库根目录，可用 W 的 `load_instance(path, load_f43_config())` 读取。加载会重新计算参考工期，单纯检查锁定内容请使用下方的 `--check`。

正式面板按 W 清单顺序取 13 个家族的 g=0、medium 负载、tight 档父快照。依次枚举 n ∈ {6, 8}、r ∈ {0, 1}，每个样本的档位顺序为 tight、medium、loose。按预注册调用 `small_triplet`，三档共用任务、机器和抽样记录。仅在构造时用单副本 HEFT 计算参考工期。首个种子为 `130000000 + 100*w + 10*n + r`。只有连通抽样或指定的 HEFT 容量失败可以整组重试，每次加 1000，最多追加 20 次。耗尽后保留 `failed_draw.json` 并中止。其他错误直接中止。已有文件仅在逐字节相同的情况下允许复用。

以 `(w, g, n, r, sla)` 作唯一键。父快照和原图分别由 `source_path`、`source_sha256` 和 `graph`、`graph_sha256` 追溯。每行 `sample` 及对应快照的 `meta.sample` 保存相同的映射。

- `task_indices`、`task_ids`、`node_indices`、`machine_ids` 均以小实例的零基编号为下标，分别指向 W 任务编号、原图任务 ID、W 节点编号和机器 ID。
- `first_seed`、`seed` 和 `attempts` 给出最初种子、最终种子及逐次错误。成功项的 `error` 为 JSON 的 `null`。
- `external_sources` 以小实例任务编号为键，依原图输入声明顺序记录文件 ID、整数字节数和 W 父任务编号。原生外部文件的父编号为 `null`。

## 独立检查

`inputs.py` 在写入锁前逐例验证。它读取原图文件表，按每条父边独立求输入和输出文件集合的交集，再按输入声明位置、父列表位置排序。来自同一父任务的重复引用只计一次，不同直接父任务写入的同名文件分别计入。原生外部文件保留每次声明。零字节文件跳过，图内零量控制边保留。

每个任务都以整数核算，要求 W 原生外部字节与全部父边字节之和等于小实例云端读取字节与图内父边字节之和。逐项检查原图文件来源、云端读取总量及多文件边界，防止文件合并或次序改变。另查弱连通性、诱导边、每层两台机器的故障域、负载与资源、驻留内存、输出、价格、分项利用率、三档数据一致性和 D、W 与参考工期的乘积关系。只读核对不会重新抽样、调度或求解。

```powershell
python -B results/f43_followup/inputs.py dry
python -B results/f43_followup/inputs.py dry --check
python -B -m pytest -q -p no:cacheprovider results/f43_followup/test_inputs_x.py
```

开发空跑取 W 开发清单前两张 tight 图，分别为 RASflow 51 和 RASflow 101。下表按基础样本计数，三档没有重复计数。

| n | r | 首个及最终种子 | 边数 | 云端读取的文件数 | 尝试次数 |
|---|---|---|---|---|---|
| 6 | 0 | 139000000 | 5 | 30 | 1 |
| 8 | 1 | 139000001 | 7 | 55 | 1 |

六例均通过静态核对和 W 加载后重新序列化的一致性检查。开发 `cases_sha256` 为 `16c4e8aa78a573e6475c30b4a3654ba61a5b99367013d9927cb19ae4083800c7`。

## 正式面板

开发空跑完成后按阶段一第 7 项执行以下命令。第二条只读核对。

```powershell
python -B results/f43_followup/inputs.py formal
python -B results/f43_followup/inputs.py formal --check
```

## 阶段一正式锁定结果

[正式小例锁](small/lock.json)由 13 份不同的 W 父快照构造。52 组均在首次抽样成功，追加重试 0 次。按父图、任务编号和机器编号检查有 52 组不同样本。每组 3 档 SLA，共 156 个唯一键、实例 ID 和路径。每个规模与 SLA 的组合有 26 例。

- 锁文件原始 SHA-256 为 `bad8706afb8849f5812f6c28e97d718d8d0bbf18163e09533c481bee1a97cc65`。
- `cases` 规范化 SHA-256 为 `20b9aeb89c1b53e5694fd8a85e5877ce5eec9afe6c6a06d6afd063a1a7d28e7e`。
- 独立静态复核通过，未在正式小例上运行任何比较方法、`solve` 或 `prove`。
