# V3.3 搜索冻结记录

**此后不再改搜索，正式测试前后都一样。**

选定 `RCALNSV33` 默认版，保留提前 R1，关闭故障池刷新。依据为[预注册](../results/v33_dev/check_f42_02/PLAN_ZH.md)及[开发检验结论](../results/v33_dev/check_f42_02/REPORT_ZH.md)。

|里程碑|提交|
|---|---|
|求解器| `99da5addf05a97d18f2a9def2fba79d1e709f0cd` |
|预注册| `3df5a7b7d64bc0f45caa099a095d61b81be817a4` |
|检验结果| `0117fb33039de8b3cee047a4a24d65c25eab4151` |

## 完整参数

```python
V33Options(
    group_probability=0.2,
    wide_joint_probability=0.2,
    wide_joint_fraction=0.5,
    scarcity_probability=0.15,
    chain_probability=0.15,
    enabled=True,
    refresh=False,
    early_r1=True,
    reset_after=50,
    refresh_after=25,
    penalty_factor=1.05,
    penalty_max=10000.0,
)
```

每任务预算 2 个进程 CPU 秒。运行配置从 `config/dev/rc_alns_v2.yaml` 派生，F4.3 只切换外部输入重读策略。[模型验收](MODEL_F43_ZH.md)包含原检验 15 个百任务输入的全部 450 个最终部署。

## 文件身份

对文件原始字节将 CRLF 统一为 LF 后取 SHA-256。[完整清单](../results/f43_dev/sources.json)逐项登记原求解器和本次版本的 119 个 Python 源文件和 1 项配置。下表路径相对 `src/gcnalns/algorithms/`。该目录只有 `v32_profile.py` 发生变化，只改了不进入搜索的 `deadline_witness`，原文件哈希为 `beeaa4e40a320268d003a1abcb9cbc9fc05eb3aea5ca37a51b98c8f3ead02cbf`。

|文件|冻结 SHA-256|
|---|---|
| `rc_alns_v33.py` | `a482b520cac4666220fa9a95359d39b52b3e5e15b84f56c0ac3773703edb53a5` |
| `v33_refresh.py` | `2cf9543a4fd3d791caf44d84038e5281f2325a8584b9ee94e311103a7e88e480` |
| `rc_alns_v32.py` | `2fbfb8a3e63b5e64cfd0c616aa16d7d0fe054dda04c6e7577083ee16a0ac9793` |
| `v32_profile.py` | `976e73529911efbdad5b580b252ffe2beaab4a39214539078ffe71f1d8fb1c7f` |
| `v32_chain.py` | `1a246fa7aa97f5aa0d3397429b51fa7a03654a4c44b4586c11404d3d66f3204d` |
| `v32_scarcity.py` | `ecb945dd88531b5634d970c6743090707400004b0fd3545d89ca72e903fd9fb3` |
| `rc_alns_v31.py` | `c716d497f5267337f1313d2684677a940f5e934b06873daac02bc1db95953116` |
| `rc_alns_v3.py` | `3cae26a3f5b6fc5c3d0183d2a71bbcdb1e915ea01bce3f4e641c45e55f73fcbc` |
| `rc_alns_v22.py` | `4fda104a1eab73c49569e0de44612b336801fc414dc8f4ee0acb30767f5d3c92` |
| `rc_alns_v2.py` | `744c1553c2d8ca1ceb6224a16df76bb79d44bd5175e01d0eba00750992d3cd34` |
| `rc_alns_b_v12.py` | `80679c4daaff58573df33584fd10d1babcf4ce2abfcffaacf2778ad35fa5f685` |
| `alns/pruning.py` | `61615d37910f74724c769446e955b6a01ff97e015202a847dc88ab52810c4712` |
| `alns/solver.py` | `a3333bd059a780e08999353cb61e3c331da857c94f42bac4ff72f7350d489334` |
| `ba_heft.py` | `0af75437f03131b44d2580ccf4257184df5debb24b9b2b3d8104a94b2d228be3` |
| `ba_rules_f42.py` | `1b68ac20188e1cd74ca3e25f51f2410ab9c9297cf1c27edf19b8a9a4c337adfa` |

## 逐事件复跑

[核验脚本](../results/f43_dev/freeze.py)使用 `load_f43_config()`、`v5_SIPHT_medium_high_tight_3` 和种子 1101，对照检验的 [337 号记录](../results/v33_dev/check_f42_02/raw/337.json.gz)。存档 148 条，[本次日志](../results/f43_dev/trajectory.json) 149 条，共同前缀 148 条的轮号、步骤、费用、备份数、来源和部署哈希逐条一致。CPU 时间戳保留为实测值，受运行负载影响，不纳入事件相等判断。
