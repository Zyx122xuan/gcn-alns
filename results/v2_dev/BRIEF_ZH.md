# RC-ALNS v2 开发集评估简报

本简报只使用 `results/v11_search_dev/panel.csv` 的 240 例开发输入。没有读取或运行测试、封存数据。v1.2 冻结文件保持不变，v2 代码和配置位于新增文件。

## 预先约定的规则

开发阶段的规则 R1–R4、bootstrap 次数和随机种子见 [`预先约定规则`](PREREG_ZH.md)。以下结果只按预先约定的差值和基础组合簇区间计算。

## 规则对照

|方法|R1|R2|R3|R4|描述性采纳判断|
|---|---|---|---|---|---|
|V2|通过|通过|不通过|通过|未满足|
|V2-lite|通过|通过|不通过|通过|未满足|
|V2-pool|不通过|通过|不通过|通过|未满足|
|V2-op|通过|通过|不通过|通过|未满足|

## 对 v1.2 的差值和簇 bootstrap 95% 区间

三档合并把 c=0.1、0.5、2.0 的预算行合并计算。成本差使用全部实例在 c=2.0 下的共同可行运行。

|方法|三档合并可行率差（百分点）|tight 档 c=2.0 可行率差（百分点）|c=2.0 共同可行成本差|
|---|---:|---:|---:|
|V2|3.565 [1.828, 5.433]|10.417 [4.583, 17.083]|0.615% [-0.186%, 1.512%]|
|V2-lite|6.065 [3.950, 8.277]|16.667 [9.583, 24.167]|1.110% [0.263%, 2.001%]|
|V2-pool|1.250 [-0.098, 2.663]|2.083 [-1.667, 6.250]|0.947% [0.178%, 1.824%]|
|V2-op|3.241 [1.807, 4.775]|8.750 [3.333, 15.000]|1.412% [0.698%, 2.205%]|

## 可行率和共同可行成本差

### V2

|分组|c|可行率|共同可行成本差|
|---|---:|---:|---:|
|all|0.1|0.842|0.204%|
|all|0.5|0.906|0.771%|
|all|2.0|0.939|0.615%|
|real_small|0.1|0.857|0.831%|
|real_small|0.5|0.906|1.411%|
|real_small|2.0|0.956|1.446%|
|synthetic_medium|0.1|0.917|-0.400%|
|synthetic_medium|0.5|0.978|-0.896%|
|synthetic_medium|2.0|0.978|-0.822%|
|real_medium|0.1|0.696|-0.937%|
|real_medium|0.5|0.807|1.487%|
|real_medium|2.0|0.837|0.160%|
### V2-lite

|分组|c|可行率|共同可行成本差|
|---|---:|---:|---:|
|all|0.1|0.869|1.305%|
|all|0.5|0.929|1.556%|
|all|2.0|0.963|1.110%|
|real_small|0.1|0.879|2.520%|
|real_small|0.5|0.938|2.714%|
|real_small|2.0|0.975|1.937%|
|synthetic_medium|0.1|0.950|0.022%|
|synthetic_medium|0.5|0.989|-0.667%|
|synthetic_medium|2.0|1.000|-0.553%|
|real_medium|0.1|0.733|-0.684%|
|real_medium|0.5|0.822|1.441%|
|real_medium|2.0|0.874|1.079%|
### V2-pool

|分组|c|可行率|共同可行成本差|
|---|---:|---:|---:|
|all|0.1|0.831|0.545%|
|all|0.5|0.876|1.023%|
|all|2.0|0.910|0.947%|
|real_small|0.1|0.837|1.153%|
|real_small|0.5|0.869|1.654%|
|real_small|2.0|0.901|1.537%|
|synthetic_medium|0.1|0.922|0.075%|
|synthetic_medium|0.5|0.972|0.082%|
|synthetic_medium|2.0|0.989|0.094%|
|real_medium|0.1|0.689|-0.790%|
|real_medium|0.5|0.770|0.542%|
|real_medium|2.0|0.830|0.385%|
### V2-op

|分组|c|可行率|共同可行成本差|
|---|---:|---:|---:|
|all|0.1|0.851|1.301%|
|all|0.5|0.894|1.683%|
|all|2.0|0.931|1.412%|
|real_small|0.1|0.852|1.788%|
|real_small|0.5|0.904|2.014%|
|real_small|2.0|0.953|1.807%|
|synthetic_medium|0.1|0.939|0.519%|
|synthetic_medium|0.5|0.972|0.715%|
|synthetic_medium|2.0|0.978|0.701%|
|real_medium|0.1|0.733|1.007%|
|real_medium|0.5|0.763|2.233%|
|real_medium|2.0|0.800|1.248%|

## 首次可行时间、主动任务和池内模拟

- **v1.2** 的累计 CPU 为 23.666 小时，池内模拟 0 次，占搜索 CPU 0.000%。
- **V2** 的累计 CPU 为 23.668 小时，池内模拟 8794442 次，占搜索 CPU 10.754%。
- **V2-lite** 的累计 CPU 为 23.667 小时，池内模拟 8725036 次，占搜索 CPU 11.530%。
- **V2-pool** 的累计 CPU 为 23.667 小时，池内模拟 8541575 次，占搜索 CPU 10.458%。
- **V2-op** 的累计 CPU 为 23.666 小时，池内模拟 11964533 次，占搜索 CPU 17.590%。
- **RA-MOMA-exact** 的累计 CPU 为 63.824 小时，池内模拟 0 次，占搜索 CPU 0.000%。

## 仅在 V2 解出或仅在 v1.2 解出的实例

- V2 至少一次解出而 v1.2 三次均未解出：dev100_CyberShake_medium_h33_tight_real、dev100_CyberShake_medium_h72_tight_real、dev100_Epigenomics_medium_h7_tight_real、train_CyberShake_small_high_r5_tight_draw2_real、train_CyberShake_small_high_r5_tight_real、train_Epigenomics_small_high_r4_tight_draw1_real、train_Epigenomics_small_high_r4_tight_draw2_real、train_Epigenomics_small_medium_r4_medium_draw2_real、train_LIGO_small_high_r4_tight_draw1_real、train_LIGO_small_low_r4_tight_draw1_real、train_LIGO_small_low_r4_tight_draw2_real、train_LIGO_small_medium_r4_tight_draw2_real、train_LIGO_small_medium_r4_tight_real
- v1.2 至少一次解出而 V2 三次均未解出：train_LIGO_small_high_r4_tight_draw2_real、v5_SIPHT_medium_high_tight_3

## 复算数据

压缩行数据见 [`rows_compact.csv`](rows_compact.csv)，其中去掉了输入 provenance 字段。
