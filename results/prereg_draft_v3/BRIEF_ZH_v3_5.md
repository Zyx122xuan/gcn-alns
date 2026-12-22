# 正式测试预注册草案 v3.5 · RC-ALNS-B（冻结 v1.2-r3）

正文只描述最终状态，版本沿革见文末附录。

## 1　面板与来源

**方案 (c)，全部新建。** 真实 small 135 例、真实 medium 60 例、合成 medium 60 例，共 255 例。各来源按 5 种工作流 × 3 档 SLA 均衡分 15 层，每层无放回纳入 9、4、4 例。真实图每图族 small 各负载取 rep 0、1、2，medium 低/中/高分别取 {0}/{0,1}/{0}。65 个真实基础组合各配三档，另有 60 个合成实例。仅在合并主面板上判定，分来源、规模、工作流、SLA 及其交叉分组作描述。禁止使用 independent_v1 test、原 real_v1 test、test2 或任何封存数据及其衍生物补样。

只按 [公开窗口索引](../../data/real/alibaba_windows.csv) 选窗。每档取 `role=unused`、`eligible ≥ 500` 且小时数严格大于该档最后一个 val 小时的窗口。全局排除 train/val 27 窗、preview 5、57、74，原协议 9 窗（低 141、164、170，中 147、171、184，高 175、186、191），以及 test2 的 9 窗（低 140、163、168，中 145、169、183，高 174、185、190）。后者只采用给定的排除小时。**新增间隔条件。** 对上述四组排除窗口取并集，不区分负载档。候选 h 距集合内每个小时至少 2 小时，即 h、h−1、h+1 均不得落入该集合。候选按小时升序，任一档 m < 3 立即停止并报告，不放宽条件。零基下标为 `round(k × (m − 1) / 2)`，k=0、1、2。以下用 Python round 取整，medium 的中间位置为 round(2.5)=2。

|档位|最后 val|全部候选小时|m|零基下标|选定 W|
|---|---:|---|---:|---|---|
|low|136|138、143、166|3|0、1、2|**[138,143,166]**|
|medium|131|133、158、159、160、161、180|6|0、2、5|**[133,159,180]**|
|high|156|177、178、179、181、188|5|0、2、4|**[177,179,188]**|

相邻小时的资源条件和负载高度相关，因此在未接触任何测试数据、只依据公开窗口索引和给定排除小时的情况下增加间隔条件。该条件只限制候选与排除窗口之间的距离。选中窗口中 **high 179 与 medium 180 相邻**，分属不同负载档，可能保留相关性。没有在查看资源池或求解表现后筛选。


## 2　构建版本、种子与分层规则

构建函数与流程以提交 `5ca0755d0af939d2d323ab09bdec8d072246367e` 为参照，正式组装使用冻结提交中的代码。两者在 `src/gcnalns/core/dag.py`、`src/gcnalns/core/model.py`、`src/gcnalns/data/links.py` 上不同（v1.1 加速改动，提交 2013ef15）。已在 15 个开发实例上验证两者的构建输出逐字节一致（`results/m4_tests/build_chain/compare.json`），构建链指纹按冻结提交登记，见第 8 节。组装脚本在构建任何正式实例之前核对构建链指纹，不符即停。只调用列出的函数，不运行历史入口，不做校准、旧协议读取或试跑。保留 formalv2 与 formalv2large 作为 ID 字段，版本由预注册、清单和摘要标识。

1. 固定工作流序号 i 为 Montage、CyberShake、Epigenomics、LIGO、SIPHT 的 0–4，负载序号 j 为 low、medium、high 的 0–2，SLA 序号为 tight、medium、loose 的 0–2。W 严格取第 1 节三行，禁止调用旧 partition 代选。实际资源读取只能使用第 8 节登记的 `formal_pools.read_formal_pools(cfg, windows, role="unused")`。windows 显式传入负载档到小时列表的映射，且必须为上表组合的非空子集，不接受重复小时。只筛选对应的 eligible 机器。核对 P3 资源缓存 SHA-256 和 trace 配置，逐窗核对档位、角色、机器唯一性及按 machine_id 升序的顺序。锁表时另对照公开索引核对 eligible 数。不得改标签、直接使用 read_pools 或放宽任何检查。若不符即停。
2. 真实图取 `data/raw/pegasus_dax/` 下 `real_v1.protocol.files.small` 的 Montage_50、CyberShake_50、Epigenomics_46、Inspiral_50、Sipht_60 和 `files.medium` 的 Montage_100、CyberShake_100、Epigenomics_100、Inspiral_100、Sipht_100，文件扩展名均为 `.xml`。保留原始任务、边和通信量。small 50 节点，medium 150 节点。用 `real_inputs.base_case` 构建基础实例，按 `apply_scenario` 各取三档一次，使用 `instance_builder.instance_to_dict` 序列化。
3. 新建真实样本对每个 (规模,i,j,rep) 只抽一次资源，窗口为 `W[j][(i+rep)%3]`。small 序号 `q=9*i+3*j+rep`，medium 序号 `q=45+4*i+[0,1,3][j]+rep`。资源种子为 `101000000+q`，角色固定为 `formalv2`，ID 沿用 `base_case` 和 `apply_scenario` 的拼接规则。固定使用 q=0–64。三档 SLA 共享同一个图和快照。真实 small 每层低/中/高各 3 例，真实 medium 每层 1/2/1 例。
4. 合成 medium 沿用 `scripts/v5_medium.py::prepare` 的 **100 任务、150 节点**设计。对每个 i、j 遍历 b=0,1,2,3，令 `u=12*i+4*j+b`，取 SLA 序号 `(i+j+b)%3`、窗口 `W[j][(2*i+b+j)%3]`、资源种子 `102000000+u`、DAG 种子 `103000000+u`。用 `synthetic.generate_raw_workflow(工作流,100,DAG种子)`、`real_inputs.draw`、`case_meta`、`instance_builder.build_instance` 和 `instance_to_dict`。ID 为 `formalv2_syn_{工作流}_medium_{负载}_{SLA}_{b}`。60 个图和快照分别唯一，每图族 × SLA 4 例，每负载 20 例。不套用默认合成规模的 150 任务值。
5. 新建真实与合成实例均用冻结主配置，保留 ranku、hybrid、trace1、一级故障域整簇无放回抽样，每域最多 5 台。使用 `results/real_v1/p5/frozen.json` 中训练期 `references` 与 `bounds=[0.5,1.5]`。保持无容错 HEFT 的 T_ref、三档 (α,β) 分别为 (1.75,0.35)、(2,0.60)、(3,1.50)，恢复窗口下限 2 秒。不得再校准。新文件用 UTF-8 紧凑 JSON，字段按构建函数输出顺序，禁止非有限数。保留种子、窗口、机器 ID 和原始来源元数据。
6. 固定以上全部位置，层内不另抽签、不按可行性或成本筛选。排序键依次为来源（真实 small、真实 medium、合成 medium）、i、SLA 序号、j、rep 或 b、ID。面板清单按此顺序保存，执行混排和统计排序彼此独立。共计 65 个真实快照、60 个合成快照。跨 SLA 复用真实快照，255 个实例对应 125 个基础组合。

**种子区间核对。** 下表为闭区间，最后三项只在纳入 large 时使用。

|用途|基数|最大值|
|---|---:|---:|
|真实 small、medium 资源|101000000|101000064|
|合成 medium 资源|102000000|102000059|
|合成 medium DAG|103000000|103000059|
|真实 large 资源|104000000|104000014|
|合成 large 资源|105000000|105000014|
|合成 large DAG|106000000|106000014|

六段两两不交，均在 32 位有符号整数范围内。按 [静态核验](metadata.py) 检查合并版本的构建与方法源码、配置、开发脚本、简报与输入登记共 187 份，含下划线写法，区间内常量命中 0。已将既有基数和偏移所在的 0–6000000 整段避开，覆盖 2026、12026、32026、42026+h、52026 系列（含 10000/20000/30000/40000 偏移及历史扩样）、850000 系列及 DAG 偏移、2100000、2200000、3100000、4000000、4100000、旧草案 5100000 至 5600000。检查针对构建种子基数，不把动态哈希派生的搜索种子视为构建基数。没有从测试或封存文件反查种子。[核验记录](metadata.json) 留存检查范围和各文件摘要。


## 3　排除开发数据与锁表

- 比对全体开发输入及其衍生版本，含 train、val、预览、P4 诊断、校准、v4/cost、v5/medium60、v5/supplement/real_medium、v5/ccr 的 raw 和变换版、冻结核验及 v2、v2b、v2c 的全部母体。必须覆盖 `results/budget_v2c_real_medium_dev/exclude_real_medium.csv` 全 135 例。只用开发侧输入登记和上游资源元数据，禁止从任何其他测试集反查。排除 train、val 的全部 27 窗和 preview 3 窗。对 P4 在 selected 上的诊断样本，沿用 `tools/audit_real_domains.py` 的规则。第 h 小时的机器按 machine_id 排序，用 `default_rng(42026+h)` 无放回抽 500 台，核对并排除与其前 50、150 或 500 台相同的快照。
- 分别比较实例 ID、原文件 SHA-256、`instance_record.content_sha256`、`resource_sha256`、小时与有序机器 ID 的组合哈希及同小时排序后机器集合。更名、改变 SLA、重排机器都不能绕过隔离。缺少对应哈希时从许可范围内的开发输入补核或以互斥窗口证明快照不同，无法判明的记录不予放行。真实 DAX 允许图本身复用并披露，合成图还须与开发图按 `workflow_sha256` 排重。
- 面板内 ID 和文件哈希须唯一。仅允许同一真实基础组合的三档 SLA 共享内容和快照。核对所有层计数、源文件与资源缓存摘要、构建种子、工作流和资源哈希。若来源不符、发现冲突、缺额或核验不完整，停止并记录原因，禁止临时换窗、换种子、替换或删减实例。通过后才可提交固定清单，逐行记录上述标识、分层、窗口、种子、路径、摘要与求解偏移。

- 排除 large_probe_dev 的 6 个开发实例及其快照、`data/instances/large` 的 15 例开发池和快照，以及 E、F、G、H 回放及离线派生的开发输入。
- 已按公开索引分档将 selected 前 6 窗列为 train、随后 3 窗列为 val，其余 3 窗核对原协议小时。W 与 train/val 27 窗、preview 3 窗、原协议测试 9 窗、test2 的 9 窗分别交集 **0、0、0、0**，最小距离分别为 **2、59、2、2** 小时。[复算记录](metadata_v3_1.json) 含全部候选和相邻对。P4 [开发诊断登记](../real_v1/p4/domains.csv) 的 216 行对应 36 窗 × 3 种前缀长度 × 两个域来源，核对种子 42026+h、小时、前缀长度与抽样摘要后有 108 个不同抽样，按小时排除全部 108 个，潜在同小时快照重合 **0**。不同小时允许出现同一物理机器。新窗口只核验公开元数据，未读取其资源池。正式实例 ID、内容、资源、图和机器集合等锁表检查仍须在组装时逐项执行。


## 4　方法、预算与报告

冻结提交 `aee2a1b9602ed02529bcdc8331ac0bd913e0a52b`，配置文件 SHA-256 为 `037e432050479472c1e057f73c2bc059584dc97cf88c7b94dda05db8e283a89a`，方法源码总指纹为 `61f331ebb8f9b359818c0ec7dd944fb6087f928e6f7059f6fdd7426b078f6817`（64 个文件）。所有方法和末验显式加载同一冻结配置。共享验证器对所有方法启用 S1 有序邻接、S2 验证内次序复用、S3 链路下游传播，S4 全局邻接、S5 链路扰动缓存与 S6 拓扑序和插入前通信复用在适用路径生效。

E1 只用于 RC 初始化、搜索、重启和 R1 试删。每条运行按最近违规优先检查当前仍存在的至多 10 个池内键，再按 node、task、link 遍历其余场景，类内保序。键分别为节点 ID、任务 ID 与副本序号、边与两端副本序号。遇首个 `delay > r_eff + 1e-9` 即否决并将键移至池首。仅可行性缓存条目遇完整请求必须重算。否则遍历全部场景并按原顺序计价。+RA 修补、RA-MOMA-exact 和独立末验均完整验证。+RA 后另做 R1 时只允许试删使用 E1。

主方法 RC-ALNS-B v1.2（冻结配置 `config/frozen/rc_alns_v12_r3.yaml`）。第 1 轮为混合轮，除空转修复外，初始化、搜索、精确验证、缓存和 R1 语义与 v1.1 首轮相同。一轮自然结束且仍有预算时，从头独立启动下一轮，轮数不设上限（v12.max_rounds: null），直到预算耗尽。第 k 轮（k≥2）的种子取 content_hash(["rc-alns-b-v1", 实例ID, 原种子偏移, k]) 的低 64 位；k 为偶数时只允许被动容错（m_max=1），初始解按 m_max=1 重新选择；k 为奇数时为混合轮（m_max=2）。空转修复：当前解没有主动任务时，轮盘赌若抽中多余备份破坏算子，就在其余破坏算子中按当前权重重抽，被排除的这次抽取不计步、不打分、不做修复。各轮共享本次运行的精确验证缓存和违规场景池，不继承搜索状态。返回截止时已确认的最低精确成本可行解，同价取最早。调度器初始化时校验 v12 配置，拒绝未知键、缺失键，以及 alternating 或 empty_fix 不为真；实际轮次策略由 round_mode 决定（alternating / passive / hybrid）。结果字段 method_version 记为 v1.2，冻结修订版由方法指纹唯一标识。

主表另列 RA-MOMA-exact，以及 HEFT、PEFT、Reactive-Only、Critical-Path Backup、Criticality-Based Hybrid、Reliability-Aware、RECR-D、HFWPF、Full-Proactive、Standard-GA、RA-MOMA 的原版和 +RA。附表列十一种 +RA+R1。固定主要对照为 Reactive-Only+RA 和 RA-MOMA-exact，不根据正式结果重选。全部基线逻辑、RA 修补、调度评估、恢复语义、成本函数和故障集合不变。

搜索每例 3 次，偏移 **200、201、202**。按进程 CPU 秒计，预算为 c × 实际任务数，c 取 **0.1、0.5、2.0**，主档为 2.0。同一条轨迹取三个截止点，RC 每 0.1 CPU 秒采样。输入加载和独立末验不占搜索预算，跨界原子操作计入实耗并单列超额。构造法每例一次，不受截断，配对时匹配三次搜索，构造法自身可行率按实例计。原版和后处理共用同一基线输出。搜索基线用余额修补，耗尽则另给 RA 1 CPU 秒，额外 CPU 与墙钟实耗单列。附表 R1 和独立末验另计。

**RA-MOMA-exact 保留原参数 `pop_size=50`、`intensify_size=20`，未针对固定预算调整。** 仍按原规则选解。初始种群未完成时只在已精确评估的前缀中选解，不反馈到后续搜索，不使用半完成的子代。截止前一个个体也未评估完时记为空前缀、无部署、不可行，计入分母，继续原轨迹。保留原始 `generation` 字段。−1 表示首代（初始种群）未完成，0 表示完成初始化，正数为已完成的演化代数。按 small、medium 各规模 × 三档预算报告 `max(0,generation)` 的中位数、首代未完成次数（`generation == -1`）和分母，另分列真实与合成 medium。崩溃无代数记录时单列缺失数，不伪造代数，不改变可行率分母。

## 5　调度与核验

全部方法在同一台已校准机器上统一使用 **26 进程**。按种子 2026 混排方法 × 实例 × 重复，单次运行内部单进程，OMP、MKL、OPENBLAS、NUMEXPR 线程数均为 1。记录实际 CPU 和墙钟时间、迭代数或代数、验证次数、缓存命中、事件时刻、步号与成本。每条运行先调用 `pair_factors.cache_clear()`，再加载实例、配置并启动预算计时。独立末验绕过搜索缓存。RC-ALNS-B 的验证计数分为**完整验证次数**（跑完全部场景，包括完整失败）和**提前否决次数**，禁止用 full_verifications 混计。按截止时已完成调用统计，跨界、命中及末验另列。所有返回解用共享验证器独立末验。

确定性复核核对输入哈希、自然终止的部署、可行性、总成本及主副本计算、额外副本计算、通信、预留、恢复五个分项，核对改进成本和步号。自然终止比较完整序列，有截断时逐位比较公共前缀，仅允许截断侧较短。各时点状态须属于公共前缀或尚未可行状态，沿时间轴单调不退。计时漂移与跨界单列。复核使用留存记录，不为核验重跑正式任务。


## 6　统计口径与判定

判定仅基于合并的 255 例。按相同实例和重复配对。可行率差为 RC-ALNS-B 减对照，单位为百分点。相对成本差为 `100 × (RC 成本 − 对照成本) / 对照成本`，仅用共同可行的重复，负数代表节省。各指标先在实例内平均，再对实例等权。报告共同可行对数和对应实例数。

**主判定按基础组合整组重采样。** 真实来源同一图与资源快照的三档 SLA 为一簇，按 G 的 `content_hash([tasks, edges, data, nodes, window, machine_ids])` 分组。合成实例各自成簇，键为实例 ID。合并面板共 45 + 20 + 60 = 125 簇。按 ID 排序汇总实例，簇键升序，使用 NumPy `default_rng(2026)`，以 `integers(0,K,size=(20000,K))` 在全体 K 簇中每次等概率有放回抽 K 簇，共 **20,000 次**。按抽中次数带入簇内所有实例、重复、方法和三档配对。分层配额仅用于组装，不分层重抽。各次以抽中的实例总数为可行率差分母，成本差只纳入有共同可行重复的实例，按出现次数加权，不能等权平均大小不同的簇。成本分母为零的抽样不产生该项估计，报告有效次数，无共同配对标明不可估计。

另按实例 ID 整组重采样（K=255，重置同一随机种子），报告双侧 95% 与 97.5% 区间，均只作敏感性分析。分位数用 NumPy 线性插值。

H1–H4 检验不同对照，**分别用基础组合重采样的双侧 95% 分位区间判定，不做多重比较校正**。取第 2.5、97.5 百分位。用同一批抽样另报双侧 **97.5%** 区间（第 1.25、98.75 百分位）作敏感性分析，绝不用于判定。比较未舍入端点，等于界值均未通过。

| 假设 | 固定对照 | 判定条件（基础组合簇 bootstrap 双侧 95% 区间，严格不等，差值均为 RC-ALNS-B 减对照） |
|---|---|---|
| H1 | Reactive-Only+RA | c=2.0 可行率差下限 > 0，且共同可行相对成本差上限 < 0 |
| H2(a) | RA-MOMA-exact | c=2.0 可行率差下限 > −3 个百分点，且 c=0.5 可行率差下限 > 0 |
| H3 | A1（无验证在环） | c=2.0 可行率差下限 > 0 |
| H4 | A7（只允许被动） | c=2.0 可行率差下限 > 0 |

## 7　执行顺序与测试后规则

以下步骤均未执行。确认方案后严格依次进行。

1. 先提交选定的预注册全文并记录文件 SHA-256，提交前缀为 `Preregister formal test:`。
2. 只通过第 8 节登记的资源入口按方案组装主面板与 large 附表，完成第 3 节隔离核验。锁表提交前缀为 `Lock formal panel:`，同时固定输入、只读入口、更新的 run_formal.py、A1–A8 八份消融配置（`config/frozen/ablations_v12_r3/`）、消融实现和 run_ablation.py 的摘要，并实现和固定第 13 节分析脚本。
正式锁表提交指：`Preregister formal test:` 提交之后，第一个以 `Lock formal panel:` 为前缀、且修改 `results/formal_panel/lock.json` 的提交。此前历史中误用该前缀修改开发锁表的提交（bb0d6ba5、59b57f93、a9c681a5）不是正式锁表。
3. 先用 `scripts/run_formal.py` 完成整个主测试（含 large），再用 `scripts/run_ablation.py` 运行全部消融。两者不得同时运行，也不得与任何其他计算任务同时运行。主测试和消融运行期间均不得查看结果，只允许调度器按既定规则处理崩溃，留存日志。两批全部结束后才解读结果。
4. 按 `Formal test results:` 先提交主测试结果、简报和哈希，再按 `Formal ablation results:` 单独提交消融结果、配对分析与哈希。禁止用前一批结果改变后一批的运行或报告。

以下规则对主测试及消融一并适用。正式测试开始后，禁止修改方法、基线、判定规则或统计口径。无论通过与否，完整报告所有方法、预算、分组、附表、区间和异常。**不重跑、不换种子、不剔除实例。** 唯一例外是单条运行崩溃，仅对该条按同一实例、方法、偏移、预算和环境原样重跑一次，保留两次日志。仍失败则该条记为不可行，保留在分母内，单列实例 ID、方法、偏移、受影响档位和错误。正常不可行、超时截断、计时漂移或结果不理想均不得触发重跑。任一假设未满足其全部条件，明确写为“未通过”，逐项报告点估计和区间，无法估计时说明原因，不改换指标。

**外部中断处置。** 断电、系统重启、休眠或进程被外部终止等非程序原因造成的中断，不属于崩溃。已完成并落盘的运行保留；中断时未完成的运行，按同一实例、方法、偏移、预算和环境从头重跑，日志中单列中断记录，不占用崩溃重跑的一次机会。恢复前核对工作区干净、HEAD 与方法指纹不变，否则停止。同一条运行因外部原因中断两次的，停止并报告。中断与恢复期间不得查看结果。


## 8　版本与哈希清单

所有登记表由 `python scripts/check_prereg.py DOC --commit aee2a1b9602ed02529bcdc8331ac0bd913e0a52b --identity results/frozen_v12_r3/identity.json --emit --out <临时文件>` 的输出原样生成。口径为 Git 原始字节 SHA-256，不做换行归一化。

表中四个外部摘要无法从仓库复算，来源逐一说明如下。P5 参数摘要来自 v2 登记，资源缓存摘要来自资源缓存 manifest 的登记值，v2c 原文摘要来自已发布的 v2c 原文，草案 v2 摘要来自历史草案文件。它们均保留脚本登记的外部摘要值。

| 对象 | 路径 | Git 原始字节 SHA-256 |
|---|---|---|
| 方法总指纹（64 个文件） | `results/frozen_v12_r3/identity.json` | `61f331ebb8f9b359818c0ec7dd944fb6087f928e6f7059f6fdd7426b078f6817` |
| 构建链指纹（17 个文件） | — | `0ee2b529b2680f3a36ef58a6b3a7a6539fd4b09f23c781050accbd06e342dbcf` |
| | `config/frozen/ablations_v12_r3/A1.yaml` | `78af78cf01cda84392e2f9d4223b160ad43320a9cd5372977f44de40150b548e` |
| | `config/frozen/ablations_v12_r3/A2.yaml` | `02c0eb3ceda3f7adce22792b9341b7f8f8bb85a35aef05ea13b13eee5f51ff02` |
| | `config/frozen/ablations_v12_r3/A3.yaml` | `96867b51074afafd93b384d3fed040bc761eb9a3b59c580698be9b42d5c3adfd` |
| | `config/frozen/ablations_v12_r3/A4.yaml` | `a16732b01d29843d9740816f78a959202e87d76b7f97b3e31a1ab29b965c227a` |
| | `config/frozen/ablations_v12_r3/A5.yaml` | `78b065eaf1479cc04e2f0d8e9aba39c6c207dc5462957e58479eb1175e2906e5` |
| | `config/frozen/ablations_v12_r3/A6.yaml` | `28466b20f001f8846c3b07f1bb643b0ff4c3d2b2366bf41f2c690947600eaf74` |
| | `config/frozen/ablations_v12_r3/A7.yaml` | `c77df44bb20d8ce83c3d0377decf6955b03b364d80e7492455ef5e8542723931` |
| | `config/frozen/ablations_v12_r3/A8.yaml` | `83e0e0f40c16cc6c252d99ff5793eea3f7035839724558ee09b94718f9708d38` |
| | `config/frozen/rc_alns_v12_r3.yaml` | `037e432050479472c1e057f73c2bc059584dc97cf88c7b94dda05db8e283a89a` |
| | `data/real/alibaba_windows.csv` | `f7acdba65730be1a58b669ab64382bc5a044d3ee4d060e76b353352b2fe7722e` |
| | `results/large_probe_dev/probe.py` | `f3e86c3e52027a23296f8330648f2ee31ecef2ef7309dfad58392c21e5f34cc0` |
| | `results/v11_search_dev/panel_run.py` | `49ed48fb0445c7b3b62ff4d006badeebe7e76e65c57b2e33f95d46209bf3f8cb` |
| | `scripts/run_ablation.py` | `ad9a3ab45c2367bb0ae14bcbe5b505e739816820536ba418ad7feca1e51f750f` |
| | `scripts/run_formal.py` | `588424217f2bc45f99de9ad802df3743cae0a6a777f3dfbb3bf5eebaddf15a25` |
| | `scripts/v5_medium.py` | `b443af98342b92d5f556efc3c2c58193ca17d89d602bda2dd9f415662110426e` |
| | `scripts/v5_real_medium.py` | `b2c3a8790e55fdd5f6e80be3e4f66696e2c7458630a9045695b017d1df39726b` |
| | `src/gcnalns/__init__.py` | `ec59fd2bf075157aed2fadf7f4cec69fedffc73bc9c59b85a37afdda548a1024` |
| | `src/gcnalns/ablations/v12.py` | `dae8dc733c5190b5a6b8667ddbf1275763f7034442dee89cb172bdf714572cfe` |
| | `src/gcnalns/algorithms/__init__.py` | `cd4b0482b6fc2447ca855fc9eafac152f6ac3d6fc3086f0354fd4d76659943ff` |
| | `src/gcnalns/algorithms/alns/__init__.py` | `3fe50c5f40ea9141e9db823893418a5c150cc06ed4511588c53bab51b91bc67a` |
| | `src/gcnalns/algorithms/alns/insertion.py` | `3c5dcf2a48af1438f183ea393fc448800521d875994fec3248c842b524a408f4` |
| | `src/gcnalns/algorithms/alns/operators.py` | `7b20e08317ccc1c6d409e11cc5a6da81c6f55203b0c2e3f9d7c970abed57a3d8` |
| | `src/gcnalns/algorithms/alns/pruning.py` | `61615d37910f74724c769446e955b6a01ff97e015202a847dc88ab52810c4712` |
| | `src/gcnalns/algorithms/alns/solver.py` | `09f950a657a83ad4419c36edf1de8c2bc40a4daf8d2f84792b2f1b6585c581ea` |
| | `src/gcnalns/algorithms/alns/worst_node.py` | `63f1245e8851870527c2cc09093ba6132f017845d16c52f57f831f5401b81333` |
| | `src/gcnalns/algorithms/base.py` | `bef420d971fa589c0a723fa06a2d9a17cabdaa5a353229727d839469b8aeaa0b` |
| | `src/gcnalns/algorithms/baselines.py` | `149dc24790cfc3f11bccec2db19d777aeb9c4c1423ea436cb49b44ec57341175` |
| | `src/gcnalns/algorithms/heft.py` | `6c1d2794c476737648061c3458c643e2117469d2129dfa4498c402271a9f6104` |
| | `src/gcnalns/algorithms/ra_repair.py` | `05a89b4aa3b03fa8481d29a0e9b2d58439eb5e4aa9e47ef4e8fc3c8ee58e38b0` |
| | `src/gcnalns/algorithms/rc_alns.py` | `ccda43a5369f40345b53916d495dcff794799dcbd2693bdd8ab0c3abfff91663` |
| | `src/gcnalns/algorithms/rc_alns_b.py` | `3957b01d88b54bf13e0e0da72acfaf26d8e9f890393e0a9b5515dc21122a1be0` |
| | `src/gcnalns/algorithms/rc_alns_b_v12.py` | `80679c4daaff58573df33584fd10d1babcf4ce2abfcffaacf2778ad35fa5f685` |
| | `src/gcnalns/algorithms/registry.py` | `0cfda6a24d370e4510dba2f4613f81d229ab20c596cedba7b0aecdadb988bb56` |
| | `src/gcnalns/algorithms/replicas.py` | `2afbdc55ad23bc71f9d7ec5188948fe9b43dcb84124979de4066efd9d1400dad` |
| | `src/gcnalns/config.py` | `800f956b87bb437e0f10ba0a195e8c3e41b4581844835b8f637e2800cc1a6971` |
| | `src/gcnalns/core/__init__.py` | `ab4fcae9b185cf95fd31cac47fa0b26b10fbae69bf53ac722416d43a1e252973` |
| | `src/gcnalns/core/cost.py` | `b5ca6260c0c582ea6a6a53fc8994deba70f793c09da25858519bffdb83ab66b8` |
| | `src/gcnalns/core/dag.py` | `8432d8aeeaa4e4bd59d9eeb1596adce24f730c9e06eb1cb74a64a8b606103be8` |
| | `src/gcnalns/core/fault_set.py` | `dc2a609e2cac831a5fad377c7eb2a4a3e309b7e7300e05015825da36da91ff9b` |
| | `src/gcnalns/core/model.py` | `3ed8dfb879b6d2dd246653c070c305004e875ac27273e9ff49aa444310a6d990` |
| | `src/gcnalns/core/protection.py` | `bac8d85dcf75cee270ef7b338668657f90408d7c3a40acfde5d8db05bd073a65` |
| | `src/gcnalns/core/recovery.py` | `38989afcedabea556529c8bb44ae6155e6a80d51091b5e38768728f8d377c2c3` |
| | `src/gcnalns/core/schedule_eval.py` | `b75f2d214c45dbd12ba32b7d7cd0027970a4a1c4bcbf2c3aa04a691fd6aca704` |
| | `src/gcnalns/core/verify_v11.py` | `434c9b8d7653f17528935ec62f89cbffd5af337cd37db7ff930d9a90637c6032` |
| | `src/gcnalns/data/__init__.py` | `c13eda982676def3916e1a6a94f9551a5c6560ad0a8e7ea6147f17bc52188197` |
| | `src/gcnalns/data/dax_parser.py` | `e0ec93d75699a928297b9bbe06013224c0ea048c4e48725299219a5578078a88` |
| | `src/gcnalns/data/formal_pools.py` | `85da3db868dd94b60810d8088a27b42df5804138f1ed3223fd848f7026867ae5` |
| | `src/gcnalns/data/instance_builder.py` | `a14b3b47f5beb3c56caaa987a25d7e97bb2948a0987747d145f4faccd6ae6f7b` |
| | `src/gcnalns/data/layering.py` | `9191cffc20904c68419cc8260b2329528253be4f13797ff620e391b2f237745f` |
| | `src/gcnalns/data/links.py` | `f67b50e53498f95a525ebf7b008c217268c4041342ee41570a8807546261f4c1` |
| | `src/gcnalns/data/real_inputs.py` | `404b72f897c4ef7c9b80b438f084ad97034b23abb5809883be185d88d160f08e` |
| | `src/gcnalns/data/sla.py` | `1778265fabaf58ee9341ead858027fd48636f61c0c82ebb93c09ac39350a4a56` |
| | `src/gcnalns/data/synthetic.py` | `5672a31b3a69f8a7d312151c848188f76138debef40a4218a7863fd8a43d4487` |
| | `src/gcnalns/eval/__init__.py` | `d6ace831bca9191f98e869c2112d598803854c808c3d107ea0d14605fadaf962` |
| | `src/gcnalns/eval/metrics.py` | `a1714cae07960047456e169afc3588dbac74bd638fe0fcbfa94a31000df6c383` |
| | `src/gcnalns/experiments/__init__.py` | `e2682ef29163eea7366b1db2cb326558e0902b764c13067ed55f3eca20c5d95e` |
| | `src/gcnalns/experiments/budget_panel.py` | `c18ee9f45461cb32020bf2e1477d39f4db03cd633ab0163ff1e12ec44e91973a` |
| | `src/gcnalns/experiments/budget_rc.py` | `87ebf3189d5a3476010f56791a2137f0a230334492b1708a4ca45cae95ea70db` |
| | `src/gcnalns/experiments/run_budget_v2.py` | `1305aefedb68e0bee1402b0617790d533891f91eb1bf2b38cc2c43688b769f70` |
| | `src/gcnalns/experiments/run_budget_v2b.py` | `f422bb2dfd82ed2ffbf6a4be5a86454ff526a899bf5aa3031cd43504cc5e6c55` |
| | `src/gcnalns/experiments/run_budget_v2c.py` | `a491a7bb5ddc87df46c24ae2ceaf94a94036d685a9efa9dc5f4acfe837e78736` |
| | `src/gcnalns/reproductions/__init__.py` | `874451f9c76de7f335b944b1867c08a59f80d23d4e2791118deb76ccc57fd36d` |
| | `src/gcnalns/reproductions/_shared.py` | `45ada9a1145a00de23a9139f9ae973d0bb03d171bd8092951c8ca1dbb423de29` |
| | `src/gcnalns/reproductions/ga_placement.py` | `da6b050090b60ed70fb38878bbf59b2b0391680e62b07a6af2c412fb7935e9ea` |
| | `src/gcnalns/reproductions/hfwpf.py` | `02e936365586ae2a6cb5c45c300d0a357757a33f7c34c02d369cedd66997b7b8` |
| | `src/gcnalns/reproductions/ra_moma.py` | `8b45b723ef4daeb1275a8d5202cad0376bbd1a68f76166a455df88efe0ca59ef` |
| | `src/gcnalns/reproductions/ra_moma_exact.py` | `a31053e6a53380f569d1b80f7cf6c861fc7d599d714641a69f2643a77d89d4f0` |
| | `src/gcnalns/reproductions/recr_d.py` | `f478acc859ef4b274b644feb462b17a126936472e63eb2e9b575f1cc6d71a554` |
| | `src/gcnalns/utils/__init__.py` | `f0e8d7f1eb89871e856daf09191d5a7dc2f70589986605dafdfe1b19c8bea517` |
| | `src/gcnalns/utils/io.py` | `d6ed70173a4a54ef60db757b0f5e531f3f04cfc15b9ba280a9186f086b452543` |
| | `src/gcnalns/utils/provenance.py` | `b121f5f7f47364ffef7a48d9941621c65ab11424618a0a427d273b21a8383fc5` |
| | `src/gcnalns/utils/seeding.py` | `a9d4acb9abd4d716d9a68611e37fbbf99efa69e39936d69384c25b1ca033bec4` |
| | `tools/prepare_real.py` | `180c9b116cdb0a24b7aaf771fa2d56bae1d8052903a96e2925beff8bc644f821` |
| 外部摘要：P5 frozen parameter digest (v2 registration) | — | `97df5fd60081b7d0a045f38eaa97288c06ede4314e7d0864b5d13f7c052bca3c` |
| 外部摘要：resource cache digest (manifest value) | — | `992fc50875cfb51dd6c6b87150c3f143beefd5432e39e6c0a053b55cb02ff2f2` |
| 外部摘要：v2c original text | — | `8651c00bc7af7d0a9d41172b44a361a3649482c2772defb62a0dd803a6590273` |
| 外部摘要：draft v2 | — | `fafa8b457ecf8346df391afec761f6739b3b9fb8ce22e6787eb42a77ac8ebea0` |

构建链指纹为 `0ee2b529b2680f3a36ef58a6b3a7a6539fd4b09f23c781050accbd06e342dbcf`，对应 17 个文件，15 个开发实例的逐字节一致性证据见 `results/m4_tests/build_chain/compare.json`。

- 锁表使用 UTF-8 JSON，路径固定为 `results/formal_panel/lock.json`，基础结构同[开发清单](../k2_dev/lock.json)，正式类型为 `kind="formal"`、`schema=1`。identity 含配置 SHA-256、方法指纹和按相对路径标识的只读入口和主测试入口摘要。另设顶层 `ablations`，按[消融登记](../k2_dev/variants.json) 固定 files 和 ablation_diffs，含入口、实现和 `config/frozen/ablations_v12_r3/` 下的 A1–A8 八份配置，逐文件核对。cases 按第 2 节排序，large 接在主面板后，依真实、合成、i、s、ID 排序。按 `run_formal.file_info` 记录输入及其元数据，`cases_sha256=content_hash(cases)`。正式实例路径限定为 `results/formal_panel/instances/<iid>.json`。额外的来源和隔离凭据与清单同提交。
- 执行入口只接受已提交且字节与锁表提交相同的登记清单，拒绝独立实例参数。核对清单、源码、配置、主机、分层、ID、路径和逐例哈希。每条运行从冷 S5 启动，按实例 ID、固定方法顺序与偏移展开后用 `random.Random(2026).shuffle` 混排。每条独立进程，最多 26 条并发。保留完整日志、互斥的完整验证与提前否决计数、独立末验和错误记录。构造结果跨三档复用，配对偏移为 200–202。
- 主测试的主面板为 24 个主表标签、11 个附表标签，每例 21 条独立运行、153 行。large 为 11 个标签，每例 15 条运行、45 行。两部分共 5,805 条、40,365 行。另有消融 6,300 条、18,900 行。总计 12,105 条、59,265 行。第 7 节的崩溃处置按独立运行执行。

## 9　large 探索面板（纳入，仅作描述性报告）

本附表不改变 255 例主面板、H1–H4、判定区间、统计口径和执行顺序。开发侧 [large 试探](../large_probe_dev/BRIEF_ZH.md) 只用于评估开销与可解释性，不进入正式统计。将试探的 6 例及其快照、`data/instances/large` 的 15 例开发池一并列入第 3 节的排除范围。

另设独立 large 附表，真实 15 例、合成 15 例。每个来源按 5 种工作流 × 3 档 SLA 各 1 例。只用第 1 节选定的中负载窗口 [133,159,180]，沿用第 2 节的源码、图序 i、SLA 序号 s、冻结映射、抽样与构建函数。固定 `v=3*i+s`，窗口 `W[1][(i+s)%3]`。每例单独抽 500 台，真实与合成的资源种子分别为 `104000000+v`、`105000000+v`。真实图按 `real_v1.protocol.files.large` 对应的 5 个 DAX，角色 `formalv2large`、rep=s。合成图用 `generate_raw_workflow(工作流,500,106000000+v)`，ID 为 `formalv2large_syn_{工作流}_medium_{SLA}`。两类均套用冻结三档 SLA。开发试探中合成文件的资源和 SLA 与此设计有差异，不把其可行率外推为正式结果。

按第 3 节排重，30 个快照彼此不同，与主面板、全部开发快照均隔离。真实图可能与开发图同源，逐图披露。清单与主面板同时锁定，独立标记来源和用途。不从任何既有测试集提取 large。

搜索法每例 3 次，偏移 200–202。运行 RC-ALNS-B、原参数 RA-MOMA-exact 和九种构造法的 +RA 版本。九种为 HEFT、PEFT、Reactive-Only、Critical-Path Backup、Criticality-Based Hybrid、Reliability-Aware、RECR-D、HFWPF、Full-Proactive，Reactive-Only+RA 只列一次。按第 4 节，构造法每例 1 次，无截断，结果跨档共用并匹配三次搜索。搜索在同一轨迹取 c=0.1、0.5、2.0，沿用第 4–5 节其余计时、并发和末验规则及第 7 节异常处置。

逐来源、工作流和 SLA 报告可行次数、实际 CPU 与墙钟、迭代数或代数、初始种群完成情况、完整验证次数、提前否决次数、验证耗时和场景数。RA-MOMA-exact 在截止前若尚无评估完毕的个体，记录为空前缀、无部署、不可行，初始种群未完成，继续原轨迹。按第 4 节另报各档代数中位数和首代未完成次数。共同可行时描述成本差并给出配对数。**不并入主面板，不参与 H1–H4 判定，不另立检验或优效结论。**

真实 large 保留约 1,000 任务的原始 DAX，合成 large 固定 500 任务。第 11 节按构造一次估算开销。large 另做 A1、A6 两项描述性消融，见第 12 节。


## 10　开发证据与披露

以下来自 [G 开发重跑](../v11_search_dev/BRIEF_ZH.md)，偏移 300–302，240 例、2,160 次运行。v1 的 v2b 真实 small 使用 0–2、合成 medium 使用 100–102，构造法一次复用。v2c 与 G 同为 300–302。版本间偏移并非全部相同，跨版本只作描述。下表按 G 的三次开发重复列可行率（%），构造结果不形成额外独立实例。

|来源|方法|分母/档|0.1|0.5|2.0|
|---|---|---:|---:|---:|---:|
|真实 small|RC-ALNS-B|405|81.98|86.17|88.89|
|真实 small|RA-MOMA-exact|405|49.14|81.23|90.62|
|真实 small|Reactive-Only+RA|405|65.93|65.93|65.93|
|真实 medium|RC-ALNS-B|135|71.11|76.30|79.26|
|真实 medium|RA-MOMA-exact|135|46.67|55.56|73.33|
|真实 medium|Reactive-Only+RA|135|60.00|60.00|60.00|
|合成 medium|RC-ALNS-B|180|92.22|96.67|97.22|
|合成 medium|RA-MOMA-exact|180|50.00|63.89|83.33|
|合成 medium|Reactive-Only+RA|180|81.67|81.67|81.67|
|合并|RC-ALNS-B|720|82.50|86.94|89.17|
|合并|RA-MOMA-exact|720|48.89|72.08|85.56|
|合并|Reactive-Only+RA|720|68.75|68.75|68.75|

**各判定量的开发估计与双侧 95% 区间。** 可行率差以百分点计，成本差以 % 计，方向均为 RC 减对照。G 的真实 small 有 45 簇，真实 medium 有 32 簇（1 个三例簇、11 个两例簇、20 个单例簇），加合成 60 簇共 137 簇。保留原部分簇。两种口径均为 20,000 次、种子 2026。H1 合并成本覆盖 165 例、493 对重复。

|来源|抽样单位（个数）|H1 可行差 2.0|H1 成本差 2.0|H2(a) 可行差 2.0|H2(a) 可行差 0.5|
|---|---|---:|---:|---:|---:|
|真实 small|实例 135|+22.96 [16.30, 29.88]|-13.13 [-15.17, -11.24]|-1.73 [-5.19, 1.73]|+4.94 [0.99, 9.38]|
|真实 small|组合 45|+22.96 [15.80, 30.62]|-13.13 [-15.95, -10.65]|-1.73 [-4.94, 1.48]|+4.94 [0.49, 9.88]|
|合成 medium|实例 60|+15.56 [7.22, 25.00]|-16.26 [-18.50, -14.33]|+13.89 [6.67, 21.67]|+32.78 [21.67, 43.89]|
|合成 medium|组合 60|+15.56 [7.22, 25.00]|-16.26 [-18.50, -14.33]|+13.89 [6.67, 21.67]|+32.78 [21.67, 43.89]|
|真实 medium|实例 45|+19.26 [7.41, 31.85]|-9.84 [-12.53, -7.30]|+5.93 [0.00, 13.33]|+20.74 [11.11, 31.85]|
|真实 medium|组合 32|+19.26 [7.14, 32.61]|-9.84 [-12.87, -7.18]|+5.93 [0.00, 13.18]|+20.74 [10.42, 32.62]|
|合并|实例 240|+20.42 [15.42, 25.56]|-13.52 [-14.87, -12.19]|+3.61 [0.56, 6.81]|+14.86 [10.56, 19.44]|
|合并|组合 137|+20.42 [15.19, 25.82]|-13.52 [-15.27, -11.88]|+3.61 [0.69, 6.89]|+14.86 [10.34, 19.91]|

**与 RA-MOMA-exact 共同可行时的成本差。** 同一实例、同偏移配对，先在每例内平均相对差，再按有共同可行对的实例等权平均。[逐组计算](exact_cost.csv) 仅作描述，不设成本假设。真实 small 在 c=2.0 下 RA-MOMA-exact 的代数中位数为 **60**，已达原代数上限。合并结果不能代替来源差异。

|来源|c|实例数|配对数|相对差|
|---|---:|---:|---:|---:|
|真实 small|0.5|111|319|+0.42%|
|真实 medium|0.5|28|75|-8.16%|
|合成 medium|0.5|42|115|-12.81%|
|合并|0.5|181|509|-3.97%|
|真实 small|2.0|120|347|+1.42%|
|真实 medium|2.0|33|98|-5.57%|
|合成 medium|2.0|54|150|-12.17%|
|合并|2.0|207|595|-3.24%|


### v1.2 的开发证据（任务 K3、M）

任务 M 开发证据（240 例，偏移 500–502，不限轮数，开发数据，不参与判定）：

- v1.2b 对 v1.1：可行率差 c=0.1/0.5/2.0 分别为 −0.83 [−1.70, 0.00]、−0.56 [−1.69, +0.30]、−0.14 [−1.11, +0.86] pp；c=2.0 共同可行成本差 −1.138% [−1.651, −0.677]。
- v1.2b 对 A7：可行率差 +11.39 [8.27, 14.44]、+10.83 [7.27, 14.45]、+11.94 [8.33, 15.66] pp；c=2.0 成本差 +0.269% [0.030, 0.547]。

以上均为开发数据，不参与任何正式判定。

### 局限性与历史使用

1. 据既有使用记录，GCN 阶段 P7-v3 主实验已评估原 P5 测试集的中负载窗口 147、171、184。低、高负载未发现评估记录也不再使用。原协议九窗全部弃用，正式测试只在未用于实例评估的新时间窗重新构建。
2. unused 小时的机器小时曾参与 preview 阶段全量汇总统计。这里的留出按新资源时间窗和实例定义，不能解释为对原始轨迹毫无接触。三档各只有三个小时，组合间也可能共享时间窗。
3. 真实 DAX 每种工作流每个规模仅有一个文件。检验范围限于新资源与负载条件下的表现，不能据此推断对新工作流结构的泛化能力。

#### large 的开发覆盖与解释边界

large 附表提供的描述性数据不足以确证对 500–1,000 任务工作流的适用性。[F 的 v1.2 开发试探](../verify_v11_dev/BRIEF_ZH.md) 每来源、每档 SLA 仅 1 例，工作流与 SLA 绑定。三方法在运行中完成全场景遍历的验证调用，真实 457 次、中位 14.359 CPU 秒，合成 980 次、中位 3.375 秒（含跨界调用，不含 E1、缓存命中和独立末验）。RC 在六例的验证 CPU 合计为 1,221.27 秒，约占运行 CPU 的 13.55%。[下表数据](large_dev.csv) 中可行数分母均为 3，代数 −1 表示初始种群尚未完成。

|来源|c|RC-ALNS-B|RA-MOMA-exact|Reactive-Only+RA|完成初始化|三例代数（排序）|
|---|---:|---:|---:|---:|---:|---|
|真实 large|0.1|1|1|2|0|[-1, -1, -1]|
|真实 large|0.5|1|1|2|0|[-1, -1, -1]|
|真实 large|2.0|1|1|2|3|[0, 1, 1]|
|合成 large|0.1|1|1|2|0|[-1, -1, -1]|
|合成 large|0.5|2|1|2|1|[-1, -1, 0]|
|合成 large|2.0|2|1|2|3|[2, 2, 3]|

最高档可行数依次为 3/6、2/6、4/6。RA-MOMA-exact 均完成初始化，仅完成 0–3 代。六例不能证明 large 上的可行率、费用优势或规模泛化能力。



## 11　开发计时与正式测试开销估算

第 4 步 r3 不限轮数空跑的实测 CPU 用于估算。主测试开发空跑 345 个作业、36,395.3125 CPU 秒，消融开发空跑 372 个作业、66,409.359375 CPU 秒，均为 26 进程。按正式运行数线性外推，并按 26 进程换算墙钟，结果如下。该估算不含输入组装、压缩写盘和离线分析。

|范围|开发作业|实测 CPU 秒|正式运行数|估计 CPU 小时|估计墙钟小时|
|---|---:|---:|---:|---:|---:|
|主测试合计|345|36,395.3125|5,805|170.1085|8.1783|
|消融合计|372|66,409.359375|6,300|312.4096|15.0197|
|总计|717|102,804.671875|12,105|482.5181|23.1980|

消融正式运行数为主面板 6,120 加 large 180，正式总行数为 59,265。实际开发 runner 的 345 和 372 个调度作业分别对应 2,385 和 1,116 行，作为实测样本记录，正式面板计数按第 12 节设计口径登记。

## 12　消融实验

以 RC-ALNS-B 冻结 v1.2 为共同基准。每份配置从 `config/frozen/rc_alns_v12_r3.yaml` 独立产生，差异键以运行时实际差异为准。A7、A8 的实际轮次策略由 `v12.round_mode` 决定，`alternating` 只表示调度器开关，不能替代 `round_mode`。

| 变体 | 定义 | 相对 v1.2 的差异键 | 用途 |
|---|---|---|---|
| A1 | 无验证在环 | `alns.verification_in_loop=false` | H3 对照 |
| A2 | 无 R1 | `alns.r1=false` | 描述 |
| A3 | 无恢复惩罚 | `alns.recovery_penalty_weight=0` | 描述 |
| A4 | 无恢复专用算子（删去 high_risk、over_backup、min_recdelay、active_enhance、passive_downgrade） | `alns.recovery_operators=false` | 描述 |
| A5 | 无独立重启，只跑第 1 轮 | `v12.max_rounds=1` | 描述 |
| A6 | 慢验证实现，关闭 E1 | `verifier_impl=v1`、`verifier_e1=false` | 描述 |
| A7 | 所有轮只允许被动 | `v12.round_mode=passive` | H4 对照 |
| A8 | 所有轮混合（无交替） | `v12.round_mode=hybrid` | 描述 |

### 12.1 唯一变动

- **A1 无验证在环**，`alns.verification_in_loop=false`。初始化、一般候选和轮内停滞扰动均按原快速评估决定轮内最优解。估计可行要求截止违约不超过 1e−9、估计恢复不超过 R_eff + 1e−9 且满足保护策略。初始化成本门槛为正无穷，此后快速未惩罚总成本（不含精确恢复费）须低于当前估计最佳值减 1e−9。沿用原阶段切换和扰动规则，依据改为估计可行最优解。搜索中不查精确缓存、不用 E1、不生成确认事件。

  每轮自然结束且有估计可行最优解 时只对它发一次完整验证请求，禁用 E1，允许复用完整缓存，部分否决必须重算。没有估计可行者或验证未通过，该轮无可行解，不回溯。通过先记精确事件，再按原 R1 试删，R1 中 E1、精确缓存及计时边界不变。各轮仍共享该次运行的缓存和违规池。截止不触发提前收轮，不预留验证时间。只返回截止前已完成确认的最低精确总成本可行解，同价取最早，否则不可行。保留初始精验会引入精确信息，截止强制验证会改变轨迹或预算，强制绕过完整缓存会额外改变缓存策略，均不采用。

- **A2 无 R1**，`alns.r1=false`。只跳过末尾副本试删，其余规则按表中定义。
- **A3 无恢复惩罚**，`alns.recovery_penalty_weight=0`。按表中定义关闭恢复惩罚，其余规则不变。
- **A4 无恢复专用算子**，`alns.recovery_operators=false`。从轮盘中删除按故障风险和关键度选取的 high_risk、低关键度主动任务优先的 over_backup，以及 min_recdelay、active_enhance、passive_downgrade。保留 random、criticality、congested 和 insert、min_cost，顺序、初始等权和自适应规则不变。破坏只清除待重放任务，通用修复仍在共享核心中选主节点、按风险与预算选模式、在异域重选副本。保留多项插入分中的恢复项。只检验专用算子集合的贡献，[逐项作用](../k_dev/DESIGN_ZH.md) 另列。

- **A5 无独立重启，只跑第 1 轮**，`v12.max_rounds=1`。其余规则按表中定义。
- **A6 慢验证实现**，`verifier_impl=v1`、`verifier_e1=false`，搜索与 R1 走旧验证器，关闭 S1–S3 与 E1。S4–S6 已全局生效、无法关闭。该比较不代表恢复整个历史运行环境。

- **A7 所有轮只允许被动**，`v12.round_mode=passive`。实际轮次策略由 `round_mode` 决定，所有轮均采用被动容错。
- **A8 所有轮混合（无交替）**，`v12.round_mode=hybrid`。实际轮次策略由 `round_mode` 决定，所有轮均采用混合策略。

### 12.2 范围与检验

主面板运行数为 255×8×3 = 6,120 条、18,360 行。large 只跑 A1、A6，为 30×2×3 = 180 条、540 行。合计 6,300 条、18,900 行。每例三次，偏移 200–202，三档预算共用同一轨迹。large 仅作描述，不计算区间。所有运行沿用第 7 节的崩溃、禁止重跑、禁止换种子和禁止剔除规则。

A7 仅运行主面板 255 例 × 3 次，偏移 200–202，三档共用轨迹。与 A1–A8 采用相同的配对和区间口径，A7 是 H4 的对照。每项与主测试留存的 RC-ALNS-B 按同实例同偏移配对，三档均报可行率差（百分点）与共同可行相对成本差（%），方向均为 RC-ALNS-B 减变体，成本以变体为分母。按第 6 节先实例内平均再实例等权，报告配对数、实例数及有效重抽数。主面板全体 125 个基础组合整簇有放回重采样 20,000 次、种子 2026，双侧 95% 分位区间，另报双侧 97.5% 和按 255 个实例重抽的 95%、97.5% 敏感性区间。抽样顺序、加权、分位数与空分母按第 6 节。

## 13　记录字段与次要描述性分析

### 13.1　逐档留存

保留原字段、输入与版本、运行身份、偏移、预算、终止与跨界状态、日志和失败标识。按运行和档位索引压缩日志，保留无部署行。只在调用边界读取返回值或对已返回的候选独立完整验证，不改决策或随机流。

1. 有部署时，`solution` 为规范内容摘要，`deployment_id` 定位逐运行 gzip 内的完整有序部署。保存任务放置顺序、每任务主节点（首位）、其余副本和次序、主动/被动模式及节点执行队列。相同规范摘要而字典顺序不同时另存，离线重建保留顺序。
2. 共享完整末验独立给出可行性、总成本、C0、D、R_max、R_eff、恢复余量 R_eff − R_max、最坏类型及场景标签（并列取完整标签字典序最小）、task/node/link 各自场景数和最大 R^ω（空类缺失），主副本计算、额外副本计算、通信、预留、恢复费用，主动及被动任务数、副本总数与额外副本数。无部署时解相关量缺失。
3. 搜索逐档保留首次可行候选出现、实际精确确认的 CPU 秒及全部严格降价事件（没有则时间为空、事件为空列）。RC 和变体用跨轮确认事件，RA-MOMA-exact 用已完成精确评估的可行个体，按含恢复费总成本记录，含尚未完成选择的子代仅用于诊断。原选择器、代数与可返回前缀均不变。Standard-GA 和 RA-MOMA 在搜索后完整复核历代变化的优胜者，分别记当时的搜索 CPU 和实际确认 CPU，后者可超预算。+RA、+RA+R1 继承原搜索轨迹，修补不回填曲线。诊断最优值不替换实际返回解。
4. 运行日志逐次记录验证 CPU、是否提前否决、完整场景数。各档报告完整验证次数、总 CPU、总场景数，提前否决次数和 CPU 另列。RC 系列和精确进化法取截止内完成的前缀，修补行含对应修补调用，R1 行再含试删，复用档位不得重复累加。缓存命中、跨界、搜索后候选诊断与独立末验分开核算。保留末验 CPU、墙钟、其中验证 CPU 和场景数。A1 另存每轮估计更新、自然终止、搜索期、轮末与 R1 请求和实际调用。CPU 量化为零仍保留。
5. RC-ALNS-B 与 A1–A8 每档跨轮累计 R1 已完成试删次数 `r1_calls`、实际删除的副本数 `r1_removed` 及进程 CPU 秒 `r1_cpu`。每次试删按评估正常返回时刻归档，以冻结 R1 计数器的实际删除增量归属该次试删。命中缓存仍计试删，入口复核不计试删，截断异常中断的试删不计完成。CPU 取各次 R1 后处理区间与预算前缀的交集长度之和，含入口检查、复核和跨界前的已耗时间，属于原预算 CPU，不重复相加。无活动记零。

6. RC-ALNS-B 与 A1–A8 每条运行记录 `method_version`、每轮 mode、返回解来源轮号及其模式、每轮最好已验证成本、`over_backup` 排除次数、轮数和预算利用率（搜索 CPU / 预算）。每个工作进程结束前断言 `torch`、`torch_geometric` 和 `gcnalns.gcn` 不在 `sys.modules` 中，并记录断言结果。

### 13.2　锁表时实现的 scripts/analyze_formal.py 规格

下列 S1–S10 全部只作描述，不设假设，不改变 H1–H4。下文 S 编号指分析项目。主面板与 large 单独呈现，标明分母、缺失数和适用方法。按档分表，构造法每例一次，搜索保留三次。无部署不编造风险、结构或故障。例外明细带实例、方法、偏移和档位。

- **S1 首次可行时间。** 按规模及真实/合成来源，绘制各搜索方法已发现且经确认可行的运行比例随进程 CPU 秒/任务数的阶梯曲线，分母含未发现及失败。按候选出现和实际确认两种时间分别绘制，后验确认不得声称搜索时已知。c=0.1、0.5、2.0 报告达到 50% 的最早时刻（未达到注明）和截止内成功者时间中位数。
- **S2 随时成本。** 同来源规模按方法逐一匹配 RC，在 0 至 2.0 每 0.01 CPU 秒/任务取此前经完整确认的最低成本，以候选出现时刻定位。每时点仅用双方已有可行候选的同实例同偏移对，以对应 RC 在 c=2.0 的成本归一化，实例内再实例间平均，画曲线并报动态配对数和实例数。无共同支持则留空。
- **S3 解的结构。** 按方法、来源规模、SLA 报告有部署解的 C0/D、R_max/R_eff、恢复余量、主动任务数（按 SLA 分列分布）、主动占比、总及额外副本数和五项成本的中位数、Q1、Q3。分位数线性插值。R_eff≤0 不作比值，单列缺失数，仍计超限。
- **S4 最坏场景。** 对所有返回部署（含不可行），按方法、规模、SLA 报告 task/node/link 最坏类型计数及比例，单列节点故障占比。
- **S5 引理 1。** 对每个返回部署全部链路场景沿用 [scale_diag_dev](../scale_diag_dev/links_offline.py) 的 Replay.arrivals。取故障键指定的消费者副本，重传到达为有效发送端完成时刻与故障时刻的较大者加链路恢复等待及通信时延，减基准各生产者副本中最早到达时刻，负值截零得 δ。不含队列等待。报告场景数、R^ω > δ + 1e−9 的次数、最大正超出量 max(0, R^ω − δ)，同时保留多副本场景。
- **S6 命题 2。** 逐实例令 p_i 为所有节点上 min_k p_ik，忽略通信。拓扑正向取 EFT_i^LB = p_i + max 前驱 EFT^LB，反向取 tail_i^LB = max 后继 j 的 (p_j + tail_j^LB)，空集最大值为零。取严格满足 EFT_i^LB + δ_det + δ_replan + p_i + tail_i^LB > D 的任务。对每个可行返回解核对全部这些任务是否主动，逐例列出例外任务 ID，空集另记。
- **S7 原版恢复。** 十一种未经修补的原版基线分别报告 R_max/R_eff、C0/D 分布（同 S3）与 R_max > R_eff + 1e−9 的比例。
- **S8 胜平负与排名。** 主面板 c=2.0 的 35 标签逐实例比较，先按可行率降序，再按可行重复平均成本升序。双方均无可行解则平，同分取平均名次。报告每个标签相对 RC-ALNS-B 的胜、平、负实例数及实例等权平均排名。
- **S9 验证代价。** 主面板和 large 分来源报告 RC-ALNS-B 每次完整验证的进程 CPU 和场景数随实际任务数的散点图、中位数与四分位数。每次实调用只计一次，含跨界完成调用，排除命中、提前否决及独立末验。

- **S10 混合决策与轮次。** H4 与 A8 的配对结果（可行率差、共同可行成本差，三档）；按方法、来源规模和 SLA 报告 RC 的轮数分布、预算利用率、返回解来自被动轮的比例，以及 `over_backup` 排除次数。

[开发原型](../k_dev/prototype.py) 与[离线复验](../k_dev/audit.py) 只验证产出流程。正式实现与摘要在锁表时固定。

## 附录：版本沿革

- v3.1 → v3.2：恢复 Full-Proactive，扩展消融和 H3。
- v3.2 → v3.3：加入 A7、R1 记录和按 SLA 的描述分析。
- v3.3 → v3.4：切换 v1.2，加入交替轮、空转修复、H4 和 A8。
- v3.4 → v3.4.1/3.4.2：修复登记和开发证据披露。旧冻结作废的原因是回归 harness 硬编码 `empty_fix=False`，一致性检查只比较规范化配置。
- K2 → K3 → M → M2 → M3 → M4：K2 固定 v1.1 轨迹，K3 发现主动备份停滞和空移除，M 在开发阶段按“预先约定”规则选择 v1.2b，M2 发现登记与代码漂移，M3 完成代码对齐和替代核验，M4 取消错误的 r2 四轮上限并完成 r3 证据。
- v1.2 采纳规则是开发阶段“预先约定”，不是预注册。
- r1 冻结作废的准确原因是回归 harness 硬编码 `empty_fix=False`，一致性检查只比较规范化配置。
- r2 冻结作废的准确原因是 `max_rounds` 被误写为 4。
- `54d3041a` 属于未合并、未推送的开发分支提交，未进入 main。
- “v1.1 harness 缺失”属误判。已按 `results/k2_dev/frozen.py`、`results/k_dev/frozen.py`、`results/v11_search_dev/regression.py`、`results/verify_v11_dev/` 和 `results/scale_diag_dev/` 的已入库模块更正。
- 依赖版本为 Python 3.12.4、numpy 1.26.4、PyYAML 6.0.1、pandas 2.2.2、scipy 1.13.1、torch 2.5.1+cu121。
