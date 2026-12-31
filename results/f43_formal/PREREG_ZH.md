## 二、预注册正文
GPT 将本节原文存为 `results/f43_formal/PREREG_ZH.md`。登记后不改正文，只能另写偏离记录。

### 1. 测试面板
**来源：** WfCommons/WfInstances，提交 `9a553f86520289f865b9d35fc64d497a414524c6`。

**选图规则，只看结构和元数据：**
1. 任务数 20–250，（任务数，边数）与本项目用过的 WfInstances 图都不同。
2. 任务运行时间中位数 ≥ 1 秒，零运行时间的任务 ≤ 5%。
3. 最长任务不超过总运行时间的一半。
4. 文件大小齐全，没有来自非父任务的输入，可以解析。
5. 按（任务数，边数）去重，每个家族按大小等间隔取至多 3 个。

共 22 个图、13 个家族。按规则 2 排除 montage、seismology 和多个 nf-core 流程，按规则 3 排除 varlociraptor、PyPSA-Eur 37 和 RASflow 31。规则在看过图的结构之后写定，没有在这些图上运行任何方法。

|w|家族|任务，边|文件|SHA-256|
|---:|---|---|---|---|
|0|1000Genome|26, 68|streamflow/1000genome-streamflow-001.json|df7c13ff0ffadb3e0c97bf94fbd0292720754bc40f5aac3c4bb7eb830f946649|
|0|1000Genome|156, 228|pegasus/1000genome/1000genome-chameleon-6ch-100k-001.json|8d18873c74fa5edd5658c8b266ef7a83f5018613458ba5167452b083218f3f05|
|0|1000Genome|208, 304|pegasus/1000genome/1000genome-chameleon-8ch-100k-001.json|6b62bf9b7a773988e31dadd6f39f389f62b0abedfaa46eec889f6992c0314f2f|
|1|PyPSA-Eur|70, 192|snakemake/PyPSA-Eur/pypsa-eur-d07-h01-c005-n004.json|75d6bd29c210f6dfe3f8dc5c4f621922f474418af91c003627a16078dfb1797f|
|1|PyPSA-Eur|158, 488|snakemake/PyPSA-Eur/pypsa-eur-d31-h01-c005-n012.json|42eaea1d5b0fefab4b784c372b4d0b591604ccc8b9408aaa14cf40c0b991daf0|
|1|PyPSA-Eur|235, 747|snakemake/PyPSA-Eur/pypsa-eur-d07-h24-c005-n019.json|16f0caef3d1dd95a0018946526a294a3950891a4eff8ea31f22d698d940decda|
|2|RASflow|201, 298|snakemake/RASflow/RASflow-snakemake-n201.json|43626c9119cf184d0417eec8442d58c06f415ceac788c4764d3e4153ab04bbb6|
|3|BLAST|43, 120|makeflow/blast/blast-chameleon-small-001.json|e755038055c80bf8a391b3fe82a7b235850640ef52a3727078dde92bf30a06ed|
|3|BLAST|103, 300|makeflow/blast/blast-chameleon-large-001.json|5cf9d17c95ff6b6f8e3bba5d368b9d82d299062eddac13e7a7162527a5caff6c|
|4|BWA|104, 400|makeflow/bwa/bwa-chameleon-small-001.json|4e22b647c99bd7f081004f86b821524d4d26a47c59ee10b4bc6e280ec3d528d4|
|5|Cycles|134, 194|pegasus/cycles/cycles-chameleon-1l-2c-9p-001.json|821efe0ebde60334df09d5d5d43fa0dcd4ccaed2c33e59e585305b34bf21ee3c|
|6|Epigenomics（真实轨迹）|73, 88|pegasus/epigenomics/epigenomics-chameleon-hep-1seq-50k-001.json|7b2d8d332d271d2edfc983a027bc155615227fbb2affeb446fab36a58dba6822|
|6|Epigenomics（真实轨迹）|125, 153|pegasus/epigenomics/epigenomics-chameleon-ilmn-1seq-100k-001.json|b27dbb5bcec8a881695153d6ef93dbc7663369e7c527d412819b2ed12a0cd5b9|
|6|Epigenomics（真实轨迹）|241, 298|pegasus/epigenomics/epigenomics-chameleon-ilmn-1seq-50k-001.json|48da31153ae612020d64ba0bc9a91d130758d016a1e051762a6743fba8c1df73|
|7|nf-core airrflow|212, 327|nextflow/legacy/airrflow-dirt02-001.json|24681aba76d3eb37ed69de7d66d066ff11c24ac30c6c626c3b9dc052ac53e940|
|8|nf-core mag|157, 282|nextflow/legacy/mag-dirt02-001.json|29402b6f5dd63ac0961c4a10904a066fa300bc5e593cb7cde65603abbc3d62c8|
|9|nf-core rnaseq|101, 238|nextflow/ro-crate/rnaseq-gse110004-disco-001.json|e96fed56392afc9d3134e37915cade5ca362fefc63ae0775c42745c7df9da308|
|10|nf-core sarek|164, 499|nextflow/ro-crate/sarek_somatic/sarek_somatic_w1_t01.json|5a7e36dbb249a7b66eabc0e11333807f22beeb16e9e07d6b71289ec445be72e0|
|11|RNASeqStar|47, 105|snakemake/rna-seq-star-deseq2/rna-seq-star-deseq2_4sample_notrim_pca_1contrast_default.json|a370272bcb9d13b8a0ec67bbe5e6887072d43509f7a6e8e504842a5dd874fdf6|
|11|RNASeqStar|91, 205|snakemake/rna-seq-star-deseq2/rna-seq-star-deseq2_8sample_trim_pca_1contrast_default.json|f726ac8d0ce670119a5a5de0f9a960c3f435ab154d19e8e5ace37f044e172417|
|11|RNASeqStar|173, 400|snakemake/rna-seq-star-deseq2/rna-seq-star-deseq2_16sample_trim_pca_2contrast_additive.json|5c31dca6b7b687900f0f656f6c958fd8890f01fb23da9b11fd871723e66949de|
|12|SRASearch|22, 30|pegasus/srasearch/srasearch-chameleon-10a-001.json|3c6b71c7ffb24ed4a49f33387b115232a674790722e54ef64f154b452643e65e|

**资源：** Alibaba 2018 机器快照，用从未用过的小时，与所有已用小时至少相差 2 小时。每档从候选中取首、中、末：低负载 2、47、121；中负载 13、76、161；高负载 29、99、154。第 w 个家族的第 g 个图（均从 0 起）取该档第 (w+g) mod 3 个小时。任务少于 75 个配 50 节点，否则 150 节点。抽样种子为 121000000 起逐个加 1。

**规模：** 22 图 × 3 负载 = 66 个基础组合，每个配三档 SLA，共 198 例、25,596 个任务。SLA 系数沿用 tight 1.75/0.35、medium 2.0/0.60、loose 3.0/1.50，不重新校准。

### 2. 模型
F4.3，`load_f43_config()`。文件按真实文件表换算：
- 依赖数据量 = 父任务写出且子任务读取的文件之和，纯控制依赖为 0。
- `output_mb` = 该任务写出的全部文件之和。
- 外部输入 = 没有任何任务写出的输入文件，放在云层，逐文件记录，中断时只重读中断的文件。
- 零运行时间按现有转换器的规则替换并记录（只有 mag 的 5 个任务）。

### 3. 方法
每任务 2 个进程 CPU 秒。随机方法用种子 2101、2102、2103，确定性方法各跑一次。

|方法|设置|
|---|---|
|**V3.3**|冻结版 `RCALNSV33`，默认参数|
|RA-MOMA-F150|原始与 +R1（前 90% 搜索，后 10% 裁剪）|
|RA-MOMA-F50|同上，补充|
|Longest-First-Search+R1|仓库现有版本|
|BA-HEFT、BA-HEFT+R1、BA-HEFT 三选一、Longest-First+R1、HEFT 单副本|确定性|

**消融，与主对比同批混跑，种子相同：**

|编号|改动|
|---|---|
|A1 分开决策|`joint=False`，`scarcity_probability=0`，`chain_probability=0`|
|A2 无定向移动|`scarcity_probability=0`，`chain_probability=0`|
|A3 无成组移动|`group_probability=0`|
|A4 无违规反馈|`feedback=False`|
|A5 不返回最好解|V3.2，即 `enabled=False`|

### 4. 指标
- **达标率差：** 实例内对种子平均，再对实例等权平均，单位为百分点。
- **费用差：** 只用双方都达标的配对。随机方法之间按相同种子配对，对确定性方法则与其唯一结果配对。先在实例内平均费用，再算相对差，再对实例等权平均，单位为 %。负数表示 V3.3 更便宜。
- **每例最便宜的基线：** 第 3 节全部非消融基线中，该例达标种子平均费用最低的一个。

### 5. 假设
区间为按图整簇重抽样的 95% 百分位区间，22 簇，20,000 次，随机种子 2026。

|假设|对照|通过条件|
|---|---|---|
|H1|BA-HEFT 三选一|费用差区间上限 < −3%|
|H2|RA-MOMA-F150+R1|达标率差区间下限 > −2 个百分点，且费用差区间上限 < 0|
|H3|Longest-First-Search+R1|同 H2|
|H4|每例最便宜的基线|费用差区间上限 < 0|
|H5|A1 分开决策|A1 比 V3.3 贵，费用差区间不含 0，且 A1 的达标率差区间上限 < 2 个百分点|

- H1 用 3% 门槛，因为 V3.3 的第 0 轮包含三选一的全部候选，“大于 0”没有意义。
- **主结论“V3.3 更便宜且不牺牲达标率”要求 H1、H2、H3 全部通过。** 三条都必须通过，所以不做多重校正。H4、H5 单独判定、单独报告。
- A2–A5 各报 98.75% 区间。区间含 0 的组件不得写成有贡献。

### 6. 只作描述的分析
1. 按家族重抽样（13 簇）重算 H1–H5。结论若与按图不同，正文必须写明，摘要不引用该条。
2. 按规模、负载、SLA、家族分层。单列以往完全没用过的家族：BLAST、BWA 和四个 nf-core 流程，共 7 个图、63 例。
3. 每任务 0.1、0.25、0.5、1、2 CPU 秒时的达标率和费用，取自同一条轨迹。
4. 各方法的实际 CPU 时间、迭代或代数、备份数、工期与期限之比、最坏故障类型。
5. 没有任何方法解出的实例，以及能用下界证明无解的实例，单独列出，不从面板删除。
6. 逐例最差结果，包括 V3.3 比最便宜基线贵的全部实例。

### 7. 执行规则
- 全部作业用 `random.Random(20270101)` 打乱，同一台机器，单线程，最多 29 个并行进程。
- 进程崩溃原样重跑一次，再崩溃记为不达标。断电或重启时保留已完成的作业，只补缺失的，写入偏离记录。
- 运行期间只看进度和崩溃，不看费用和达标率。
- 看到结果后不改方法、参数、面板和分析规则。所有最终方案离线慢速复核。

### 8. 事先披露的局限
1. 部分家族的其他图在旧模型的测试中出现过，本次的图都是新的。
2. V3.3 在五个 DAX 家族上开发，其中有合成的 Epigenomics。
3. 有些图的读取时间远大于计算时间，如 BLAST 43 每个任务读约 5 GB、只算约 10 秒，可能几乎所有任务都要备份。仍保留。
4. CPU 和内存需求、价格是设定值，不是实测。
5. 只考虑单点故障，执行时间已知，全部为仿真。
6. 机器快照来自同一份轨迹的不同小时。
