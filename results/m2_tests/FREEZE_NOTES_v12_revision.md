# 冻结作废说明修订记录

本文件补充而不改写已提交的 `config/frozen/FREEZE_NOTES_v12.md`。复核结论如下。

- 旧冻结 YAML 与 `config/dev/rc_alns_v12b.yaml` 的原始字节差异只有注释行。
- 确定性不一致来自 `results/v12_dev/regression.py::_start` 对 `v12._Start` 硬编码传入 `empty_fix=False`。
- 旧 M2 检查比较规范化配置内容，没有比较调度器初始化后的运行时对象，也没有行为比对。
- 旧冻结及旧 A1–A8 保留为历史文件并停止使用。新运行必须使用 r2 冻结和显式运行时断言。
