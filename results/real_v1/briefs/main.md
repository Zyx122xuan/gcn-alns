# 小中规模主对比简报

阶段实测 2.589 小时，并发上限 14。剩余预算约 1854.8 进程小时，理想并发折合 132.5 小时。大规模暂按 P5 的中间估计，待三例探针后更新。

非 GCN 共 3000 条，切换保留 1307 条。基线续跑 3.534 小时，与第二、三轮教师、训练和验证部分并行。新模型独立运行 750 条，按相同测试实例哈希合并。

| tag | scale | algorithm | feasible | runtime | verify_time | avg_queue_wait | active_backup_ratio |
|---|---|---|---|---|---|---|---|
| main_medium | medium | ALNS | 0.71667 | 367.26573 | 0.83758 | 165.86788 | 0.01281 |
| main_medium | medium | Critical-Path Backup | 0.3 | 0.20495 | 0.87546 | 0.29063 | 0.27225 |
| main_medium | medium | Criticality-Based Hybrid | 0.3 | 0.20384 | 0.87402 | 8.42669 | 0.29979 |
| main_medium | medium | Full-Proactive | 0.3 | 0.21156 | 0.97509 | 166.81011 | 1.0 |
| main_medium | medium | GA-Placement | 0.19667 | 21.68473 | 1.09335 | 95.15567 | 0.52982 |
| main_medium | medium | GCN-ALNS | 0.69 | 346.84952 | 0.85412 | 179.71446 | 0.03168 |
| main_medium | medium | HEFT | 0.46667 | 0.21579 | 0.81487 | 0.12629 | 0.0 |
| main_medium | medium | HFWPF | 0.36667 | 0.21491 | 0.9294 | 6.4527 | 0.35616 |
| main_medium | medium | No-FT | 0.46667 | 0.19262 | 0.80579 | 0.12629 | 0.0 |
| main_medium | medium | PEFT | 0.26667 | 1.87493 | 0.77722 | 362.45763 | 0.0 |
| main_medium | medium | RA-MOMA | 0.04 | 18.21643 | 0.80645 | 195.98988 | 0.05789 |
| main_medium | medium | RECR-D | 0.06667 | 0.12358 | 0.649 | 267.56227 | 0.05729 |
| main_medium | medium | Reactive-Only | 0.4 | 0.20296 | 0.80633 | 0.26487 | 0.0 |
| main_medium | medium | Reliability-Aware | 0.4 | 0.19097 | 0.78253 | 0.4058 | 0.0 |
| main_small | small | ALNS | 0.68889 | 60.24131 | 0.1192 | 189.39963 | 0.03414 |
| main_small | small | Critical-Path Backup | 0.37778 | 0.0328 | 0.12667 | 7.30245 | 0.33609 |
| main_small | small | Criticality-Based Hybrid | 0.4 | 0.03363 | 0.12606 | 27.34945 | 0.30164 |
| main_small | small | Full-Proactive | 0.2 | 0.03468 | 0.15147 | 88.75379 | 1.0 |
| main_small | small | GA-Placement | 0.37778 | 4.84076 | 0.13021 | 55.89991 | 0.22005 |
| main_small | small | GCN-ALNS | 0.60667 | 53.21449 | 0.11821 | 212.11473 | 0.03029 |
| main_small | small | HEFT | 0.37778 | 0.0353 | 0.11749 | 0.14979 | 0.0 |
| main_small | small | HFWPF | 0.4 | 0.03691 | 0.1255 | 9.03134 | 0.28142 |
| main_small | small | No-FT | 0.37778 | 0.04203 | 0.11323 | 0.14979 | 0.0 |
| main_small | small | PEFT | 0.24444 | 0.1278 | 0.11395 | 94.02193 | 0.0 |
| main_small | small | RA-MOMA | 0.01778 | 7.91914 | 0.11471 | 230.2088 | 0.05666 |
| main_small | small | RECR-D | 0.08889 | 0.03032 | 0.10169 | 123.33298 | 0.0869 |
| main_small | small | Reactive-Only | 0.35556 | 0.03402 | 0.1105 | 0.83317 | 0.0 |
| main_small | small | Reliability-Aware | 0.33333 | 0.03207 | 0.10856 | 0.95638 | 0.0 |
