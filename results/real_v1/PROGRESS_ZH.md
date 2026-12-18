[低分移除分数来源对照预注册](v5/removal/PLAN_ZH.md)已提交 558d5be7。[简报](v5/removal/BRIEF_ZH.md)记录 P2+L、通信分数 P2+Lc、独立随机分数 P2+Lr、P2 和 ALNS+R1。8,475 组五方法配对和 3,117,451 个切换前状态全部通过核验，五方法可行性逐对一致。合成 medium CCR 10 loose 中，P2+Lc 相对 P2+L 节省 24.31%；真实 medium CCR 10 中，P2+Lc 比 P2+L 高 5.00%，随机分数高 14.73%。通信分数不纳入方法，P3+R1 仍保持基线。

[输入特征审计](v5/removal/FEATURES_ZH.md)使用冻结 v3 的 646 份训练示范。CCR 10 的归一化前通信代理量有 79.98%（合成）和 85.46%（真实）超出训练 P1–P99，实际归一化 comm 的越界率分别为 0.95% 和 5.59%。deadline_fit 为零的比例也明显增加。未修改模型或方法，未启动 v6，test2 继续封存。


## 2026-12-18 主方法冻结（fd5a1681）

GCN 实验线已终止，v6 与 P2+Lo 计划已取消。论文主方法冻结为 RC-ALNS，即恢复约束 ALNS、经验证的冗余副本裁剪 R1 和运行内精确验证缓存。GCN 仅保留为讨论节负结果。冻结配置与开发侧核验见 [docs/FROZEN_METHOD.md](../../docs/FROZEN_METHOD.md)。
