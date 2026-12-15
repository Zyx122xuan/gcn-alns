# 暂停记录

已停止第三轮整个序列，保留模仿学习版 GCN（v3）的 small 和 medium 主对比。收到暂停指令时，Full、w/o GCN、w/o Recovery Penalty、w/o Fault-Domain 各已完成 750 次，w/o Deployment Risk 已写入 479 次。全部消融输出保留，不作本次诊断或选模依据。未进入后续阶段。

新测试集 `data/protocols/real_v1_test2/` 只在最终方法冻结后一次性评估。该目录使用独立封存清单，未接入原实验队列。不得按测试表现重选窗口、训练、选择方向或调参。此次只生成实例及 SLA 所需的 HEFT 参考时间，未执行评测。原 test 仅用于既有对照分析，v2 封存目录不再访问。
