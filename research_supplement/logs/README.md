# 训练和复核记录

- [training.log](training.log) 记录九次配对训练的启动、终点及冻结顺序。[loss_by_update.csv](loss_by_update.csv) 按优化器更新步排列，276 行 × 18 个模型列。列名编码训练规模、初始化种子和分支。第一列 update 从 1 开始。原值来自每对模型的 `pair_summary.json`，保留全精度。每步损失属于一个批次，不能用作缺陷识别准确率。
- [final-inference.log](final-inference.log) 逐一记录 18 个终点的冻结预测核对。[final-scoring.log](final-scoring.log) 是原评分与独立复核的终端输出。以上三份原日志与本次重放记录分开。
- [重复核验记录](reproduction.md) 说明本次重新执行的范围。训练进程访问证明、批次摘要、逐图暴露和解锁时间位于 02 受控包。开发历史流程和日志按阶段保存在 06 保管人目录，开发权重按清单定位。
- [已知问题与未达预期实验](../evaluation/README.md) 记录相反方向及仍缺少的来源资料。不同训练档在同样 276 步下暴露次数不同，损失曲线不构成过拟合或欠拟合的单独诊断。
