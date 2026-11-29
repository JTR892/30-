# 11月30日评价核对与训练恢复

本次交付在保存的合成图像输出上实现并复算聚类评价。CPU和Apple MPS均复现基线与两个空间候选的完整工程流程，并从磁盘检查点在新进程恢复训练。实验用合成参考在预测与特征保存后生成，通过样本ID对齐。真实数据的本次像素访问用于来源调查。 [来源调查](SOURCE_SURVEY_2026-11-30.md) · [网络实现](NETWORK_IMPLEMENTATION_2026-11-30.md)

| 任务 | 实际检查 | 结果 |
|---|---|---|
| W1-T06 聚类指标 | 用整数样本对计数复算ARI，以熵和超几何概率计算AMI/NMI，以独立枚举核对最大匹配和并列次序 | `aabb` 对 `0101` 的ARI为−0.5。缺类记NA，有支持但未命中的类F1为0。整体和缺陷子集共用完整匹配，后者沿用同一组预测簇号 |
| W1-T06 几何与稳定性 | 对显式样本对、类质心、排除自身及同来源的近邻做标量复算。两训练拟合集各用五个K-means种子，比较同一批评价图像的分配 | 每设备150个数值和66个NA对照通过，容差10⁻¹²，最大绝对差约6.28×10⁻¹⁶。每设备独立复算3个模型×2个拟合范围×5个种子×12张评价图的360个分配 |
| W2.C1 新目录复现 | 独立生成输入、重跑三种网络、提取特征、拟合中心并固定分配。每个设备与其原W1运行对照 | 每条11次更新、覆盖40张合成训练图、44次原图曝光。两设备各自的输入数组、批次序列及簇号相同，损失、特征和中心观测最大绝对差为0 |
| W2.C2 中断恢复 | CPU与MPS各三种模型，11张合成图，每步4张。在第2次更新保存状态并结束进程，从新进程载入恢复至第5次更新，与连续运行相比 | 每条5次更新、覆盖11张、20次原图曝光。样本次序、增强张量、数据游标和随机状态核对一致，模型参数、BN、SGD动量和损失的最大绝对差为0。浮点容差事先设为10⁻⁶ |
| W2.C3 独立复算 | 从W2保存的输出重复标量距离、整数匹配与指标复算 | 每设备同样完成360个分配，150个数值和66个NA对照。跨阶段的两次计算作为复验记录使用 |
| W2.C4 阶段稿 | 对照真实来源调查、合成实现、预实验协议草案和计划核对数据方法段落 | 论文及工程记录说明已核实的对象、适用证据及真实预实验所需的来源范围。正式矩阵为0/18 |

配对指标优先使用整体ARI。按事先登记的顺序在整体列联表上求一对一匹配，再计算逐类支持和F1。几何的类内量按类等权，类间量取质心对平方距离，近邻距离并列时取冻结输出中的先后顺序。同一批评价图的五种初始化产生十次成对比较，统计单位仍是训练重复。 [分析计划](ANALYSIS_PLAN.md) · [指标实现](../src/weldstudy/evaluation.py) · [合成独立复算](../scripts/verify_synthetic_evaluation.py)

另以8,192组512维归一化的合成特征核对几何计算的规模可运行性。全部样本取得10个可用的跨组近邻，参与汇总的支持数与输入一致。该数量对应规划规模，用于检验评价计算。

运行以下命令时使用各自的新目录。本机运行环境见依赖快照，CI执行同一CPU生成数据流程。恢复脚本依次启动连续、保存中间检查点、重新加载三个Python进程，复核窗口跨过11张图的循环末尾。真实训练的恢复仍需在最终配置和权限范围内实测。 [恢复代码](../scripts/verify_synthetic_resume.py) · [本机依赖](../requirements-training-macos-arm64.lock.txt) · [工作流](../.github/workflows/ci.yml)

```sh
make test PYTHON=.venv/bin/python
make test-network PYTHON=.venv/bin/python
OMP_NUM_THREADS=4 .venv/bin/python -m weldstudy.synthetic_run \
  --device cpu --out reports/local/reproduction-NEW
OMP_NUM_THREADS=4 .venv/bin/python scripts/verify_synthetic_evaluation.py \
  --run reports/local/reproduction-NEW --out reports/local/evaluation-NEW
OMP_NUM_THREADS=4 .venv/bin/python scripts/verify_synthetic_resume.py \
  --device cpu --out reports/local/resume-NEW
```

使用同一设备的原运行目录可给复算命令增加`--previous`，比对图像、输入设置和输出。Apple Silicon上可将生成和恢复命令的`--device`设为`mps`。本轮配置、浮点误差和运行条件均由对应软件日志记录。 [每周进度](progress/2026-12-07_to_2026-12-13.md) · [论文源码](../paper/main.tex)
