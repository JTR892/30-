# 空间注意力能让同类缺陷聚在一起吗？

[下载 PowerPoint](https://raw.githubusercontent.com/JTR892/30-/main/slides/weld-clustering-5min.pptx) · [查看五页 PDF](weld-clustering-5min.pdf) · [中文论文](../paper/witw-zh.pdf) · [English manuscript](../paper/witw.pdf)

在同一批焊缝射线测试图上，固定训练好的模型，仅改变拟合聚类中心所用的训练图，空间门控相对基线的平均 ARI 差就从 +0.01903 变为 −0.00374。本研究在给定训练预算下未观察到稳定的聚类改善。

## 五分钟汇报与论文证据

| 页 | 时段 | 问题 | 依据 |
| --- | --- | --- | --- |
| 1 | 0:00–0:30 | 检测人员查找同类案例时，会混入哪些异类、漏掉哪些同类？ | [论文引言](../paper/witw-zh.pdf#page=1)中的检索示例说明聚类动机，实验评价整图分簇 |
| 2 | 0:30–1:30 | 有无缺陷的判断和分割后的缺陷分类，各自回答什么？ | [Wang 等，2025](https://doi.org/10.1016/j.eswa.2025.126386) 与 [Nacereddine 等，2019](https://doi.org/10.1016/j.compind.2019.02.010)，对应论文参考文献 1、2 |
| 3 | 1:30–3:00 | 如何把空间加权的比较与中心拟合范围的比较分开？ | [论文图 1](../paper/witw-zh.pdf#page=4)与[预定方案](../docs/RECEIPT_MAIN_PROTOCOL_2026-12-04.md)。4 × 6 方格示意权重，颜色没有对应的实测数值 |
| 4 | 3:00–4:15 | 固定编码器和评价图像，两个模型的平均排名为什么会变？ | [表 1](../paper/witw-zh.pdf#page=3)、[表 2](../paper/witw-zh.pdf#page=6)、[图 2 及对应正文](../paper/witw-zh.pdf#page=7)、[逐种子结果](../docs/boundary_20261215/fit_shift.csv) |
| 5 | 4:15–5:00 | 错并异类和拆散同类能否一起减少？ | [论文图 3](../paper/witw-zh.pdf#page=8)、[图对计数](../docs/boundary_20261215/pairs.csv)及[配对差](../docs/boundary_20261215/paired.csv)。等量重抽训练图是后续计划 |

## 怎样核对关键数字

- **数据范围**　[RC-M01](../docs/RECEIPT_MAIN_RESULTS_2026-12-04.md) 按已知记录关联组隔离。研究者说明图像来自工业现场。建库时用目录与 XML 筛选，研究者将 good 定义为无缺陷参考类。训练与拟合中心均不接收逐图类别。原预留的 2,945 张分成 736 张未用校准图和 2,209 张最终评价图。实际焊口及源片身份未知。
- **主比较**　两组各用 4,416 张训练图学习表征。各模型用前 1,104 张图分别拟合九个中心。对全部 2,209 张测试图固定簇号后，保留其中 959 张具名缺陷图的原分配计算调整兰德指数（ARI）。另外 1,250 张是无缺陷参考图。对照拟合使用全部 4,416 张训练图。
- **配对差**　在逐种子结果中选 `size=4416`、`metric=defect_ari`。对种子 17、42、101 各算门控 B 减基线 A，按未舍入值等权平均。`common_gain` 为主比较，`own_gain` 为全量拟合。三个种子的差值在两列各自保持原符号，种子 17 的增量由 +0.08029 缩至 +0.00348。
- **两类错误**　图对分析属于事后分解。在 `paired.csv` 中只取 `metric=defect_ari`。最小训练规模的两种拟合使用同一批图，每个种子只计一次。共 (1 + 2 + 2) × 3 = 15 项对照。8 项出现 `d_merged < 0` 且 `d_split > 0`，另 7 项反向变化。各项使用同一批测试图。

[复算程序](../scripts/verify_boundary.py)可用 `python -m scripts.verify_boundary` 运行。汇报沿用[已提交论文版本](https://github.com/JTR892/30-/commit/d4988a4d6d2269363e60986207793d0c89eec937)的实验结果。
