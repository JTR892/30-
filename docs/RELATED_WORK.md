# 相关工作与任务对照 · v0.7 · 2026-11-29

总台账为24条：原20条保留，本轮新增四篇焊缝射线研究。下表列当前重点对照；基础整理、定向核查和全文阅读分开登记。关于训练人群、逐类数量和比例的10篇定向对照见[分区与类别复核](SPLIT_CLASS_COMPOSITION_REVIEW_2026-11-29.md)。

## 与本研究定位直接相关的先行工作

**L01 Wang et al. (2025)**：[On the effect of the attention mechanism for automatic welding defects detection based on deep learning](https://doi.org/10.1016/j.eswa.2025.126386)，Expert Systems with Applications 268, 126386。

该论文报告15,194张数字X射线图像，缺陷与非缺陷数量相等；数据来自T91管对接接头的DWDI数字射线采集。论文在二分类检测网络中比较通道注意力和空间注意力，并从特征可视化/量化、显著像素及缺陷与非缺陷特征簇等角度分析注意力作用。

本轮从出版社索引核对训练段落：训练/验证/测试为10,636/2,280/2,278，约70/15/15，各区保持缺陷/无缺陷平衡及缺陷类型比例。因此不能把该文描述为只用含缺陷图像训练。

**对本研究的约束：**不能声称首次在焊缝X射线图像使用空间注意力，也不能声称首次分析缺陷/非缺陷特征簇。当前v0.7在源参考标签辅助筛选的人群中设计图像自监督学习，主K=9作为明示先验，低中高规模改为训练池25/50/100%；实际来源分区和预算待冻结。标签不进入学习/拟合，主Sr拟合与固定S25拟合集共同分析，工业验收暂搁置。此处更新研究关系，不改变文献既有阅读深度。

**数据身份边界：**论文报告15,194张图像；当前实际收到并核查32,932张，不能沿用先前目标数量代替实际盘点。研究者曾报告本地数据与论文数据相对应，逐文件关系和裁剪来源链仍未独立核验。训练段落的本轮访问另记于台账，不等于重新确认了本地数据身份。

## 核心文献台账

| 文献 / 标识 | 任务 / 数据 | 方法 / 指标 | 局限 | 本题推进 | 核验深度 |
|---|---|---|---|---|---|
| L01 [On the effect of the attention mechanism for automatic welding defects detection based on deep learning](https://doi.org/10.1016/j.eswa.2025.126386)；10.1016/j.eswa.2025.126386 | 焊缝缺陷/无缺陷监督二分类；论文报告15,194张平衡数字X射线图像；T91管、DWDI | CNN对照通道/空间注意力；特征与显著像素分析；Accuracy、漏检率MD、误报率FA；原文也讨论两类特征簇 | 已覆盖焊缝空间注意力与特征簇分析；监督分类不能直接回答目标域标签不参与表征训练时的训练规模问题 | 研究问题限定为目标域自监督训练和train子集规模控制；不称首次 | 既有记录保留；11/29讲稿增补核对出版社摘要/训练段落索引，直开403；本地文件身份未核验 |
| L02 [Anomaly Clustering: Grouping Images into Coherent Clusters of Anomaly Types](https://arxiv.org/abs/2112.11573)；arXiv:2112.11573 | 工业异常类型聚类；MVTec AD与Magnetic Tile Defect | 预训练局部特征加权汇聚；NMI、ARI、F1 | 与本题最接近；局部特征加权聚类已有先例 | 不称首次空间加权；原传导式协议不能直接作为本项目冻结评价拟合 | 既有§3/§4核查保留；11/29讲稿增补复核arXiv摘要中的任务与加权方法 |
| L03 [RIAWELC: A Novel Dataset of Radiographic Images for Automatic Weld Defects Classification](https://doi.org/10.53375/ijecer.2023.320)；10.53375/ijecer.2023.320 | 焊缝四类监督分类；24,407个224×224图块 | 裁块及增强；迁移学习分类 | 图块不等同独立整幅焊缝图 | 外部候选数据，先核验许可和样本单位 | 2026-11-22；期刊页及PDF已打开 |
| L05 [CBAM: Convolutional Block Attention Module](https://arxiv.org/abs/1807.06521)；arXiv:1807.06521 | 图像识别与检测 | 通道注意力后接空间注意力；池化、卷积和门控 | 只用空间分支不能冒称完整CBAM | 固定空间分支实现，不提出新门控 | 2026-11-22全文记录保留；11/29汇报复核arXiv摘要，CVF页面403 |
| L07 [A Simple Framework for Contrastive Learning of Visual Representations](https://proceedings.mlr.press/v119/chen20j.html)；arXiv:2002.05709 | 对比自监督表示学习 | 双视图增强、投影头、对比损失 | 自然图像增强/大batch经验不能直接移植低对比焊缝 | 区分无类别输入的学习与标签辅助筛选；XML问题不直接等于对比损失标签噪声 | 既有记录保留；11/29方案与汇报分别定向复核§2.1、公式(1)、Algorithm 1等，非重新全文精读 |
| L12 [An expert knowledge-empowered CNN approach for welding radiographic image recognition](https://research.polyu.edu.hk/en/publications/an-expert-knowledge-empowered-cnn-approach-for-welding-radiograph/)；10.1016/j.aei.2023.101963 | 小样本焊缝射线图像识别；2,154张64×64缺陷区域图像，四类 | 自监督重建预处理后迁移到监督分类；Acc、Precision、Recall、F1 | 分类阶段使用标签；图块与整图单位不同 | 对照自监督预训练与目标域标签隔离 | 2026-11-23；核对指定章节和表格，非逐字全文精读 |
| L13 [Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere](https://proceedings.mlr.press/v119/wang20k.html)；arXiv:2005.10242 | 对比表征学习解释 | alignment、uniformity | 不能直接推断焊缝语义聚类 | 辅助解释几何变化 | 2026-11-22；摘要/元数据已核对，未精读全文 |
| L14 [Sanity Checks for Saliency Maps](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html)；arXiv:1810.03292 | 显著性解释可靠性 | 模型/数据依赖检验 | 不直接证明CBAM门控无效 | 热图仅作关联证据 | 2026-11-22；摘要和元数据已核对 |
| L15 [Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780)；10.1038/s42256-020-00257-z | 捷径学习观点分析 | 讨论条件变化下的泛化风险 | 不能据此证明本数据存在捷径 | 作为来源混杂风险背景 | 2026-11-22；摘要和DOI已核对 |
| L16 [Interpretable Explanations of Black Boxes by Meaningful Perturbation](https://arxiv.org/abs/1704.03296)；10.1109/ICCV.2017.371 | 基于扰动的模型解释 | 显式图像扰动 | 分类决策不等于聚类；扰动伪影需控制 | 如做扰动分析，预先定义扰动规则 | 2026-11-22；arXiv摘要/元数据已打开 |
| L18 [A weld defect segmentation framework based on visual self-supervised learning](https://doi.org/10.1080/10589759.2025.2595520)；10.1080/10589759.2025.2595520 | 焊缝X射线缺陷分割；RTWD | 对象级掩码自监督预训练与多头分割 | 专家标注参与训练；分割不同于整图聚类 | 区分像素级监督与目标域自监督聚类 | 2026-11-23；核对指定章节，非逐字全文精读 |
| L19 [An unsupervised welding quality detection method based on high-quality condition-guided diffusion reconstruction](https://doi.org/10.1016/j.jmapro.2026.01.059)；10.1016/j.jmapro.2026.01.059 | 焊缝X射线无监督异常检测与定位 | 条件引导扩散重建；像素AUROC/AP | 异常检测/定位不是缺陷类型聚类 | 明确任务和指标不可混同 | 2026-11-23；核对指定章节与表格，非逐字全文精读 |
| L09 [DEC](https://proceedings.mlr.press/v48/xieb16.html) | 联合深度嵌入与聚类 | 软分配、辅助目标、KL优化 | 不同于先SimCLR后聚类 | 约束算法创新表述，适配复现须另定允许拟合范围 | 11/29定向核对§3/§3.1，非重新全文精读 |
| L10 [DeepCluster](https://arxiv.org/abs/1807.05520) | 聚类驱动表征学习 | K-means伪标签和网络交替更新 | 不等于本题两阶段损失 | 区分生成伪标签与源参考标签，不混称同一训练协议 | 11/29定向核对§3.2，CVF直开403、arXiv可读 |
| L20 [AnomalyNCD](https://arxiv.org/abs/2410.14379)；CVPR 2025 | 工业异常类别发现；MVTec/MTD | MEBin、掩膜引导ViT和区域合并 | 默认有辅助异常类标/掩膜，附录F另有无该集版本；原方法与本项目整图协议不同 | 不声称首次注意力/无辅助类标聚类；比较规模与拟合范围，未冒称已复现 | 11/29定向核对摘要、§3.1–3.3、§4.1、附录F/Table 9及作者README；非全文精读 |
| L21 [Palma-Ramírez 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11079250/) | RIAWELC四类含无缺陷 | ResNet50分类；平衡开发池、五折 | 有类别监督，来源独立性未复现 | 区分类别均衡构建与图像无标签训练 | 11/29定向核对§2.1–2.3 |
| L22 [Weld-CNN 2025](https://doi.org/10.1177/16878132251341615) | RIAWELC四类含无缺陷 | CNN分类；约65/25/10 | 与L03/L21共享数据，不计为独立来源 | 分区比例不决定正常/缺陷比例 | 11/29正文摘要及出版社索引Table 2 |
| L23 [WELD-DETR 2025](https://doi.org/10.3390/s25227024) | 五类缺陷框监督 | RT-DETR改进；70/15/15、类别权重 | 框监督权重不适用于本项目无标签损失 | 少数类别处理不等于直接删除 | 11/29定向核对§3.1、式(11) |
| L24 [Zhang 2025](https://doi.org/10.3390/coatings15070808) | 七类管道缺陷分组检测 | YOLOv8；训练/验证9∶1，另测正常图像 | 多检测器、框与图像单位不同 | 长尾类别可以保留并另设诊断 | 11/29定向核对§4.2–4.3、§5.3和Table 2 |

其余文献的阅读深度和限制仍见docs/LITERATURE_ACCESS.md。不得把摘要/元数据核验表述为全文精读。
