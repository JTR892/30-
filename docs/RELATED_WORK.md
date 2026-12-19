# 相关工作与任务对照 · 2026-12-19

项目登记 66 篇研究文献和 1 份技术资料。两版期刊稿各引用 41 篇。见[12/19 书目核查](LITERATURE_AUDIT_2026-12-19.md)、[逐篇引文索引](../paper/reference-guide.pdf)和[查阅范围](LITERATURE_ACCESS.md)。下表列当前重点对照，十篇文献的训练人群及分区另有专表。技术资料STD01用于核对TIFF内嵌DICOM标识和源图引用字段。 [分区与类别复核](SPLIT_CLASS_COMPOSITION_REVIEW_2026-11-29.md) · [来源字段及实测对照](SOURCE_SURVEY_2026-11-30.md#历史路径与高相似对复核)

## 期刊稿新增的任务与方法对照

| 问题 | 资料及其用途 | 本文如何区别 |
|---|---|---|
| 找出有缺陷的图像，还是把同类缺陷聚在一起？ | [L60 综述](https://doi.org/10.1016/j.jmapro.2025.02.039)梳理焊接射线识别。[L45](https://doi.org/10.1080/13621718.2022.2061691)与 [L01](https://doi.org/10.1016/j.eswa.2025.126386)研究二分类 | 期刊稿第 1 节解释同类拆散和异类错并。缺陷类别互混可能不影响有无缺陷的判断 |
| 数据库的总数如何解释？ | [L51 GDXray](https://doi.org/10.1007/s10921-015-0315-7)含多组对象。[L03 RIAWELC](https://doi.org/10.53375/ijecer.2023.320)包含三类缺陷和无缺陷 | 本库用九个中心，保留原分配再比较 959 幅具名缺陷图。本库样本数按实际接收记录核算 |
| 定位、分割与整图赋簇的关系是什么？ | [L47](https://doi.org/10.1016/j.ndteint.2022.102764)、[L48](https://doi.org/10.1007/s40194-022-01281-w)研究检测，[L49](https://doi.org/10.1109/TIM.2021.3127645)研究像素分割。[L58](https://www.joca.cn/CN/10.11772/j.issn.1001-9081.2017.03.849)用重构差分检测气孔 | 缺陷区域有响应仍可能不改变最近中心。因此分别核对位移和换簇。L50 与 L59 作为分割和检测资料保留 |
| 什么信息进入空间加权？ | [L52](https://doi.org/10.1109/CVPR.2018.00745)按通道重标定，[L05](https://doi.org/10.1007/978-3-030-01234-2_1)含通道与空间分支，[L28](https://doi.org/10.1016/j.patcog.2025.111820)使用正常图块参照 | 本文只加入末级空间分支，无单独正常图块库。L53、L55、L56 和 L61 对应的非局部、自蒸馏、梯度归因或多头自注意力未作为实验组件 |
| 聚类何时影响编码器？ | [L09](https://proceedings.mlr.press/v48/xieb16.html)、[L10](https://doi.org/10.1007/978-3-030-01264-9_9)、[L54](https://proceedings.neurips.cc/paper_files/paper/2020/hash/70feb62b69f16e0238f741fab228fec2-Abstract.html)分别使用联合更新、交替训练和跨视图原型分配 | 本文先以实例对比学习表征，再按 [L62](https://doi.org/10.1109/TIT.1982.1056489) 的分配和更新原理拟合中心。实现见 [L65](https://www.jmlr.org/papers/v12/pedregosa11a.html) 与[实际代码](../src/weldstudy/features.py) |
| 外部监督和重采样分别说明什么？ | [L46](https://doi.org/10.1016/j.ndteint.2022.102784)提供迁移学习背景，[L64](https://doi.org/10.1109/CVPR.2009.5206848)说明 ImageNet 来源，[L63](https://doi.org/10.1214/aos/1176344552)说明自助法 | 外部监督仅用于开发对照。重采样次数、抽样层次和训练参数以项目记录为准 |
| 二维图可否替代分簇评价？ | [L66](https://www.jmlr.org/papers/v15/vandermaaten14a.html)给出树结构近似方法，与 L44 的原方法配套 | 采用 [Barnes–Hut 近似](../scripts/witw/embed.py)检查开发查询图的邻域，ARI 由原特征空间分配计算 |

[全部 67 条的用途和引文位置](witw_20261219/reference-index.csv)另列历史稿引用与本稿备查项，包括通用综述 L57。下文保留较早的对照和预印本入口，引用版本以[当前 BibTeX](../paper/references.bib)为准。

## 分区一致性与投影图

| 原文 | 支持的用途 | 对应材料 |
|---|---|---|
| [L43 Hubert 与 Arabie，1985](https://link.springer.com/article/10.1007/BF01908075) | 讨论 Rand 指数的机会校正。对于同一组图像，按同类和同簇计数复核分区一致性 | [图对整数](boundary_20261215/pairs.csv)及英文稿表 2 |
| [L44 van der Maaten 与 Hinton，2008](https://www.jmlr.org/papers/v9/vandermaaten08a.html) | 以 t-SNE 可视化高维样本的邻域结构。本文逐任务、逐读出投影，另用原空间计分 | [投影范围](witw_20261219/design.md)与[投影诊断](witw_20261219/projection_audit.csv) |

## 灰度拉伸与对比学习目标

[本轮协议](DEVELOPMENT_GRAY_OBJECTIVE_PROTOCOL_2026-12-14.md)将灰度和学习目标分开。前者固定已训练网络，只改变锚图和查询图的输入。后者用原图，保持配对视图和更新次数相同，只改变损失及有无末级门控。

| 原始研究 | 论文考察了什么 | 本文据此检验什么 |
|---|---|---|
| [L39 Yun 等，Applied Sciences 2022](https://www.mdpi.com/2076-3417/12/1/123) | 在该船舶焊缝数据中，气孔与未焊透相对焊道都可呈低灰度。作者组合局部均衡、去噪等步骤评价检测。 | 与 [L33 表 1](https://www.mdpi.com/1996-1944/18/15/3646) 中气孔的亮点描述对读。灰度明暗须在本数据上核实。测两类框内和邻域的差值，以及按灰度差分层的错并率。 |
| [L40 Dang 等，IET Image Processing 2015](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/iet-ipr.2014.0716) | 结合局部均衡、扩散与模糊增强，表 5 比较缺陷分割。 | 本轮只用一次全图分位拉伸。框内外反差与整图聚类分别评价。1% 和 99% 是项目预定参数。 |
| [L41 Yeh 等，ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136860653.pdf) | 命题 1、2 分析正负项共用分母对每个视图梯度的影响，给出解耦对比学习损失。 | 按批量 16、固定温度及学习率比较改变分母对无门控与有门控模型的影响。保留每个视图的 30 个异图视图。原文基准没有回答焊缝聚类问题。 |
| [L42 Chuang 等，NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/63c3ddcc7b23daa1e42dc41f9a44a873-Abstract.html) | 针对抽到同类负例造成的偏差，提出去偏对比学习。 | 解耦与去偏的操作不同。本文采用 L41 的无加权解耦损失，未实现 L42 的采样偏差校正。 |

## 空间门控如何学习

以下四项用于解释[论文第 6.8 节的事后分析](ATTENTION_LEARNING_REVIEW_2026-12-13.md)。原文对方法的说明和本库的实测结果分开记录。

| 论文及查阅位置 | 原文方法或问题 | 本研究的对应项 |
|---|---|---|
| [L02 Sohn 等，摘要与引言](https://arxiv.org/pdf/2112.11573) | 异常类型可能只在细小局部有区别 | 在整图表征上分别核对近邻变化、同类命中和全体图像的分组一致性 |
| [L05 Woo 等，式（3）及图 3](https://arxiv.org/pdf/1807.06521) | CBAM 包含通道与空间注意力，后者由通道平均和最大响应生成权重 | 本库仅研究末级空间分支。固定初始卷积核的对照仍会按输入生成权重 |
| [L07 Chen 等，式（1）及算法 1](https://proceedings.mlr.press/v119/chen20j/chen20j.pdf) | 同图增强匹配，其他图像的视图作为批内负例 | 批量 16，每个视图对应 1 个正例和 30 个负例。同一缺陷类型的不同图像没有配对监督 |
| [L27 Wang 等，第 2.3–2.4 节](https://arxiv.org/pdf/2011.09157) | 在两个视图的局部向量之间构造对应 | 本库 P1 只汇总单块选区。借助翻转参数对齐局部特征的想法尚未在本库训练 |

## 与本研究定位直接相关的先行工作

**L01 Wang et al. (2025)**：[On the effect of the attention mechanism for automatic welding defects detection based on deep learning](https://doi.org/10.1016/j.eswa.2025.126386)，Expert Systems with Applications 268, 126386。

该论文报告15,194张数字X射线图像，缺陷与非缺陷数量相等；数据来自T91管对接接头的DWDI数字射线采集。论文在二分类检测网络中比较通道注意力和空间注意力，并从特征可视化/量化、显著像素及缺陷与非缺陷特征簇等角度分析注意力作用。

本轮从出版社索引核对训练段落：训练/验证/测试为10,636/2,280/2,278，约70/15/15，各区保持缺陷/无缺陷平衡及缺陷类型比例。因此不能把该文描述为只用含缺陷图像训练。

**对本研究的约束：**不能声称首次在焊缝X射线图像使用空间注意力，也不能声称首次分析缺陷/非缺陷特征簇。当前v0.7在源参考标签辅助筛选的人群中设计图像自监督学习，主K=9作为明示先验，低中高规模改为训练池25/50/100%；实际来源分区和预算待冻结。标签不进入学习/拟合，主Sr拟合与固定S25拟合集共同分析，工业验收暂搁置。此处更新研究关系，不改变文献既有阅读深度。

**数据身份边界：**论文报告15,194张图像；当前实际收到并核查32,932张，不能沿用先前目标数量代替实际盘点。研究者曾报告本地数据与论文数据相对应，逐文件关系和裁剪来源链仍未独立核验。训练段落的本轮访问另记于台账，不等于重新确认了本地数据身份。

## 焊缝形态、空间加权与开发反馈

空间权重分析对照了六篇文献，后续步数实验和复验补充了 L37 的训练波动分析及 L38 的多项检验方法。下表区分各文献能支持的问题和本研究需要另行验证的环节。

| 文献 | 可核对的任务或方法 | 在本研究中的用途 |
|---|---|---|
| [L01 Wang 等，2025](https://www.sciencedirect.com/science/article/abs/pii/S0957417425000089) | 在缺陷与无缺陷平衡的焊缝影像上比较注意力与二分类表现。 | 说明研究缘起。二分类指标不能回答八类缺陷能否自行成簇。 |
| [L02 Sohn 等，WACV 2023](https://arxiv.org/pdf/2112.11573) | 以局部特征差异计算空间权重，表 1 区分无标签与利用正常样本信息的设置。 | 固定推理特征，检验学到的位置权重与均匀、错位权重的差异。两文的权重构造及拟合范围不同。 |
| [L07 Chen 等，ICML 2020](https://proceedings.mlr.press/v119/chen20j.html) | SimCLR 用增强视图学习表征，将训练和后续评价分开。 | 为固定表示后比较读出方式提供方法背景。训练预算、聚类器及配对规则由本项目设定。 |
| [L20 Huang 等，CVPR 2025](https://arxiv.org/pdf/2410.14379) | AnomalyNCD 区分利用辅助标注异常图的方案和去掉该集合的消融，见附录 F、表 9。 | 区分先验来源。这里的自动区域由图像计算，研究终点是整图簇号。 |
| [L35 Nacereddine 等，2019](https://www.sciencedirect.com/science/article/abs/pii/S0166361518305967) | 分割后用八个几何特征及多元广义高斯混合模型区分裂纹、气孔、未焊透和固体夹杂。 | 说明局部形态值得考察。分割对象的分类率与本研究的整图 ARI 不可直接排名。 |
| [L36 Cawley 与 Talbot，2010](https://www.jmlr.org/papers/v11/cawley10a.html) | 有限样本上的模型选择准则存在方差，反复优化会带来过拟合风险。 | 每轮先封存输出再评分，跨轮使用过的开发图持续标为探索性。本文未估计本库的选择偏差大小。 |
| [L37 Bouthillier 等，2021](https://proceedings.mlsys.org/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html) | 比较算法时，数据抽样、初始化和超参数选择都会影响表现估计。 | 同一轨迹在两个时点读数，能检查延长训练的影响。该轮种子只有三组，固定模型下的查询组重抽不涵盖重新训练的波动。 |
| [L38 Holm，1979](https://www.jstor.org/stable/i412579) | 对一组假设逐步校正，控制家族错误率。 | 适用于本轮预先列明的 14 个联合方向。不覆盖过去的探索，不能说明跨焊口泛化。 |

[开发侧空间权重和选区对照方案](DEVELOPMENT_SPATIAL_AB_PROTOCOL_2026-12-12.md) · [正式实验](RECEIPT_MAIN_RESULTS_2026-12-04.md)

## 核心文献台账

| 文献 / 标识 | 任务 / 数据 | 方法 / 指标 | 局限 | 本题推进 | 核验深度 |
|---|---|---|---|---|---|
| L01 [On the effect of the attention mechanism for automatic welding defects detection based on deep learning](https://doi.org/10.1016/j.eswa.2025.126386)；10.1016/j.eswa.2025.126386 | 焊缝缺陷/无缺陷监督二分类；论文报告15,194张平衡数字X射线图像；T91管、DWDI | CNN对照通道/空间注意力；特征与显著像素分析；Accuracy、漏检率MD、误报率FA；原文也讨论两类特征簇 | 已覆盖焊缝空间注意力与特征簇分析；监督分类不能直接回答目标域标签不参与表征训练时的训练规模问题 | 研究问题限定为目标域自监督训练和train子集规模控制；不称首次 | 既有记录保留；11/29讲稿增补核对出版社摘要/训练段落索引，直开403；本地文件身份未核验 |
| L02 [Anomaly Clustering: Grouping Images into Coherent Clusters of Anomaly Types](https://arxiv.org/abs/2112.11573)；arXiv:2112.11573 | 工业异常类型聚类；MVTec AD与Magnetic Tile Defect | 预训练局部特征加权汇聚；NMI、ARI、F1 | 与本题最接近；局部特征加权聚类已有先例 | 不称首次空间加权；原传导式协议不能直接作为本项目冻结评价拟合 | 既有§3/§4核查保留；11/29讲稿增补复核arXiv摘要中的任务与加权方法 |
| L03 [RIAWELC: A Novel Dataset of Radiographic Images for Automatic Weld Defects Classification](https://doi.org/10.53375/ijecer.2023.320)；10.53375/ijecer.2023.320 | 焊缝四类监督分类；24,407个224×224图块 | 裁块及增强；迁移学习分类 | 图块不等同独立整幅焊缝图 | 外部候选数据，先核验许可和样本单位 | 2026-11-22；期刊页及PDF已打开 |
| L05 [CBAM: Convolutional Block Attention Module](https://arxiv.org/abs/1807.06521) | 图像识别与检测 | 通道注意力后接空间门控 | 原文在残差块内集成通道与空间分支 | 采用公式(3)的空间门控，两个阶段出口为插入候选 | 11/30定向核对§3、公式(3)及图3 |
| L06 [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) | 图像分类与残差网络 | ResNet 骨干 | 自然图分类成绩无法推断焊缝聚类结果 | [表 7](DEVELOPMENT_FROZEN_REFERENCE_2026-12-12.md)的外部参照使用 [TorchVision 官方权重](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18)，第三阶段读出，接受过 ImageNet-1K 分类监督 | 沿用论文原核查记录。另核对权重枚举、预处理与本地加载。 |
| L07 [A Simple Framework for Contrastive Learning of Visual Representations](https://proceedings.mlr.press/v119/chen20j.html) | 对比自监督表示学习 | 同图双视图、池化表示、投影头、NT-Xent | 原文增强和大batch设定针对其输入及资源 | 采用双向损失及投影前表示，焊缝图像变换和预算由训练侧预实验决定 | 11/30定向核对§2.1、公式(1)及算法1 |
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

各轮访问范围见[文献整理与访问状态](LITERATURE_ACCESS.md)。

## 局部细节与缺陷类型聚类

比较的核心是空间单位。在中心拟合时，每张训练图占多大权重，与在一张图内哪些局部位置参与生成向量，是两项不同的干预。下表按实验任务与可用参考说明其证据。ARI 数值是各作者在各自数据与分区下报告的结果。

| 原始研究 | 实验证据 | 对焊缝开发对照的启示 |
|---|---|---|
| Sohn 等，WACV 2023（L02），§3–4、表1–2 | 在相同的预训练局部特征和 Ward 聚类下，均匀平均改为无标签图块加权，MVTec 物体的 ARI 由 0.109 至 0.346，纹理由 0.123 至 0.601，磁瓦由 0.024 至 0.120。另有用正常标签的版本。 | 原实验对待分簇的图集合做传导式聚类。本项目可把图块参照库与中心限制在本折训练侧，评价单张图。表2的聚类器次序也随数据集变化。[论文与原表](https://openaccess.thecvf.com/content/WACV2023/papers/Sohn_Anomaly_Clustering_Grouping_Images_Into_Coherent_Clusters_of_Anomaly_Types_WACV_2023_paper.pdf#page=5) |
| Ardelean 与 Weyrich，CVPR Workshops 2024（L26），§3–4、表1 | 混合无标签图像上做盲定位、局部汇聚与对比学习。在 MVTec 纹理上，文中所列前作加权平均为 0.601，完整方法为 0.716 ARI。 | 这比较了整个流程；数据主要为近似平稳纹理。焊道边缘、字符与背景也可能得到高分，应设置同数随机块对照。[论文](https://openaccess.thecvf.com/content/CVPR2024W/VAND/papers/Ardelean_Blind_Localization_and_Clustering_of_Anomalies_in_Textures_CVPRW_2024_paper.pdf#page=5) |
| Huang 等，CVPR 2025（L20），表4、补充材料 §F | 在作者的区域定位流程中，MVTec AD 上原 ViT 注意力与仅以掩码引导分类标记的 ARI 为 0.494 与 0.526。默认利用额外带标注的异常图；另有去掉辅助数据的消融。 | 候选区域及周围上下文可以同时保留。引用时须说明辅助标注；本项目的 XML 可用于冻结后的定位诊断。[主文](https://openaccess.thecvf.com/content/CVPR2025/papers/Huang_AnomalyNCD_Towards_Novel_Anomaly_Class_Discovery_in_Industrial_Scenarios_CVPR_2025_paper.pdf#page=8) · [补充材料](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Huang_AnomalyNCD_Towards_Novel_CVPR_2025_supplemental.pdf#page=2) |
| Lee 等，Pattern Recognition 2026（L28），作者 v2 表8 | 从已知正常图建立局部参考库。其 MVTec AD 聚类比较中，全部图块、单一最高分块、前 5% 块对应 ARI 为 0.2757、0.3790、0.4334。 | 选择多个区域有明确的比较对象。若用 good 身份建库，应单列正常参考辅助条件；固定百分比在不同特征网格中对应的块数也不同。[期刊记录](https://doi.org/10.1016/j.patcog.2025.111820) · [作者原表](https://arxiv.org/html/2307.12540v2#S5.T8) |
| Tyystjärvi 等，Welding in the World 2022（L25），§2.4–2.6 | 航空焊缝数字射线图用重叠图块做像素监督分割，再利用指示的长宽比、相邻关系与尺寸后处理。 | 裂纹样的细线和相邻点的位置关系可能有用。轴对齐外接框的长宽比未必代表缺陷本身的细长程度。本文支持形态检查，未评价八类无监督聚类。[出版社正文](https://link.springer.com/article/10.1007/s40194-022-01257-w) |
| Wang 等，DenseCL，CVPR 2021（L27）；Chen 等，SimCLR，ICML 2020（L07） | DenseCL 将整图损失与局部对应损失结合，在检测、分割等下游任务评价。SimCLR 分析了增强、温度、批量和更新预算。 | 可分别研究局部对应或训练预算。自然图像的下游指标和参数取值仅提供设计依据。[DenseCL](https://arxiv.org/abs/2011.09157) · [SimCLR](https://proceedings.mlr.press/v119/chen20j.html) |

**供讨论的单因素比较。** 可在同一冻结编码器保留末级全局平均池化，再加入中间层局部描述。先固定同一特征网格，对照所有有效块均匀平均、等数量随机选块平均、按训练参照选块平均；各组保留相同的末级上下文、向量维数与拼接方式。块的候选范围排除画布补边。训练图构建描述时排除自身及其已记录关联组，开发查询只与冻结训练参照比对。所有中心只由训练锚图等权拟合，整图每张只计一次。原整图方法保留作外部对照，可比较局部描述本身带来的变化。评价分别看缺陷 ARI、含 good 的全体 ARI、同类缺陷同簇率与异类缺陷异簇率。该比较为待讨论设计。

## 门控卷积、温度与分割端点

| 研究方向 | 原文证据 | 用于本项目的比较 |
|---|---|---|
| 门控瓶颈卷积 · Liu 等，CVPR 2025（L29） | GBC用逐点卷积缩减通道数、逐通道卷积提取空间特征，并在两支路逐元素相乘后加回输入。图5中，在带GBC的TUT分割模型内将普通卷积替换为BottConv，整网mIoU由0.8477变为0.8479，参数由7.91M降至2.80M，FLOPs由64.02G降至18.16G。表4在融合和残差开启时，加入GBC使mIoU由0.8360升至0.8479。 | 瓶颈主要提供控制计算量的方法，门控消融检验结构作用。在本项目中，将保留更多空间格的中间层纳入对照，按相同训练剂量分别比较原表示、局部卷积对照与乘性门控。分簇指标按图像及类别子集计算。[CVF §3.2、图5、表4](https://openaccess.thecvf.com/content/CVPR2025/papers/Liu_SCSegamba_Lightweight_Structure-Aware_Vision_Mamba_for_Crack_Segmentation_in_Structures_CVPR_2025_paper.pdf) |
| 对比损失温度 · Chen 等，ICML 2020（L07） | NT-Xent的温度控制相似度进入softmax时的尺度。表5中冻结表示的ImageNet线性评价对温度敏感，作者还分别考察批量与步数。 | 固定同图双视图、批次与步数后，温度可以独立改变不同负对的权重。若同缺陷的不同图在批内被视为负对，降低温度可能使近邻受到更强的排斥，方向由焊缝开发结果检验。[原文 §5.1、表5](https://proceedings.mlr.press/v119/chen20j/chen20j.pdf#page=7) |
| 局部定位和语义分割 · Ardelean 与 Weyrich，CVPR Workshops 2024（L26）；Hamilton 等，ICLR 2022（L30） | 前者从混合无标签纹理图像获得异常图，并以局部表示汇聚得到每张图的向量。后者用DINO局部对应学习像素表示并分簇，以像素参考评价mIoU。 | 若瓶颈门控仍主要响应背景，可先做只读图像的候选区域定位，在相同特征和选区面积下比较等面积邻区或随机区域。XML框可在输出冻结后核对定位。训练采用框提示即引入弱监督，像素级表现需要独立像素参考。[盲定位与聚类](https://openaccess.thecvf.com/content/CVPR2024W/VAND/papers/Ardelean_Blind_Localization_and_Clustering_of_Anomalies_in_Textures_CVPRW_2024_paper.pdf) · [像素聚类](https://arxiv.org/pdf/2203.08414) |

作者的公开GBC使用组归一化与ReLU，两支路不含sigmoid，四个瓶颈的中间宽度均为通道数的八分之一。若焊缝对照改用不同瓶颈宽度、门控函数或插入位置，登记为受GBC启发的改编。原论文使用带标注的结构表面裂缝图训练分割，TUT中的管道场景也属于表面裂缝。裂缝分割结果给出局部形态建模的实验依据，焊缝射线图的缺陷聚类增量由本项目开发对照测量。[作者代码](https://github.com/Karl1109/SCSegamba/blob/cc74c4606f03bc308b1ef1c07ef6229f9123c519/models/GBC.py#L9-L67)

## 互为近邻与整图分簇

| 原始研究 | 方法依据 | 用于本项目的比较 |
|---|---|---|
| von Luxburg，Statistics and Computing 2007（L31） | 第2.2节给出互为近邻图的双向条件。第4节的对称归一化谱聚类按特征向量表示顶点，逐行单位化后运行K-means。第8.1节讨论邻居数、孤立点和图连通性。 | 固定编码器、画幅内选区和训练锚图，对比原特征空间中的K-means与训练图上的谱分组。固定10个余弦近邻、二值互选边、弱均匀连接以及冻结后的查询指派属于本项目设置。用正则化前的连通分量和孤立点描述训练图结构。[作者稿](https://arxiv.org/pdf/0711.0189) · [期刊书目](https://doi.org/10.1007/s11222-007-9033-z) |

## 局部梯度方向与同形位置对照

| 原始研究 | 方法依据 | 用于本项目的比较 |
|---|---|---|
| Dalal 与 Triggs，CVPR 2005（L32） | 第3节与图1说明像素梯度方向按空间单元入桶，位置单元通过相邻块局部归一化，最终用线性SVM检测行人。第6节比较计算设定。 | 本项目在相同自动选区和同形等面积反射区使用固定相对空间格、梯度幅值归一与同一融合权重。评价单位是整幅焊缝图，主要指标是非气孔类别ARI。[作者稿](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf) |

## 方向一致性与焊缝缺陷形态

| 原始研究 | 方法依据 | 用于本项目的比较 |
|---|---|---|
| Xue 等，Materials 2025（L33） | §2.2、图 2、表 1 描述对接焊缝射线图中连续线状的未焊透和局部斑点状的气孔。实验以五类标注框训练和评价目标检测。 | 将方向连续性作为可检验的无类别输入线索。聚类阶段用整图生成一个簇号。 [出版社全文](https://www.mdpi.com/1996-1944/18/15/3646) |
| Zhang 等，EURASIP JASP 2011（L34） | §2–3 利用局部梯度积构造结构张量，以方向与方向一致性描述图像结构。实验输出是经过扩散的图像。 | 在空间门控描述图上比较局部梯度强度与归一化特征值差。两臂保留相同的训练预算、门控和整图聚类规则。 [出版社全文](https://link.springer.com/article/10.1186/1687-6180-2011-70) |
