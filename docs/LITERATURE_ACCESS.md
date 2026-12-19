# 文献整理与访问状态 · 更新于2026-12-19

## 12 月 19 日　历次书目与期刊稿复核

[项目总库](../paper/references.bib)现含 L01–L66 和 STD01。[正文用库](../paper/witw-references.bib)只含两版实际引用的 41 篇，编号和章节可查[对照表](witw_20261219/reference-index.csv)。保留历次核查的实际日期和阅读范围。

| 新编号 | 收录来源 | 查阅范围 |
|---|---|---|
| L45–L56 | 11 月调研报告的主要文献 | 用出版记录核对身份和版本。L54 核对 NeurIPS 会议导出，L51 另核对作者稿首页和摘要。逐项摘要与方法查阅范围记入台账 |
| L57–L59 | 报告末的学术链接 | L57 核对卷年和文章号，L58、L59 核对中文期刊元数据和摘要。L59 两个平台合并 |
| L60 | 单独提供的 Wang 等综述 | 核对所供正文首页、摘要及期刊题录，与 L01 分列 |
| L61 | 早期自注意力学习材料 | 记录 arXiv v7，核对正式会议版本。未把序列自注意力当作本文的卷积门控结构 |
| L62–L66 | 论文方法的原始出处 | 核对 3 条 DOI、2 条 JMLR 正式记录，以及与正文方法有关的摘要或实现出处 |

[本次核查](LITERATURE_AUDIT_2026-12-19.md)列出 5 组页码差异和 6 组年份差异。46 条 DOI 与 Crossref 比对，另 2 条按中文期刊记录核对。L06、L13–L17 沿用原记录，未重新联机查阅。[条目台账](literature.json)逐篇保留核对范围和来源。下文数量均为对应阶段的记录。

## 12月19日　分区指标与低维可视化

本阶段完成时台账共 44 篇研究文献和 1 份技术资料。本次新增两条方法文献，核对范围为期刊书目信息和摘要。[方法对照](RELATED_WORK.md#分区一致性与投影图)和[英文稿](../paper/witw.tex)说明各自用途。

- [L43 原期刊记录](https://link.springer.com/article/10.1007/BF01908075)确认作者、年代、题名、卷页与 DOI。本文用同一组图像的图对总数独立复核调整兰德指数。
- [L44 JMLR 记录](https://www.jmlr.org/papers/v9/vandermaaten08a.html)确认两名作者、题名、年份、卷与页。保留 JMLR 页面对第 86 篇的编号。具体投影参数、保留率和停止次数来自本研究的运行记录。

## 12月14日　最后一轮灰度与学习目标对照

新增 L39–L42，台账共 42 篇论文和 1 份技术资料。[方法对照与原文](RELATED_WORK.md#灰度拉伸与对比学习目标)列明各项证据与用途。仅定向查阅下列部分。没有复现原文的训练、检测或分割实验。

- [L39 出版社](https://www.mdpi.com/2076-3417/12/1/123)的摘要、预处理、训练数据与第 4.1 节。网络发布日为 2021-12-23，按 2022 年第 12 卷第 1 期文章 123 著录。同时复查 L33 表 1 对气孔外观的描述。
- [L40 出版社](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/iet-ipr.2014.0716)的摘要、表 5 与相关讨论。相对分割准确率仅用于解释原文的任务。
- [L41 会议原文](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136860653.pdf)的摘要、命题 1 和 2、消融结果及图 4。区分无加权损失、正例加权变体与 L42 的去偏目标。L39–L41 均以 Crossref 核对署名、题名、年份、页码或文章号。
- [L42 会议条目](https://proceedings.neurips.cc/paper_files/paper/2020/hash/63c3ddcc7b23daa1e42dc41f9a44a873-Abstract.html)、论文引言与[会议导出](https://proceedings.neurips.cc/paper_files/paper/10459-/bibtex)。卷 33，页 8765–8775。网页列第二作者 Joshua W. Robinson，导出省略中间名首字母。沿用网页署名。

**12/13 定向复核空间注意力的学习目标。** 为[学习与特征审视](ATTENTION_LEARNING_REVIEW_2026-12-13.md)查阅 [L02 摘要与引言](https://arxiv.org/pdf/2112.11573)、[L05 式（3）与图 3](https://arxiv.org/pdf/1807.06521)、[L07 式（1）及算法 1](https://proceedings.mlr.press/v119/chen20j/chen20j.pdf)和 [L27 第 2.3–2.4 节](https://arxiv.org/pdf/2011.09157)。[方法对照](RELATED_WORK.md#空间门控如何学习)区分原文、本项目已用的方法和设想。四篇均已有正文引用，仅补充定向查阅记录，书目仍为 38 篇论文及 1 份技术资料。

**12/13 增补 L38。** [Holm 的期刊卷期目录](https://www.jstor.org/stable/i412579)列出第 6 卷第 2 期、第 65–70 页、作者和[论文稳定条目](https://www.jstor.org/stable/4615733)。[日本国立国会图书馆书目](https://ndlsearch.ndl.go.jp/en/books/R100000136-I1572543024862166272)用于交叉核对题名、年代和页码。校正步骤另对照 [R 文档](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html)及[实现](https://raw.githubusercontent.com/wch/r-source/trunk/src/library/stats/R/p.adjust.R)。只登记书目及方法核对。台账现有 38 篇论文和 1 份技术资料。[新比较](DEVELOPMENT_ATTENTION_SEEDS_PROTOCOL_2026-12-13.md)的二项尾概率另按[软件定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)对照，软件文档不计论文。

**12/12 追加 L37。** [Bouthillier 等的 MLSys 论文](https://proceedings.mlsys.org/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html)讨论算法比较的变异来源。以[会议导出](https://proceedings.mlsys.org/paper_files/paper/363-/bibtex)核对 2021 年第 3 卷 747–769 页，逐位比对[作者主页](https://bouthilx.github.io/publication/2021-04-07-accounting-for-variance)及会议条目的 16 人署名。定向查阅[会议论文](https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf)的摘要、PDF 第 2、8–10 页有关随机性和评价方法的段落。用于区分单次训练的更新步数和多次训练的波动。本项目没有复现文中五个案例，也未据此指定最低种子数。当时为 37 篇论文和 1 份技术资料。

**12/12 补充软件来源。** [RC-DEV-PRE](DEVELOPMENT_FROZEN_REFERENCE_2026-12-12.md)采用 L06 所述残差网络架构。权重枚举、三通道标准化与分类默认裁剪见 [TorchVision ResNet18 官方说明](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18)。项目使用 0.29.2 版本，保留完整画幅。模型文档单列在 L06 的实现记录与论文脚注中，书目条目数和原文查阅范围不变。

## 12月12日　全库书目复核及开发反馈的文献依据

本次按研究者提出的全库核查要求，将 L06 和 L13–L17 纳入书目复核，保留下列历史访问记录。该次核查涵盖 36 篇论文和 1 份 DICOM 技术资料。另核查术语表中的两条 ISO 目录和六页 TWI 网页。逐项来源、版本差异及可复算命令见[书目核查表](LITERATURE_AUDIT_2026-12-12.md)，本轮的六篇研究与实际任务见[方法对照](RELATED_WORK.md#焊缝形态空间加权与开发反馈)。

| 新增 | 本轮查阅范围 | 使用边界 |
|---|---|---|
| [L35 Nacereddine 等，2019](https://doi.org/10.1016/j.compind.2019.02.010) | 出版社可见摘要及实验节选、CRTI 摘要、Crossref 与 OpenAlex 书目。 | 核对先分割后分类、四类缺陷及八项几何特征。没有复现论文实验。 |
| [L36 Cawley 与 Talbot，2010](https://www.jmlr.org/papers/v11/cawley10a.html) | JMLR 条目、卷期目录、期刊 BibTeX、论文首页与摘要。 | 支持讨论模型选择偏差，保留原正式比较与开发分析的区分。 |

前四篇沿用 L01、L02、L07、L20。重新核对了任务设定和方法涉及的标签信息。以下日期所列条数和访问限制反映各轮当时的状态。

## 12月12日　局部方向一致性

新增 L33、L34，该轮台账有 34 篇研究文献及 1 份来源字段技术资料。已定向核对 MADet 出版社正文 §2.2、图 2、表 1 的射线形态与监督检测任务，以及 Zhang 等的结构张量定义与方向一致性度量。两篇分别为形态假设与算子设计提供依据。 [MADet](https://www.mdpi.com/1996-1944/18/15/3646) · [结构张量](https://link.springer.com/article/10.1186/1687-6180-2011-70) · [项目对照](RELATED_WORK.md#方向一致性与焊缝缺陷形态)

## 12月11日　局部梯度方向描述

新增 L32。该轮台账有32篇研究文献及1份来源字段技术资料。核对 Dalal 与 Triggs 作者稿第3节、图1和第6节的梯度方向、空间分格、局部对比归一以及行人检测任务。焊缝选区内的梯度幅值处理、相对空间格与融合权重属于本项目对照。原论文实验未复现。[作者稿](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf) · [项目方法对照](RELATED_WORK.md#局部梯度方向与同形位置对照)

## 12月11日　互为近邻谱聚类

新增 L31。该轮台账共31篇研究文献及1份来源字段技术资料。已核对 Springer 书目与 von Luxburg 作者稿第2.2、3.2、4及8.1节，覆盖互为近邻图的定义、对称归一化谱嵌入与图断连的影响。焊缝对照所用邻居数、连接权重和训练后查询指派按本项目方案登记。[出版社条目](https://doi.org/10.1007/s11222-007-9033-z) · [作者全文](https://arxiv.org/pdf/0711.0189) · [研究方法对照](RELATED_WORK.md#互为近邻与整图分簇)

## 12月11日　门控瓶颈卷积与局部学习

该轮台账共30篇研究文献及1份来源字段技术资料。新增公开会议文献L29和L30。复核SimCLR原文§5.1与表5关于损失温度的对照，并用L26原文§3–4和表1区分盲定位与一般语义分割。对应事实和用途见[门控卷积、温度与分割端点](RELATED_WORK.md#门控卷积温度与分割端点)。

| 条目 | 本轮定向核查 |
|---|---|
| L29 Liu 等，SCSegamba | CVF正文§3.2、§3.5、§4.1、图5与表4，Crossref书目和公开实现。区分低秩卷积的资源对照与加入GBC的分割对照。未运行作者网络或复现分割结果。[会议原文](https://openaccess.thecvf.com/content/CVPR2025/papers/Liu_SCSegamba_Lightweight_Structure-Aware_Vision_Mamba_for_Crack_Segmentation_in_Structures_CVPR_2025_paper.pdf) · [公开实现](https://github.com/Karl1109/SCSegamba/blob/cc74c4606f03bc308b1ef1c07ef6229f9123c519/models/GBC.py#L9-L67) |
| L30 Hamilton 等，STEGO | ICLR会议稿摘要、§3.1、§4.1–4.2和作者项目页，核对预训练局部对应、聚类分支与像素参考的用途。未下载权重或复现实验。[会议稿](https://arxiv.org/pdf/2203.08414) · [项目页](https://mhamilton.net/stego.html) |

## 12月9日　缺陷细节与类别聚类

当日共有28篇研究文献及1份来源字段技术资料。该轮新增 L25–L28，定向核对 L02、L07、L20。工业异常类型聚类的分数、焊缝分割与自然图像方法的证据按任务列在[局部表征对照](RELATED_WORK.md#局部细节与缺陷类型聚类)。阅读范围见下表。

## 11月30日　网络实现与来源字段

11/30定向核对技术资料STD01的检查、序列、实例及源图引用，用于解释TIFF内嵌采集记录。当日台账有24篇研究文献和1份技术资料。 [DICOM PS3.3 2024d](https://dicom.nema.org/medical/dicom/2024d/output/chtml/part03/PS3.3.html) · [字段与实测对照](SOURCE_SURVEY_2026-11-30.md#历史路径与高相似对复核)

11/30网络实现定向核对L05第3节公式(3)及图3、L07第2.1节公式(1)及算法1。对应空间门控、双向NT-Xent和投影前特征接口，详见公开代码、实现报告和稿件。沿用原有两个引用键，台账共24条。 [CBAM原文](https://arxiv.org/pdf/1807.06521) · [SimCLR原文](https://proceedings.mlr.press/v119/chen20j/chen20j.pdf) · [网络实施报告](NETWORK_IMPLEMENTATION_2026-11-30.md)

## 讲稿背景与创新定位增补

本轮L01核对出版社搜索提取中的摘要及训练段落，页面直开返回403；确认其二分类任务、通道/空间注意力对照与两类特征簇分析。L02重新读取arXiv摘要，核对异常类型聚类、预训练局部特征加权及无监督/正常标签辅助两种权重设置。两项均为定向复核，未新增全文精读记录或论文条目。

讲稿和README据此将拟贡献定位于固定更新预算下的规模配对、共同拟合集与整体/缺陷子集评价。对应台账和相关工作表已更新；已有书目及稿件包含这两项引用，无须新增引用键。本轮未重新访问L06、L13–L17，原条目保持不变。

## 导师验收汇报的原理复核

本轮为README与汇报稿核对方法说明：L05重新读取arXiv摘要，确认通道/空间注意力及与特征相乘的表述，CVF页面返回403；L07读取PMLR页面和原文§2.1、公式(1)、Algorithm 1，核对双视图、正负对及投影头与表征的区分。两项均为定向复核，既有阅读记录保留，台账总数仍为24条。

本轮有一项操作偏差：误向约定不再访问的L06发出CVF页面请求，服务器返回403，未取得正文或新增内容；随后停止继续请求。L06及L13–L17的原台账条目保持原样，L13–L17未重新访问。下方各轮访问说明为相应历史记录。

> 2026-11-29早先一次更新仅修改L01的本研究关系以反映源标签辅助筛选和图像无标签学习；该轮未改变阅读深度。后续训练段落复核另列于下方。受限的L06、L13–L17未重新访问。

> 2026-11-29后续方案讨论：另定向复核L07的§2.1、公式(1)、Algorithm 1及§2.3，确认无标签预训练和有标签线性评价的阶段区别；未重新全文精读或核查全部实验。A02复核深度仍为官方目录/摘要，ISO主站直开403，官方委员会镜像可打开。对应记录、对照表和[排除方案评估](SCREENING_SCOPE_OPINION_2026-11-29.md)同步更新；未访问L06、L13–L17。

11月29日共24条完成基础整理：v0.7设计阶段的20条保留，同日较早的分区与类别构成复核新增L21–L24；本次汇报复核未新增条目。若某项原文尚未核验，台账保留“待核”；基础整理完成不代表全文精读、结果已独立复现或所有数据可下载。

| 编号 | 文献 | 整理状态 | 可核验的阅读/访问深度 |
|---|---|---|---|
| L01 | [On the effect of the attention mechanism for automatic welding defects detection based on deep learning](https://doi.org/10.1016/j.eswa.2025.126386) | 已完成基础整理 | 本地全文已读；Crossref 元数据 HTTP 200；出版社/DOI 浏览访问受限 |
| L02 | [Anomaly Clustering: Grouping Images into Coherent Clusters of Anomaly Types](https://arxiv.org/abs/2112.11573) | 已完成基础整理 | 官方会议页与全文已核对；PDF HTTP 200 |
| L03 | [RIAWELC: A Novel Dataset of Radiographic Images for Automatic Weld Defects Classification](https://doi.org/10.53375/ijecer.2023.320) | 已完成基础整理 | 期刊页及 5 页 PDF 经 web 打开；本机 urllib 证书错误另记 |
| L04 | [Automated Weld Defect Detection in Radiographic Images Using Normalizing Flows](https://www.mdpi.com/2075-1702/13/9/836) | 已完成基础整理 | 出版社 HTML 全文已打开；PDF 链接工具失败 |
| L05 | [CBAM: Convolutional Block Attention Module](https://arxiv.org/abs/1807.06521) | 已完成基础整理 | arXiv 摘要及全文已读；PDF 已下载 |
| L06 | [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) | 已完成基础整理 | arXiv 元数据/摘要已核对；不引用未核查的实验数值 |
| L07 | [A Simple Framework for Contrastive Learning of Visual Representations](https://proceedings.mlr.press/v119/chen20j.html) | 已完成基础整理 | PMLR 与 arXiv 全文已核对；PDF HTTP 200 |
| L08 | [Momentum Contrast for Unsupervised Visual Representation Learning](https://arxiv.org/abs/1911.05722) | 已完成基础整理 | arXiv/CVF 信息与全文已核对；PDF HTTP 200 |
| L09 | [Unsupervised Deep Embedding for Clustering Analysis](https://proceedings.mlr.press/v48/xieb16.html) | 已完成基础整理 | PMLR 元数据及全文已核对；PDF HTTP 200 |
| L10 | [Deep Clustering for Unsupervised Learning of Visual Features](https://arxiv.org/abs/1807.05520) | 已完成基础整理 | arXiv 全文已核对；PDF HTTP 200 |
| L11 | [Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup](https://aclanthology.org/2021.repl4nlp-1.31/) | 已完成基础整理 | ACL 元数据及 6 页全文已核对；PDF HTTP 200 |
| L12 | [An expert knowledge-empowered CNN approach for welding radiographic image recognition](https://research.polyu.edu.hk/en/publications/an-expert-knowledge-empowered-cnn-approach-for-welding-radiograph/) | 已完成基础整理 | 2026-11-23 当前浏览器经机构权限打开出版社全文，核对 §3.1、§3.3、§4.1 和表 3/4；非逐字全文精读。先前自动网页访问受限。 |
| L13 | [Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere](https://proceedings.mlr.press/v119/wang20k.html) | 已完成基础整理 | PMLR 原始元数据、摘要和 BibTeX 已打开；尚未精读全文 |
| L14 | [Sanity Checks for Saliency Maps](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html) | 已完成基础整理 | NeurIPS 官方摘要和作者/会议元数据已打开；尚未精读全文 |
| L15 | [Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780) | 已完成基础整理 | 作者 arXiv 摘要、作者与关联期刊 DOI 已打开；尚未精读全文 |
| L16 | [Interpretable Explanations of Black Boxes by Meaningful Perturbation](https://arxiv.org/abs/1704.03296) | 已完成基础整理 | CVF 直开返回 403；作者 arXiv 元数据、摘要与关联 DOI 已打开；尚未精读全文 |
| L17 | [Information Theoretic Measures for Clusterings Comparison: Variants, Properties, Normalization and Correction for Chance](https://jmlr.org/papers/v11/vinh10a.html) | 已完成基础整理 | JMLR 官方作者、卷页、摘要已打开；尚未精读全文；未核实 DOI/arXiv |
| L18 | [A weld defect segmentation framework based on visual self-supervised learning](https://doi.org/10.1080/10589759.2025.2595520) | 已完成基础整理 | 2026-11-23 用户协助机构访问后出版社页面显示 Full access；核对 §3.1、§3 分割损失、§4.1–4.2 及作者 RTWD.md；非逐字全文精读。此前自动访问 403。 |
| L19 | [An unsupervised welding quality detection method based on high-quality condition-guided diffusion reconstruction](https://doi.org/10.1016/j.jmapro.2026.01.059) | 已完成基础整理 | 2026-11-23 当前浏览器经机构权限打开出版社全文；核对 §3.1–3.5 与表 1–3；非逐字全文精读。此前自动网页访问 403。 |
| L20 | [AnomalyNCD: Towards Novel Anomaly Class Discovery in Industrial Scenarios](https://arxiv.org/abs/2410.14379) | 已完成基础整理 | 定向核查摘要、§3.1–3.3、§4.1、附录F/Table 9及官方README，非逐字全文精读 |
| L21 | [Deep convolutional neural network for weld defect classification in radiographic images](https://pmc.ncbi.nlm.nih.gov/articles/PMC11079250/) | 已完成基础整理 | PMC正文§2.1–2.3、Table 1/2；四类含正常、平衡开发池和五折；非全文精读 |
| L22 | [Weld-CNN](https://journals.sagepub.com/doi/abs/10.1177/16878132251341615) | 已完成基础整理 | 出版社正文摘要及索引Experimental setup/Table 2；再次定位超时；非全文精读 |
| L23 | [WELD-DETR](https://www.mdpi.com/1424-8220/25/22/7024) | 已完成基础整理 | 出版社§3.1、类别加权式(11)和元数据；PMC直开验证码；非全文精读 |
| L24 | [Deep Learning-Based Automated Detection of Welding Defects in Pressure Pipeline Radiograph](https://www.mdpi.com/2079-6412/15/7/808) | 已完成基础整理 | 出版社§4.2–4.3、§5.3和Table 2；七类分组、9∶1和正常测试图像；非全文精读 |
| L25 | [Tyystjärvi 等，航空焊缝数字射线检测](https://doi.org/10.1007/s40194-022-01257-w) | 定向整理 | 出版社正文 §2.4–2.6，核对像素级分割、重叠滑窗、形状和邻近关系后处理 |
| L26 | [Ardelean 与 Weyrich，纹理异常盲定位与聚类](https://arxiv.org/abs/2404.12246) | 定向整理 | CVPR Workshops 2024 正文 §3–4、表1，核对局部描述、数据范围和 ARI |
| L27 | [Wang 等，DenseCL](https://arxiv.org/abs/2011.09157) | 定向整理 | CVPR 2021 正文 §2.3–2.4 与表4，区分局部对比预训练与下游有标签任务 |
| L28 | [Lee 等，UniFormaly](https://doi.org/10.1016/j.patcog.2025.111820) | 定向整理 | 出版社书目及作者公开 v2 §5、表8，核对已知正常样本的用途和图块汇聚结果 |

当时按用户要求停止主动访问 L06、L13–L17。其历史记录中只核对摘要/元数据的部分不更改为全文精读。L12、L18、L19 通过当前浏览器机构/用户协助获得正文，只核对指定段落和表格，权限可能随登录状态与订阅变化。

L18 作者仓库列有下载链接，但本次未验证下载与许可；用户提供的论文 PDF 和机构订阅全文不上传至公开 GitHub。

## 2026-11-27标注术语资料补充

新增A01–A08专门资料登记，见[术语资料对照表](ANNOTATION_REFERENCES.md)与[机器台账](annotation_sources.json)。ISO两条仅核对官方目录/摘要；TWI相关段落或官网搜索提取按实际访问记录，未称标准全文审读或数据集适用性已确认。L01–L19论文记录、编号与阅读深度保持原样，本次未访问L06、L13–L17。

## 2026-11-29 v0.7任务设计定向核查

L02核对§3.1–3.2.2及§4 Protocol，区分无监督/正常标签权重与传导式评价；L09核对§3、§3.1的软分配/KL目标；L10核对§3.2聚类伪标签更新。CVF部分PDF直开403，L02/L10转作者arXiv正文，L09使用PMLR原文。均未重新逐字精读全文。

新增L20 AnomalyNCD（CVPR 2025）：官方会议元数据由搜索提取，CVF HTML/PDF直开403；arXiv正文和作者官方README可读。核对摘要、§3.1–3.3、§4.1及附录F/Table 9，同时登记默认辅助有标签异常集和无该集版本。没有安装、MPS移植、数据/权重下载或结果复现。


L06、L13–L17保持原记录且未访问。分类术语/工业验收资料保留历史访问记录，按研究者说明不作为本次算法研究启动条件。文献登记、相关工作表、书目与稿件中的相关背景同步更新。

## 2026-11-29分区比例与类别构成讨论

定向对照10篇焊缝射线研究：L01、L03、L04、L12、L18、L19及新增L21–L24。L01本轮核对出版社索引中的训练段落，页面直开403；L03打开期刊PDF摘要，并从官方索引核对Table I附近65/25/10文字，后续定位超时；L04读取§4.1–4.3和表格。L12本轮只核对作者机构摘要，未新增实验数值。L18核对出版社摘要及作者RTWD说明；L19核对出版社索引摘要和方法片段，未重核此前所有实验章节。既有阅读记录保留，新增访问不冒称全文重读。

详细人群、比例、来源口径及两处表格一致性问题见[类别构成复核](SPLIT_CLASS_COMPOSITION_REVIEW_2026-11-29.md)。本轮未访问L06、L13–L17，没有安装作者代码、下载数据集或复现实验。
