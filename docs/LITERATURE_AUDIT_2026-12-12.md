# 2026-12-12 文献与引用复核

[研究台账](literature.json)与 [BibTeX](../paper/references.bib) 均含 **37 篇论文及 1 份 DICOM 技术资料**。[正文](../paper/main.tex)实际引用 27 篇论文及该技术资料。另有 8 项焊接术语资料单独登记。此次逐项核对后，全部论文均能定位到相符的出版记录，未发现虚构条目。文献存在、访问全文、核验实验细节与复现实验分别记录。

## 核查过程

12/12 的训练步数对照补入 L37。会议条目与作者主页的题名和 16 名作者署名顺序相符，卷号及页码来自会议导出。只新增这篇论文，原 36 篇的在线查阅范围沿用下列初查记录。新增条目的使用范围见[方法对照](RELATED_WORK.md#焊缝形态空间加权与开发反馈)。

1. 由标识找原文。23 篇已登记 DOI 的论文逐条对照 Crossref 和 OpenAlex 的题名、作者顺序及年份，结合出版页面核对卷期、文章号或会议页码。两家索引可共享上游数据。初次核查的其他 13 篇按会议、期刊记录和相应预印本或期刊导出数据核对。引用年份按所引版本记录。
2. 由稿件反查。将原有条目和本次新增的 L35、L36 从 BibTeX 反查至台账，检查题名、作者、年份、标识、引用键和实际排出的文献。检查同一研究的出版版与预印本，避免重复计篇。未因书目核对而提高原有阅读深度。
3. 核查引用用途。重新对照[六篇讨论文献](RELATED_WORK.md#焊缝形态空间加权与开发反馈)，区分监督二分类、局部分割后分类、异常类别发现和整图聚类。此前单独保留的 L06、L13–L17 依本次全库请求一并复查。
4. 23 个 DOI 的 OpenAlex 记录中撤稿标记均为假。该项反映查询时索引状态，覆盖范围限于这 23 条。其余文献没有据此作撤稿判断。原始网页、论文和检索缓存未纳入公开仓库。

## 版本与修订

- L16 的预印本署名为 Ruth Fong，[会议首页](https://openaccess.thecvf.com/content_ICCV_2017/papers/Fong_Interpretable_Explanations_of_ICCV_2017_paper.pdf)和 DOI 登记为 Ruth C. Fong。书目采用会议署名和 IEEE 登记页码。
- L27 的 [CVF 会议录](https://openaccess.thecvf.com/content/CVPR2021/html/Wang_Dense_Contrastive_Learning_for_Self-Supervised_Visual_Pre-Training_CVPR_2021_paper.html)列 3024–3033，[IEEE 的 DOI 登记](https://api.crossref.org/works/10.1109/CVPR46437.2021.00304)列 3023–3032。保留原 CVF 页码，两者指向同一研究。
- L28 的 OpenAlex 记录年份为 2025，[期刊第 169 卷](https://www.sciencedirect.com/science/article/pii/S0031320325004807)为 2026 年 1 月。主书目按期刊年份，讨论表 8 时明确为作者稿 v2。L18 采用有出版日期证据的在线版。
- L32 的 DOI 记录未给出可用的 issued 年份，IEEE 会议名和 OpenAlex 均指向 2005 年，作者稿首页给出两位全名。L34 的[出版社页面](https://link.springer.com/article/10.1186/1687-6180-2011-70)按中文姓在前显示三位作者，索引的姓名字段分拆次序不同。沿用三人的完整姓名和论文所列顺序，保留 BibTeX 的姓、名分栏。
- 原 L01–L17 由通用条目改为期刊或会议条目，补全可查的卷期及页码。L22 补卷期及文章号，L25 补期号。L17、L36 使用 JMLR 自有条目，未补写推测的 DOI。历史核查说明见[访问记录](LITERATURE_ACCESS.md)。

## 逐条证据

表中“引用”指本版稿件。未引用的论文仍保留在文献库。具体阅读范围见各项台账中的原核查记录。正文中的不同数据来源及其适用范围需逐项说明。

| 编号 | 研究及所引版本 | 引用 | 核对入口 | 核对事项 |
|---|---|---|---|---|
| L01 | On the effect of the attention mechanism for automatic welding defects detection based on deep learning · Expert Systems with Applications 268, 126386 | 是 | [出版记录](https://www.sciencedirect.com/science/article/abs/pii/S0957417425000089) · [Crossref](https://api.crossref.org/works/10.1016/j.eswa.2025.126386) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1016/j.eswa.2025.126386) | 监督二分类，注意力比较与训练组成 |
| L02 | Anomaly Clustering: Grouping Images into Coherent Clusters of Anomaly Types · WACV 2023, 5479–5490 | 是 | [出版记录](https://openaccess.thecvf.com/content/WACV2023/html/Sohn_Anomaly_Clustering_Grouping_Images_Into_Coherent_Clusters_of_Anomaly_Types_WACV_2023_paper.html) · [arXiv](https://arxiv.org/abs/2112.11573) | WACV 2023 版，局部特征权重及正常样本先验 |
| L03 | RIAWELC: A Novel Dataset of Radiographic Images for Automatic Weld Defects Classification · International Journal of Electrical and Computer Engineering Research 3(1), 13–17 | 是 | [出版记录](https://doi.org/10.53375/ijecer.2023.320) · [Crossref](https://api.crossref.org/works/10.53375/ijecer.2023.320) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.53375/ijecer.2023.320) | 期刊卷期、作者及页码 |
| L04 | Automated Weld Defect Detection in Radiographic Images Using Normalizing Flows · Machines 13(9), 836 | 是 | [出版记录](https://www.mdpi.com/2075-1702/13/9/836) · [Crossref](https://api.crossref.org/works/10.3390/machines13090836) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.3390/machines13090836) | 期刊卷期和文章号 |
| L05 | CBAM: Convolutional Block Attention Module · ECCV 2018, 3–19 | 是 | [出版记录](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Sanghyun_Woo_Convolutional_Block_Attention_ECCV_2018_paper.php) · [arXiv](https://arxiv.org/abs/1807.06521) | ECVA 会议版页码，姓名采用首页顺序 |
| L06 | Deep Residual Learning for Image Recognition · CVPR 2016, 770–778 | 是 | [出版记录](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) · [arXiv](https://arxiv.org/abs/1512.03385) | CVF 会议版与预印本 |
| L07 | A Simple Framework for Contrastive Learning of Visual Representations · ICML 2020, PMLR 119, 1597–1607 | 是 | [出版记录](https://proceedings.mlr.press/v119/chen20j.html) · [arXiv](https://arxiv.org/abs/2002.05709) | PMLR 119，训练与评价阶段分开 |
| L08 | Momentum Contrast for Unsupervised Visual Representation Learning · CVPR 2020, 9729–9738 | 否 | [出版记录](https://openaccess.thecvf.com/content_CVPR_2020/html/He_Momentum_Contrast_for_Unsupervised_Visual_Representation_Learning_CVPR_2020_paper.html) · [arXiv](https://arxiv.org/abs/1911.05722) | CVF 会议版与预印本 |
| L09 | Unsupervised Deep Embedding for Clustering Analysis · ICML 2016, PMLR 48, 478–487 | 是 | [出版记录](https://proceedings.mlr.press/v48/xieb16.html) · [arXiv](https://arxiv.org/abs/1511.06335) | PMLR 48，页码 478–487 |
| L10 | Deep Clustering for Unsupervised Learning of Visual Features · ECCV 2018, 132–149 | 是 | [出版记录](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Mathilde_Caron_Deep_Clustering_for_ECCV_2018_paper.php) · [arXiv](https://arxiv.org/abs/1807.05520) | ECVA 会议版页码 |
| L11 | Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup · RepL4NLP 2021, 316–321 | 否 | [出版记录](https://aclanthology.org/2021.repl4nlp-1.31/) · [Crossref](https://api.crossref.org/works/10.18653/v1/2021.repl4nlp-1.31) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.18653/v1/2021.repl4nlp-1.31) | ACL Anthology 会议录 |
| L12 | An expert knowledge-empowered CNN approach for welding radiographic image recognition · Advanced Engineering Informatics 56, 101963 | 否 | [出版记录](https://www.sciencedirect.com/science/article/pii/S1474034623000915) · [Crossref](https://api.crossref.org/works/10.1016/j.aei.2023.101963) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1016/j.aei.2023.101963) | 出版条目，原机构链接访问受限 |
| L13 | Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere · ICML 2020, PMLR 119, 9929–9939 | 否 | [出版记录](https://proceedings.mlr.press/v119/wang20k.html) · [arXiv](https://arxiv.org/abs/2005.10242) | PMLR 119，页码 9929–9939 |
| L14 | Sanity Checks for Saliency Maps · NeurIPS 2018, volume 31 | 否 | [出版记录](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html) · [arXiv](https://arxiv.org/abs/1810.03292) | NeurIPS 第 31 卷 |
| L15 | Shortcut Learning in Deep Neural Networks · Nature Machine Intelligence 2(11), 665–673 | 否 | [作者稿](https://arxiv.org/abs/2004.07780) · [Crossref](https://api.crossref.org/works/10.1038/s42256-020-00257-z) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1038/s42256-020-00257-z) · [arXiv](https://arxiv.org/abs/2004.07780) | 期刊卷期和页码，作者稿另列 |
| L16 | Interpretable Explanations of Black Boxes by Meaningful Perturbation · ICCV 2017, 3449–3457 (IEEE) | 否 | [出版记录](https://openaccess.thecvf.com/content_ICCV_2017/papers/Fong_Interpretable_Explanations_of_ICCV_2017_paper.pdf) · [Crossref](https://api.crossref.org/works/10.1109/ICCV.2017.371) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1109/ICCV.2017.371) · [arXiv](https://arxiv.org/abs/1704.03296) | 会议首页为 Ruth C. Fong，页码按 IEEE 登记 |
| L17 | Information Theoretic Measures for Clusterings Comparison: Variants, Properties, Normalization and Correction for Chance · JMLR 11(95), 2837–2854 | 否 | [出版记录](https://jmlr.org/papers/v11/vinh10a.html) · [期刊导出](https://www.jmlr.org/papers/v11/vinh10a.bib) | JMLR 11(95) 及期刊导出 |
| L18 | A weld defect segmentation framework based on visual self-supervised learning · Nondestructive Testing and Evaluation, online 27 November 2025 | 否 | [出版记录](https://www.tandfonline.com/doi/full/10.1080/10589759.2025.2595520) · [Crossref](https://api.crossref.org/works/10.1080/10589759.2025.2595520) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1080/10589759.2025.2595520) | 采用 2025 年在线发表时间 |
| L19 | An unsupervised welding quality detection method based on high-quality condition-guided diffusion reconstruction · Journal of Manufacturing Processes 160, 429–441 | 否 | [出版记录](https://www.sciencedirect.com/science/article/pii/S1526612526000794) · [Crossref](https://api.crossref.org/works/10.1016/j.jmapro.2026.01.059) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1016/j.jmapro.2026.01.059) | 第 160 卷，429–441 页 |
| L20 | AnomalyNCD: Towards Novel Anomaly Class Discovery in Industrial Scenarios · CVPR 2025, 4755–4765 | 是 | [出版记录](https://openaccess.thecvf.com/content/CVPR2025/html/Huang_AnomalyNCD_Towards_Novel_Anomaly_Class_Discovery_in_Industrial_Scenarios_CVPR_2025_paper.html) · [arXiv](https://arxiv.org/abs/2410.14379) | 会议版和预印本，区分辅助标注条件 |
| L21 | Deep convolutional neural network for weld defect classification in radiographic images · Heliyon 10(9), e30590 | 是 | [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11079250/) · [Crossref](https://api.crossref.org/works/10.1016/j.heliyon.2024.e30590) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1016/j.heliyon.2024.e30590) | PMC 期刊记录和文章号 |
| L22 | Weld-CNN: Advancing non-destructive testing with a hybrid deep learning model for weld defect detection · Advances in Mechanical Engineering 17(5), 16878132251341615 | 是 | [出版记录](https://journals.sagepub.com/doi/10.1177/16878132251341615) · [Crossref](https://api.crossref.org/works/10.1177/16878132251341615) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1177/16878132251341615) | 第 17 卷第 5 期，采用期刊作者顺序 |
| L23 | WELD-DETR: A Real-Time Welding Defect Detection Framework with Multi-Scale Feature Fusion and Multi-Kernel Perception Optimization · Sensors 25(22), 7024 | 是 | [出版记录](https://www.mdpi.com/1424-8220/25/22/7024) · [Crossref](https://api.crossref.org/works/10.3390/s25227024) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.3390/s25227024) | 第 25 卷第 22 期和文章号 |
| L24 | Deep Learning-Based Automated Detection of Welding Defects in Pressure Pipeline Radiograph · Coatings 15(7), 808 | 是 | [出版记录](https://www.mdpi.com/2079-6412/15/7/808) · [Crossref](https://api.crossref.org/works/10.3390/coatings15070808) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.3390/coatings15070808) | 第 15 卷第 7 期和文章号 |
| L25 | Automated defect detection in digital radiography of aerospace welds using deep learning · Welding in the World 66, 643–671 | 是 | [出版记录](https://link.springer.com/article/10.1007/s40194-022-01257-w) · [Crossref](https://api.crossref.org/works/10.1007/s40194-022-01257-w) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1007/s40194-022-01257-w) | Springer 期刊记录和页码 |
| L26 | Blind Localization and Clustering of Anomalies in Textures · CVPR Workshops (VAND), 3900–3909 | 是 | [出版记录](https://openaccess.thecvf.com/content/CVPR2024W/VAND/html/Ardelean_Blind_Localization_and_Clustering_of_Anomalies_in_Textures_CVPRW_2024_paper.html) · [Crossref](https://api.crossref.org/works/10.1109/CVPRW63382.2024.00394) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1109/CVPRW63382.2024.00394) · [arXiv](https://arxiv.org/abs/2404.12246) | CVPR Workshops，非主会论文 |
| L27 | Dense Contrastive Learning for Self-Supervised Visual Pre-Training · CVPR 2021（CVF论文集页码3024–3033） | 是 | [出版记录](https://openaccess.thecvf.com/content/CVPR2021/html/Wang_Dense_Contrastive_Learning_for_Self-Supervised_Visual_Pre-Training_CVPR_2021_paper.html) · [Crossref](https://api.crossref.org/works/10.1109/CVPR46437.2021.00304) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1109/CVPR46437.2021.00304) · [arXiv](https://arxiv.org/abs/2011.09157) | 采取 CVF 会议录页码，见下文差异 |
| L28 | UniFormaly: Towards task-agnostic unified framework for visual anomaly detection · Pattern Recognition 169, 111820 | 是 | [出版记录](https://www.sciencedirect.com/science/article/pii/S0031320325004807) · [Crossref](https://api.crossref.org/works/10.1016/j.patcog.2025.111820) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1016/j.patcog.2025.111820) · [arXiv](https://arxiv.org/abs/2307.12540v2) | 按期刊 2026 年卷期引用，表 8 单列作者稿版本 |
| L29 | SCSegamba: Lightweight Structure-Aware Vision Mamba for Crack Segmentation in Structures · CVPR 2025, 29406–29416 | 是 | [出版记录](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_SCSegamba_Lightweight_Structure-Aware_Vision_Mamba_for_Crack_Segmentation_in_Structures_CVPR_2025_paper.html) · [Crossref](https://api.crossref.org/works/10.1109/CVPR52734.2025.02738) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1109/CVPR52734.2025.02738) · [arXiv](https://arxiv.org/abs/2503.01113) | CVF 会议版与预印本 |
| L30 | Unsupervised Semantic Segmentation by Distilling Feature Correspondences · ICLR 2022 | 是 | [ICLR 会议稿](https://openreview.net/pdf?id=SaKO6z6Hl0c) · [arXiv](https://arxiv.org/abs/2203.08414) | 核对 ICLR 会议稿首页与预印本 |
| L31 | A tutorial on spectral clustering · Statistics and Computing 17(4):395–416 | 是 | [出版记录](https://doi.org/10.1007/s11222-007-9033-z) · [Crossref](https://api.crossref.org/works/10.1007/s11222-007-9033-z) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1007/s11222-007-9033-z) · [arXiv](https://arxiv.org/abs/0711.0189) | 期刊版和作者稿，保留姓氏前缀 von |
| L32 | Histograms of Oriented Gradients for Human Detection · CVPR 2005, vol. 1, 886–893 | 是 | [出版记录](https://ieeexplore.ieee.org/abstract/document/1467360/) · [作者稿](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf) · [Crossref](https://api.crossref.org/works/10.1109/CVPR.2005.177) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1109/CVPR.2005.177) | 作者稿核对全名，会议年见 IEEE 和 OpenAlex |
| L33 | MADet: A Multi-Dimensional Feature Fusion Model for Detecting Typical Defects in Weld Radiographs · Materials 18(15):3646 | 是 | [出版记录](https://doi.org/10.3390/ma18153646) · [Crossref](https://api.crossref.org/works/10.3390/ma18153646) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.3390/ma18153646) | 期刊文章号 3646 |
| L34 | Complementary tensor-driven image coherence diffusion for oriented structure enhancement · EURASIP Journal on Advances in Signal Processing 2011:70 | 是 | [出版记录](https://doi.org/10.1186/1687-6180-2011-70) · [Crossref](https://api.crossref.org/works/10.1186/1687-6180-2011-70) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1186/1687-6180-2011-70) | 出版页依次署名 Zhang Hong-mei、Wan Ming-xi、Bian Zheng-zhong，见下文 |
| L35 | Unsupervised weld defect classification in radiographic images using multivariate generalized Gaussian mixture model with exact computation of mean and shape parameters · Computers in Industry 108, 132–149 | 是 | [出版记录](https://www.sciencedirect.com/science/article/abs/pii/S0166361518305967) · [CRTI](https://library.crti.dz/jr2606/abstract) · [Crossref](https://api.crossref.org/works/10.1016/j.compind.2019.02.010) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1016/j.compind.2019.02.010) | 摘要及实验节选，分割后四类无监督分类 |
| L36 | On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation · Journal of Machine Learning Research 11(70), 2079–2107 | 是 | [出版记录](https://www.jmlr.org/papers/v11/cawley10a.html) · [期刊导出](https://www.jmlr.org/papers/v11/cawley10a.bib) | JMLR 11(70) 与期刊导出，模型选择偏差 |
| L37 | Accounting for Variance in Machine Learning Benchmarks · Proceedings of Machine Learning and Systems 3, 747–769 | 是 | [会议条目](https://proceedings.mlsys.org/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html) · [会议导出](https://proceedings.mlsys.org/paper_files/paper/363-/bibtex) · [作者主页](https://bouthilx.github.io/publication/2021-04-07-accounting-for-variance) · [会议论文](https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf) | 比较训练流程的变异来源，区分训练时长和独立重复 |

## 术语及技术资料

下列资料单独说明。STD01 用于辨认来源字段。A01–A08 登记在[术语表](ANNOTATION_REFERENCES.md)，不计入 37 篇论文，也不构成数据集采用某项工业标准的证据。ISO 的核查限于公开目录及摘要。

| 编号 | 来源 | 本次核对 |
|---|---|---|
| STD01 | [DICOM PS3.3 2024d: Information Object Definitions](https://dicom.nema.org/medical/dicom/2024d/output/chtml/part03/PS3.3.html) | DICOM 固定版本目录及标题，稿件引用 |
| A01 | [ISO 6520-1:2007 — Welding and allied processes — Classification of geometric imperfections in metallic materials — Part 1: Fusion welding](https://www.iso.org/standard/40229.html) | ISO 官方目录和版本 |
| A02 | [ISO 10675-1:2021 — Non-destructive testing of welds — Acceptance levels for radiographic testing — Part 1: Steel, nickel, titanium and their alloys](https://www.iso.org/standard/79616.html) | ISO 官方目录和版本 |
| A03 | [Porosity in Welding - Defects / Imperfections in Welds](https://www.twi-global.com/technical-knowledge/job-knowledge/defects-imperfections-in-welds-porosity-042) | TWI 官网标题和主题 |
| A04 | [Weld defects/imperfections in welds - lack of sidewall and inter-run fusion](https://www.twi-global.com/technical-knowledge/job-knowledge/weld-defects-imperfections-in-welds-lack-of-sidewall-and-inter-run-fusion-041) | TWI 官网标题和主题 |
| A05 | [Weld Defects / Imperfections - Incomplete Root Fusion or Penetration](https://www.twi-global.com/technical-knowledge/job-knowledge/weld-defects-imperfections-incomplete-root-fusion-or-penetration-040) | TWI 官网标题和主题 |
| A06 | [A general review of geometric shape imperfections - types and causes - Part 1](https://www.twi-global.com/technical-knowledge/job-knowledge/a-general-review-of-geometric-shape-imperfections-types-and-causes-part-1-067) | TWI 官网标题和主题 |
| A07 | [A general review of the causes and acceptance of shape imperfections - Part 2](https://www.twi-global.com/technical-knowledge/job-knowledge/a-general-review-of-the-causes-and-acceptance-of-shape-imperfections-part-2-068?vAction=swpTextOnly) | TWI 官网标题和主题 |
| A08 | [What is hot cracking (solidification cracking)?](https://www.twi-global.com/technical-knowledge/faqs/faq-what-is-hot-cracking-solidification-cracking) | TWI 官网标题和主题 |

## 复查方法

在仓库根目录执行下列命令。第一条只用 Python 标准库检查内部一致性。第二条访问 Crossref 复查当前 DOI 登记，网络可用性和上游数据可能改变。编译后追加检查稿件实际排出的引用键。脚本不判断论文结论是否可信。

```sh
python3 -I -S scripts/verify_literature.py
python3 -I -S scripts/verify_literature.py --crossref
(cd paper && latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex)
python3 -I -S scripts/verify_literature.py --compiled
```
