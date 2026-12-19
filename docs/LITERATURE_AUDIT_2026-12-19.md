# 12 月 19 日 · 文献核对及中英文稿引用去向

[逐篇索引 PDF](../paper/reference-guide.pdf) · [逐篇对照 CSV](witw_20261219/reference-index.csv) · [项目总库](../paper/references.bib) · [两版稿件共用的 BibTeX](../paper/witw-references.bib) · [中文稿](../paper/witw-zh.pdf) · [英文稿](../paper/witw.pdf)

**项目库中现有 66 篇研究文献和 1 份技术资料。中英文期刊稿均引用 41 篇论文。** 这次补入总库的 22 篇中，15 篇用于正文，7 篇保留为备查资料。上版已引用的 14 篇全部保留，另从旧库补引 12 篇。两版正文第 2 页增加任务与方法对照，第 15–17 页按首次引用顺序列出文献。

## 逐份追溯

各稿共用文献，以下各行不能相加。原稿编号、项目编号和本稿引文序号分别保留。例如 11 月报告第 2 条是 L45，在本稿中为第 5 条。

| 核查对象 | 原记录 | 本稿引用 | 核对结果 |
|---|---:|---:|---|
| v0.4 早期骨架 | 6 | 5 | 按旧编号依次为 L07、L06、L02、L17、L01、L05。L17 留作互信息指标的理论资料 |
| [上版总库](https://github.com/JTR892/30-/blob/7b4f16624e4fe67d41f3fb9dbcffccea73448d4a/paper/references.bib) | 45 | 26 | 回查本地可见 Git 历史，各版合并得到相同的 45 个键。本次没有删除或重命名旧键 |
| [原 LaTeX 长稿](../paper/main.tex) | 33 | 22 | 原稿实际引用 32 篇论文及 STD01。另有 11 条只出现在长稿，详见下表 |
| [12 月 15 日中文审读稿](../paper/boundary.tex) | 9 | 9 | 9 条均收录 |
| [上一版期刊稿](https://github.com/JTR892/30-/blob/7b4f16624e4fe67d41f3fb9dbcffccea73448d4a/paper/witw.tex) | 14 | 14 | 旧稿仅排出文中实际调用的 14 条。此次补充具体论点及其出处 |
| 11 月同题调研报告，第 20–21 页主要书目 | 19 | 14 | 7 篇原已入库，新增 12 篇。另 5 篇未用于期刊正文 |
| 报告链接中超出上述 19 条的研究 | 5 | 2 | L21、L25 已有，L57–L59 新增。正文使用 L25 和 L58 |
| 另供的论文及早期阅读资料 | 2 | 1 | L60 为焊接射线图像综述，L61 为 Transformer 背景阅读 |
| 为实际方法补充的原始出处 | 5 | 5 | L62–L66 对应最小平方量化、自助法、ImageNet、scikit-learn 和树结构近似投影 |

同题调研报告两份导出文件的提取文本和链接集合相同，按一份计。报告末尾 19 个链接中，分享入口、GDXray 代码仓库和 PyTorch 运行文档不计为论文。16 个学术链接对应 15 篇作品，其中 10 篇也见于主要书目。合并后该报告共指向 24 篇不同论文，9 篇在旧库，15 篇本次补入。未将综述中引用的全部论文自动转录为本研究的参考文献。

[术语来源 A01–A08](annotation_sources.json)另行记录两项 ISO 目录和六项 TWI 资料。STD01 固定为 DICOM PS3.3 2024d，用于来源字段调查。本研究没有据此给样本作工业验收判定。

### 11 月主要书目与本版期刊稿

| 原序 | 项目编号 | 作品线索 | 本版引文号或保留原因 |
|---:|---|---|---|
| 1 | L01 | Wang 等，2025 年注意力二分类实验 | [1] |
| 2 | L45 | Wang 等，2022 年二分类 | [5] |
| 3 | L46 | Wang 与 Yu，迁移学习 | [30] |
| 4 | L47 | Ji 等，视觉注意力检测 | [6] |
| 5 | L48 | Liu 等，AF-RCNN | [7] |
| 6 | L49 | Yang 等，像素级分割网络 | [8] |
| 7 | L50 | Yang 等，无损检测中的像素分割 | L49 已直接说明像素级输出 |
| 8 | L51 | Mery 等，GDXray | [10] |
| 9 | L52 | Hu 等，通道权重 | [17] |
| 10 | L53 | Wang 等，非局部网络 | 研究使用卷积型空间门控，未采用非局部模块 |
| 11 | L05 | Woo 等，CBAM | [18] |
| 12 | L09 | Xie 等，DEC | [19] |
| 13 | L10 | Caron 等，DeepCluster | [20] |
| 14 | L07 | Chen 等，SimCLR | [24] |
| 15 | L08 | He 等，MoCo | 研究使用同批负例，未采用动量编码器和队列 |
| 16 | L54 | Caron 等，SwAV | [21] |
| 17 | L55 | Caron 等，DINO | 本文未使用自蒸馏视觉 Transformer |
| 18 | L56 | Selvaraju 等，Grad-CAM | 图像空间门控权重和按梯度计算的归因图有不同含义 |
| 19 | L44 | van der Maaten 与 Hinton，t-SNE | [35] |

### 长稿独有的 11 条

| 原条目 | 长稿用途 | 本次处理 |
|---|---|---|
| L04、L21、L22、L23、L24 | 正常样本建模、四分类、五类或七类目标检测 | 长稿保留各任务设置。期刊稿用数据集原文、视觉注意力检测和分割案例解释分析单位 |
| L29、L30 | 裂缝与语义分割 | 作为方法选择的早期记录，期刊稿只报告每图一个簇号的分析 |
| L31、L32、L34 | 邻接图、方向梯度与方向结构 | 对应长稿的开发比较，未列入期刊稿的正式方法 |
| STD01 | 图像来源字段调查 | 保留版本和原始链接，未作为聚类方法引用 |

## 出版记录与查阅深度

1. [登记表](literature.json)与总库按键、作者顺序、题名、年份、DOI 或其他标识核对。对有 DOI 的记录另按 DOI 去重，保留预印本和公开会议版链接。原有查阅记录仍见各条的 `bibliographic_check`，本次复核见 `edition_review`。新增记录直接用 `bibliographic_check`。
2. 共 50 条记录带 DOI。46 条以 Crossref 的登记信息核对题名、按序作者、年份和可用卷页或文章号，另与 OpenAlex 交叉比对。L58、L59 依据中文期刊原始页面核对，L59 同时可在 OpenAlex 找到。上述 48 个 DOI 均返回 HTTP 302 跳转。47 个 OpenAlex 记录的撤稿标记均为假。该字段只反映查询时数据库所载状态。
3. 按项目约定，L06 和 L13–L17 只对照现有本地记录，未追加在线核查。其中 L15、L16 各保留一个 DOI。其他无 DOI 的条目采用会议录、期刊、标准目录或稳定书目入口，例如 [PMLR](https://proceedings.mlr.press/v119/chen20j.html)、[NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2020/hash/70feb62b69f16e0238f741fab228fec2-Abstract.html) 和 [JMLR](https://www.jmlr.org/papers/v12/pedregosa11a.html)。未把预印本标识当作期刊 DOI。
4. 核对书目信息与查阅论文内容分开记录。题录可证明文章存在和出版信息。对方法的说明限于已查阅的摘要、正文片段或此前登记的全文阅读范围，详见[查阅记录](LITERATURE_ACCESS.md)和[方法对照](RELATED_WORK.md)。跳转成功不能证明全文已获取。
5. 按[期刊投稿指南](https://link.springer.com/journal/40194/submission-guidelines)组织引文。正文引用的 41 篇均有出版记录，按首次出现排序，30 条显示完整 DOI 链接，11 条使用既有出版入口。两篇来自该刊（L25、L48），占 2/41，约 4.9%。作者名单尚未确认，作者自引情况仍需在署名前核对。

## 容易混淆的记录

- [L01 有监督注意力实验](https://doi.org/10.1016/j.eswa.2025.126386)与[L60 射线图像识别综述](https://doi.org/10.1016/j.jmapro.2025.02.039)同为 Wang 等 2025 年的文章。前者用于界定有无缺陷的二分类，后者用于介绍图像、位置与像素层面的任务。两篇均未被用来证明本研究的聚类增益。
- [L58《计算机应用》](https://www.joca.cn/CN/10.11772/j.issn.1001-9081.2017.03.849)沿用期刊所列英文题名，同时记录中文原题及作者。L59 的[学报检索入口](https://xayd.cbpt.cnki.net/portal/journal/portal/client/paper/b86169e1131725c1f666aca061f03da3)和[中国科协期刊平台](https://castjournals.cast.org.cn/joweb/xayddxxb/CN/1251505542196310129)指向同一篇《一种X射线焊缝缺陷检测方法》。
- [L51 原始 GDXray 论文](https://doi.org/10.1007/s10921-015-0315-7)中的 19,407 是各组图像总数。本文没有将它解释成焊缝样本量。
- L32 的 Crossref 署名使用首字母，登记表保留原文全名。L34 保留出版页署名顺序。L64 的末两名作者按[论文首页](https://image-net.org/static_files/papers/imagenet_cvpr09.pdf)拆分为 Kai Li 和 Li Fei-Fei。

### 卷年与检索年份

| 项目 | OpenAlex 年份 | 本稿或总库卷年 | 对应出版记录 |
|---|---:|---:|---|
| L28 | 2025 | 2026 | [Pattern Recognition 169, 111820](https://doi.org/10.1016/j.patcog.2025.111820) |
| L39 | 2021 | 2022 | [Applied Sciences 12(1), 123](https://www.mdpi.com/2076-3417/12/1/123) |
| L46 | 2022 | 2023 | [NDT & E International 134, 102784](https://doi.org/10.1016/j.ndteint.2022.102784) |
| L47 | 2022 | 2023 | [NDT & E International 133, 102764](https://doi.org/10.1016/j.ndteint.2022.102764) |
| L49 | 2021 | 2022 | [IEEE Transactions on Instrumentation and Measurement 71, 1–10](https://doi.org/10.1109/TIM.2021.3127645) |
| L57 | 2025 | 2026 | [Computers & Industrial Engineering 212, 111725](https://doi.org/10.1016/j.cie.2025.111725) |

### 会议版与 DOI 版页码

| 项目 | 公开会议版 | 本库按 DOI 著录 |
|---|---:|---|
| L02 | [5479–5490](https://openaccess.thecvf.com/content/WACV2023/html/Sohn_Anomaly_Clustering_Grouping_Images_Into_Coherent_Clusters_of_Anomaly_Types_WACV_2023_paper.html) | [5468–5479](https://doi.org/10.1109/WACV56688.2023.00544) |
| L08 | [9729–9738](https://openaccess.thecvf.com/content_CVPR_2020/html/He_Momentum_Contrast_for_Unsupervised_Visual_Representation_Learning_CVPR_2020_paper.html) | [9726–9735](https://doi.org/10.1109/CVPR42600.2020.00975) |
| L10 | [132–149](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Mathilde_Caron_Deep_Clustering_for_ECCV_2018_paper.php) | [139–156](https://doi.org/10.1007/978-3-030-01264-9_9) |
| L27 | [3024–3033](https://openaccess.thecvf.com/content/CVPR2021/html/Wang_Dense_Contrastive_Learning_for_Self-Supervised_Visual_Pre-Training_CVPR_2021_paper.html) | [3023–3032](https://doi.org/10.1109/CVPR46437.2021.00304) |
| L55 | [9650–9660](https://openaccess.thecvf.com/content/ICCV2021/html/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper.html) | [9630–9640](https://doi.org/10.1109/ICCV48922.2021.00951) |

L02、L05、L08、L10、L20 补回正式出版 DOI。L18 记录在线版页码，L22 单列文章号，L25、L34、L43 对齐卷期信息。旧[12 月 12 日核查记录](LITERATURE_AUDIT_2026-12-12.md)保留当时的页码选取和查阅深度。

## 复核入口

[对照表](witw_20261219/reference-index.csv)中，`witw` 是两版共用引文号，空白即备查。`section` 是所在节，`main_lines`、`boundary_lines`、`en_lines`、`zh_lines` 分别指各稿的 LaTeX 行号。`november_item` 是调研原序，`november_links` 是对应学术入口数。`v04`、`previous_witw` 为两个历史稿的编号，均独立于当前引文号。`role` 说明用途。

在仓库根目录按[稿件说明](witw_20261219/README.md#复算)运行核对。此轮未改变冻结结果、图表数据、评价人群或统计分母。
