# 12 月 19 日中英文论文与图件

**从局部响应到全局分簇：焊缝射线图像自监督缺陷聚类中空间门控的适用边界**

**From Local Responses to Global Clusters: Limits of Spatial Gating in Self-Supervised Weld Radiograph Clustering**

| 材料 | 中文 | English |
|---|---|---|
| 论文全文 · 17 页 | [中文 PDF](../../paper/witw-zh.pdf) · [LaTeX](../../paper/witw-zh.tex) | [PDF](../../paper/witw.pdf) · [LaTeX](../../paper/witw.tex) |
| 补充材料 1 · 4 页 | [中文 PDF](../../paper/ESM_1-zh.pdf) · [LaTeX](../../paper/witw-supplement-zh.tex) | [PDF](../../paper/ESM_1.pdf) · [LaTeX](../../paper/witw-supplement.tex) |
| 补充材料 2 · [42 张共享数据表](../../paper/ESM_2.zip) | [中文数据字典](data_dictionary-zh.md) | [Data dictionary](data_dictionary.md) |
| 公开图件 | [中文矢量图](../../paper/figures/witw-zh/) · [中文图注](../../paper/witw-captions-zh.tex) | [Vector figures](../../paper/figures/witw/) · [Captions](../../paper/witw-captions.tex) |

[审校与核查记录](edition-review.md) · [中文逐图讲解 · 8 页](../../paper/witw-gallery.pdf) · [周验收记录](../progress/W3_FIGURES_2026-12-19.md)

**文献导航**　[67 条逐篇引文索引](../../paper/reference-guide.pdf) · [全库 BibTeX](../../paper/references.bib) · [正文章节与文献编号](reference-index.csv) · [正文专用 BibTeX](../../paper/witw-references.bib) · [12 月 19 日核查](../LITERATURE_AUDIT_2026-12-19.md)

**一句话主张**　在同一焊缝射线图库内，固定训练预算后，末级空间门控对缺陷类型聚类的一致性增量随训练重复和中心拟合范围变化。正式配对结果见两版第 6 页表 2。训练侧的第 10 页表 3 和图 5 解释了在同一门控骨干上，空间加权引起的向量位移为何较少改变簇归属。

## 从哪幅图核对哪句话

| 图件 | 科学问题与关键读数 | 数据与算法入口 |
|---|---|---|
| [1](../../paper/figures/witw/Fig1.pdf) | 7,361 种图像内容分为 4,416 训练、736 未用预留和 2,209 最终评价。三个训练档嵌套。训练使用匿名像素，筛选时用过参考信息 | [正式登记](../../config/receipt_main.v1.json) · [历次使用与分组](../RECEIPT_MAIN_RESULTS_2026-12-04.md) |
| [2](../../paper/figures/witw/Fig2.pdf) | 4,416 档，959 张具名图共同拟合的平均 ARI 增量为 +0.01903，全档拟合为 −0.00374。最大档三个种子各自的符号没有改变 | [正式结果](../receipt_main_results_20261204.json) · [按种子对齐](../boundary_20261215/fit_shift.csv) |
| [3](../../paper/figures/witw/Fig3.pdf) | 959 张具名图的 15 项不同配对中，8 项少错并、多拆散，7 项方向相反。2,209 张全体另有 1 项同时改善 | [原始图对计数](../receipt_main_pair_totals_20261204.json) · [配对差](../boundary_20261215/paired.csv) |
| [4](../../paper/figures/witw/Fig4.pdf) | 只改变拟合图后，最大档种子 17 门控模型有 225 张图在最优重编号后仍不一致，125,826 对同簇关系变化。d–f 同列三个种子 | [9 × 9 交叉计数](../boundary_20261215/overlap.csv) · [四项图对转移](../boundary_20261215/transitions.csv) |
| [5](../../paper/figures/witw/Fig5.pdf) | 三折、单组中，在起点中心固定时施加权重的换簇比例分别为 1.08% 和 1.67%。比较 B 与 U 各自拟合的 ARI 时，差值分别为 +0.00179 和 −0.00130 | [位置扰动](../development_gate_learning_look_20261214.csv) · [位移与边界](../boundary_20261215/geometry.csv) · [读出分解](../boundary_20261215/readout.csv) |
| [6](../../paper/figures/witw/Fig6.pdf) | 气孔和未焊透在单组中少错并时，两类内部也可能更分散。三折图对在折内组成 | [全部 48 行](../boundary_20261215/pore.csv) · [原记录及勘误](../DEVELOPMENT_PORE_MIXING_2026-12-12.md) |
| [S1](../../paper/figures/witw/FigS1.pdf) | ImageNet 监督预训练参照的 19 种八类对照。整图和自动选区分开报告 | [完整参照对照](../development_frozen_reference_contrasts_20261212.csv) |
| [S2](../../paper/figures/witw/FigS2.pdf) | 灰度拉伸和解耦对比损失。联合方向检验 0/11 通过，最小 Holm 校正 P 为 0.1103 | [检验族](../development_gray_objective_directions_20261214.csv) · [预定条件](../DEVELOPMENT_GRAY_OBJECTIVE_PROTOCOL_2026-12-14.md) |
| S3 作者本机图 | 仅可视化训练侧开发查询。各折、各读出独立降维。全部 1,536 张图先封存坐标，随后核对 384 张八类列联表。公开版保留技术核验和分类计数 | [展示规则](design.md) · [投影检查](projection_audit.csv) · [各折分母](query_counts.csv) |

[中文读图稿源码](../../paper/witw-gallery.tex) · [12/15 中文初稿与早期编号](../../paper/boundary.tex) · [长稿](../../paper/main.tex) · [周验收记录](../progress/W3_FIGURES_2026-12-19.md)

## 证据范围

- RC-M01 的 18 个正式终点、九中心和最终预测保留。图 1、2 报告事先登记的同库设计与结果。图 3、4 是已计分后的分解。正式评分时对 959 张具名图保留原九中心分配。早期留图的 941 张具名图没有混入。
- 图 5、6 和 S1–S3 使用训练侧开发数据。各任务内训练和查询记录组无交集。不同任务复用过图像，三折的 192 张查询兼作单组锚图。单组 1,011 张图来自一个记录关联组。正式图的同库记录组隔离无法证实焊口或源片独立。
- 图形按[期刊投稿指南](https://link.springer.com/journal/40194/submission-guidelines)的大版宽度 174 mm 排版。采用通用 LaTeX 文章类。作者署名、单位、通讯信息、贡献、资助、利益冲突和工业资料对外发表授权待作者核定。稿件已列出计算辅助工具的用途。未向期刊投稿。
- 公开材料限于汇总图表和代码。逐图散点、特征、映射、源图及 XML 留在私有环境。未为制图重训模型、再拟合中心或再次推理最终图像。

## 复算

在仓库根目录使用 Python 3.12。绘图与私有投影两套环境分别列于 [绘图依赖](../../scripts/witw/requirements-plot.txt) 和 [投影依赖](../../scripts/witw/requirements-projection.txt)。以下公开步骤以安装好绘图依赖的解释器运行。论文编译另用 XeLaTeX 和 latexmk。若系统没有 Arial，可安装兼容字体后复核换行。

```sh
python -m scripts.verify_receipt_main_counts
python -m scripts.verify_boundary
python -m scripts.witw.verify
python -m scripts.witw.figures reports/analysis/witw-print
python -m scripts.witw.figures reports/analysis/witw-print-zh --zh
python -m scripts.witw.tables --zip reports/analysis/witw-print/ESM_2.zip
python -m scripts.verify_literature
python -m scripts.witw.bibliography
mkdir -p reports/analysis/witw-typeset
(
  cd paper
  for src in witw witw-zh witw-supplement witw-supplement-zh
  do
    latexmk -xelatex -halt-on-error -outdir=../reports/analysis/witw-typeset "$src.tex" || exit 1
  done
)
build=reports/analysis/witw-typeset
python -m scripts.witw.chinese_pdf "$build/witw-zh.pdf" "$build/searchable-zh.pdf"
python -m scripts.witw.chinese_pdf "$build/witw-supplement-zh.pdf" "$build/ESM_1-zh.pdf"
python -m scripts.witw.verify_bilingual
python -m scripts.witw.verify_reference_index
```

中文图使用 Arial 和 STHeiti。重绘时可用参数 `--zh-font` 指定本机可嵌入的中文 TrueType 无衬线字体。只编译稿件时可直接用仓库的矢量图，中文正文使用 TeX Live 的 xeCJK 与 Fandol。中文 PDF 在编译后写入字体的 Unicode 对照表，便于检索与复制。上面的编译命令把输出留在 reports/analysis 下，最后一条命令核对仓库 paper 目录中的公开交付件。

每种语言输出 8 张汇总图的 PDF、EPS、SVG、PNG，图宽 174 mm。表格命令生成表 1–3 与补充投影核验表。文献命令先核对 67 条登记记录和各版引用键，再按两版相同的首次引用顺序生成 41 条记录，同时导出正文专用 BibTeX。正文第 15–17 页显示出版记录。绘图规范的授权和调整见[来源说明](../../scripts/witw/THIRD_PARTY.md)。

### 仅限持有原封存档案的作者

以下变量指向本机已封存的开发特征目录、评分汇总目录和两个仓库外的新目录。前 3 条使用投影环境，最后 2 条使用绘图环境。逐图文件不可写入公开仓库。复算时以保存的投影记录为准，软件版本和计算环境变化可能影响降维结果。

```sh
python -m scripts.witw.embed "$ARCHIVE" "$PRIVATE/coordinates" --jobs 5
python -m scripts.witw.link_reference "$ARCHIVE" "$ASSESSMENT" "$PRIVATE/coordinates" "$PRIVATE/colors"
python -m scripts.witw.check_maps "$ARCHIVE" "$PRIVATE/coordinates"
python -m scripts.witw.figures "$LOCAL_OUTPUT" --private "$PRIVATE" --atlas
python -m scripts.witw.verify --full "$LOCAL_OUTPUT"
```

## 图件核验记录

本次逐项复核 72 个 ARI、36 行门控配对差、18 行拟合范围对齐、36 张簇交叉表、256 行位移几何、48 行缺陷图对、11 项 Holm 校正。所有比例差在未舍入值上计算。投影技术核验与原始 512 维锚图检索分别报告，二者的近邻集合不同。正式结论不由二维形状推导。

9 幅图共 42 个分图，834 个文字对象。每图宽 174 mm，高 109–215 mm。字号 8–10.5 pt，矢量 PDF 与 EPS 嵌入 TrueType 字体，SVG 含可编辑文字。PNG 为 300 dpi 校样。绘图技能的通用扫描提示图例位置和栏宽需人工确认，已检查预留图例位置并按期刊宽度核对 PDF。图 3 的放大框及小窗维持真实坐标。图 4 的三个矩阵采用统一平方根色阶，空格为零。

作者本机保留 128 页参数复核图册，每页 12 个面板，共 3,609 个投影点，包含同一批 1,203 个查询在三种读出下的结果。逐面板核对了类别计数。首组 48 个投影重新计算后坐标逐项相同。397/1,536 张投影达到 2,000 步上限，其中包括单组全部 384 张。单组查询五近邻集合的保留比例范围为 63.86%–71.06%。此项检查衡量低维图的局部保真度。
