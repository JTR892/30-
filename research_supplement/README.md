# 焊缝射线图像聚类论文 · 科研复现材料

[中文定稿](../paper/witw-zh.pdf) · [English manuscript](../paper/witw.pdf) · [中文补充材料 1](../paper/ESM_1-zh.pdf) · [ESM 1](../paper/ESM_1.pdf) · [补充材料 2](../paper/ESM_2.zip) · [本次核验记录](logs/reproduction.md)

**复核起点**　以 12 月 19 日交稿的图表编号为准。RC-M01 在同库已知关联组隔离下，4,416 张训练、959 张具名缺陷评价的平均 ARI 差（空间门控 B 减基线 A）在共同拟合下为 **+0.01903**，全量拟合下为 **−0.00374**。两种结果均保留。论文没有获得跨焊口验证或稳定优越性的证据。

## 导师快速复核

**[六个冻结模型逐项复核](FROZEN_SIX.md)**　[特征矩阵](evaluation/six_features.csv) · [两套中心及评分](evaluation/six_centers.csv) · [1,104 张锚图的确切顺序](FROZEN_SIX.md#anchors) · [母片与裁剪图谱系](FROZEN_SIX.md#lineage) · [划分冻结时间](configs/freeze_timeline.csv)。每套中心均可在训练特征上独立重拟合。

**直接查阅**　用具有写入权限的协作者账号打开[原仓库 Releases](https://github.com/JTR892/30-/releases)，展开 RC-M01 草稿的 Assets。下载 **`08-six-review.zip`** 即可免密查看九张表。包内附校验单和阅读顺序。请勿发布草稿。

**独立复算**　将同一草稿的 `01-core6.zip` 与 `00-SHA256SUMS.txt` 放在仓库外的同一文件夹。下载并解压[主分支 ZIP](https://github.com/JTR892/30-/archive/refs/heads/main.zip)，在代码根目录运行以下命令。示例假定附件放在用户主目录的 rc-review 文件夹。详见[四项免密复核](REVIEW.md)。

~~~sh
python -m pip install numpy==2.5.5
python -m research_supplement.review "$HOME/rc-review" core
~~~

六个终点共重算 26,508 次最终分簇和 24 个 ARI，并在附件目录的 `rc-m01/core6-review/` 生成九张复核表和校验单。逐个权重文件与全矩阵复核用 `02-archive18.zip` 和 `all`。单独查看逐图划分用 `03-views-01.zip` 和 `split`。全部 7,361 张图用 `03-views-01.zip` 至 `03-views-32.zip` 和 `images`。四项均无需密钥或 age。

## 公开复算和加密备份

在原仓库根目录运行。第一条只需 Python 3.12 标准库，可在断网环境完成。第二条使用已安装[绘图依赖](environment/README.md)和原字体的环境。

~~~sh
python -m research_supplement.verify
python -m research_supplement.rebuild all
~~~

1. 从 [36 张类别与簇的列联表](predictions/cluster_counts.csv)独立计算 72 个 ARI、36 项配对差，核对 160 个数值和 42 张补充数据表。另核对 4,968 步损失、图对计数和文件完整性。
2. 重建六份可从公开计数还原的诊断表，运行九组开发核验，重绘中英文各八张图、重排六个表格块并打包补充数据。预期 23 份输出与交稿文件逐字节相同。可单独执行下文每行的命令。
3. **从冻结向量核对分簇**　[六个终点的独立密文](https://github.com/JTR892/30-/tree/rc-m01-data-v1/research_supplement/checkpoints/ciphertext)共 73,194,352 字节，内含 81,408,000 字节特征、12 套中心与原簇号。执行 `python -m research_supplement.evaluation.six download "$HOME/rc-m01-six"`，再按[核验说明](checkpoints/README.md)用单独提供的密钥重放 26,508 次最终指派。无需下载图像或运行网络。各文件的 SHA-256 见[六终点清单](checkpoints/six_encrypted.csv)。
4. **从逐图参考重算 ARI**　六终点密文不含类别。要独立复核逐图参考与指派的对应关系，在授权环境解压带有单独评分表的 01-core6.zip，令 `$P` 指向解压根目录，运行 `python -m research_supplement.evaluation.replay "$P/core6"`。预期核对 24 个 ARI。完整三档改用 02-archive18.zip 中的 `$P/archive18`，共 72 个 ARI。

**正式图像集**　[原仓库的加密数据分支](https://github.com/JTR892/30-/tree/rc-m01-data-v1/research_supplement/data/ciphertext)与[分卷校验清单](data/encrypted_parts.csv)对应 7,361 张图。训练实际使用 4,416 张，另有预留 736 张、最终评价 2,209 张。需要逐图划分时，[只下载第 01 卷即可](data/README.md#只核查划分)，共 867,745 字节。全部分卷包含原模型的无损 uint16 数组、匿名分区及输入校验记录。密钥单独交接。[数据说明](data/README.md)给出下载、解密、逐图校验及权重重放步骤。

只需要公开材料时建议单独克隆主分支。完整克隆会取回约 5.03 GB 密文。若需按卷恢复实际模型输入，在主分支根目录运行 `python -m research_supplement.data.download "$HOME/rc-m01-encrypted"`。

~~~sh
git clone --depth 1 --single-branch --branch main https://github.com/JTR892/30-.git
~~~

**公开与受控的分界**　主分支可独立复算论文的公开汇总结果。协作者草稿中的普通 ZIP 单独提供逐图参考、模型权重、冻结特征、匿名划分和无损图像数组。重提训练特征需要图像输入和 02 权重包。图像原件、XML、原始身份和来源台账由保管人离线保存。未收到母片、物理焊口编号和裁剪对应表。划分清单中的 component 仅表示可查记录的关联分组。

## 八类材料

| 目录 | 公开内容及受控指针 |
|---|---|
| [data](data/README.md) | [收件至入选数量](data/receipt_counts.csv)、TIFF 和 XML 审计、[协作者图像分卷](REVIEW.md)、[加密备份](data/encrypted_parts.csv)、保管人原件 03、来源证据 05 |
| [configs](configs/README.md) | [正式参数](../config/receipt_main.v1.json)、[划分](configs/splits.csv)、[嵌套训练规模](configs/nested.csv)。校准预留 736 张，全程未用。逐图清单在 03-views-01、01 或 02 |
| [checkpoints](checkpoints/README.md) | [18 个终点](checkpoints/endpoints.csv)、[六终点密文及校验值](checkpoints/six_encrypted.csv)、共同及全量中心、完整归档和权重指针 |
| [logs](logs/README.md) | [训练原日志](logs/training.log)、[逐步损失](logs/loss_by_update.csv)、[推理](logs/final-inference.log)、[评分](logs/final-scoring.log) |
| [predictions](predictions/README.md) | 类别 × 簇计数、冻结预测字段、按原顺序重算的入口 |
| [evaluation](evaluation/README.md) | [逐项指标](../docs/boundary_20261215/pairs.csv)、[种子配对](../docs/boundary_20261215/paired.csv)、训练和推理命令、失败条件与局限 |
| [figures](figures/README.md) | [逐项输入及哈希](figures/inputs.csv)、[输出及哈希](figures/outputs.csv)、[补充表索引](figures/source_tables.csv)、开发档案 04 |
| [environment](environment/README.md) | 训练、重绘、排版环境、原版代码定位、[原软件校验清单](environment/frozen-source.sha256) |

## 图表复现索引

每条命令从仓库根目录执行。输出相对于 `reports/analysis/rc-review/`。点击输出名可查交稿文件，下一行是完整 SHA-256。输入路径和对应的源数据哈希另列于 [inputs.csv](figures/inputs.csv)。[总校验清单](SHA256SUMS)用 `shasum -a 256 -c research_supplement/SHA256SUMS` 检查。图表由原脚本批量生成，一条命令可以覆盖多行。

### 正文图 1–6 与补充图 S1–S2

图源由 [figures.py](../scripts/witw/figures.py) 读取，中文版另用 [labels-zh.json](../scripts/witw/labels-zh.json)。表中给出直接读取的数值文件。图 2–4 更上游的整数记录见[正式计数](../docs/receipt_main_pair_totals_20261204.json)，公开诊断重建入口为 [boundary_analysis.py](../scripts/boundary_analysis.py)。图 4 和图 5 从逐图档案到交叉计数、几何量的计算使用 [boundary_archives.py](../scripts/boundary_archives.py)。

| 图号与问题 | 脚本函数及数据 | 命令 | 英文输出及 SHA-256 | 中文输出及 SHA-256 |
|---|---|---|---|---|
| **图 1**　入选样本、嵌套规模和两种编码器 | [fig1](../scripts/witw/figures.py)<br>[receipt_main.v1.json](../config/receipt_main.v1.json)<br>[receipt_main_results_20261204.json](../docs/receipt_main_results_20261204.json) | `python -m research_supplement.rebuild plots` | [en/Fig1.pdf](../paper/figures/witw/Fig1.pdf)<br><code>3eec40a1298dffe888ad9b292e7911bea013574d12a44ad401613caa51bbed9e</code> | [zh/Fig1.pdf](../paper/figures/witw-zh/Fig1.pdf)<br><code>715b67d5fe3cc29202c98df1784269ee7550db2da0b599764cafb7becbc537d5</code> |
| **图 2**　两个计分范围、逐种子 B−A 和拟合集变化 | [fig2](../scripts/witw/figures.py)<br>[fit_shift.csv](../docs/boundary_20261215/fit_shift.csv) | `python -m research_supplement.rebuild plots` | [en/Fig2.pdf](../paper/figures/witw/Fig2.pdf)<br><code>1baf4a56ec7f69d1bf1cfffeaecb2fb4ca0ca847d485e9bc6427f8cdd49237df</code> | [zh/Fig2.pdf](../paper/figures/witw-zh/Fig2.pdf)<br><code>cad1c39cb1ad9860f18d0cb33621330999bbdd62c71aaa1408cfd10c79acaae1</code> |
| **图 3**　错并与拆散的权衡，最小档去掉重复拟合集 | [fig3](../scripts/witw/figures.py)<br>[paired.csv](../docs/boundary_20261215/paired.csv) | `python -m research_supplement.rebuild plots` | [en/Fig3.pdf](../paper/figures/witw/Fig3.pdf)<br><code>d39172a110090442312be998aee5f5a2911d007a2d0d39da1bb9e61281f59403</code> | [zh/Fig3.pdf](../paper/figures/witw-zh/Fig3.pdf)<br><code>f4e6f442ca81d442ed598786e243c36bbc44e76bd5de451dad40a3a4601ad58f</code> |
| **图 4**　固定编码器时改变拟合集的分配与图对转移 | [fig4](../scripts/witw/figures.py)<br>[occupancy.csv](../docs/boundary_20261215/occupancy.csv)<br>[transitions.csv](../docs/boundary_20261215/transitions.csv)<br>[overlap.csv](../docs/boundary_20261215/overlap.csv) | `python -m research_supplement.rebuild plots` | [en/Fig4.pdf](../paper/figures/witw/Fig4.pdf)<br><code>844c9ac0b99098c01dba293bdbff6c5c8c7bf691afb6cd2953181c0754093743</code> | [zh/Fig4.pdf](../paper/figures/witw-zh/Fig4.pdf)<br><code>14b4f93fa01128b39ec9f49db901674d20de642dd21e2c0166ec392b5afc844a</code> |
| **图 5**　局部干预、跨界和读出对照 | [fig5](../scripts/witw/figures.py)<br>[development_gate_learning_look_20261214.csv](../docs/development_gate_learning_look_20261214.csv)<br>[development_detail_depth_contrasts_20261214.csv](../docs/development_detail_depth_contrasts_20261214.csv)<br>[development_gate_learning_contrasts_20261214.csv](../docs/development_gate_learning_contrasts_20261214.csv)<br>[geometry.csv](../docs/boundary_20261215/geometry.csv) | `python -m research_supplement.rebuild plots` | [en/Fig5.pdf](../paper/figures/witw/Fig5.pdf)<br><code>0c3b61e561ced9fc8563e6ec04c7ac1f2631895a4d9e66e7c9b0efc32cd569b9</code> | [zh/Fig5.pdf](../paper/figures/witw-zh/Fig5.pdf)<br><code>19435f5fd50cc3e720e13c011b1aea70911b3a34aa72a54a6fcb489101f0b658</code> |
| **图 6**　气孔与未焊透的错并及两类各自保持率 | [fig6](../scripts/witw/figures.py)<br>[pore.csv](../docs/boundary_20261215/pore.csv) | `python -m research_supplement.rebuild plots` | [en/Fig6.pdf](../paper/figures/witw/Fig6.pdf)<br><code>f48475de030eaa8e3d1a80a8b70d8ab1c9cfc023b75b8061bc93dd045eafc115</code> | [zh/Fig6.pdf](../paper/figures/witw-zh/Fig6.pdf)<br><code>bb0f0376ba820469c0d35a9e9c278ba073a115d0ad13a82a2d9768921f093664</code> |
| **图 S1**　冻结 ImageNet 参照的 19 项八类比较 | [fig_s1](../scripts/witw/figures.py)<br>[development_frozen_reference_contrasts_20261212.csv](../docs/development_frozen_reference_contrasts_20261212.csv) | `python -m research_supplement.rebuild plots` | [en/FigS1.pdf](../paper/figures/witw/FigS1.pdf)<br><code>8dadf964f4691e7fd0096a535f53ac7e6abf0bce6acbebce71ea8b27f01f878c</code> | [zh/FigS1.pdf](../paper/figures/witw-zh/FigS1.pdf)<br><code>bfaa3e1dc62da7e91843de8938ab11e5a5283edcadc7ca695c613f25956f260f</code> |
| **图 S2**　灰度开窗、损失函数及方向检验 | [fig_s2](../scripts/witw/figures.py)<br>[development_gray_objective_gray_fields_20261214.csv](../docs/development_gray_objective_gray_fields_20261214.csv)<br>[development_gray_objective_pair_rates_20261214.csv](../docs/development_gray_objective_pair_rates_20261214.csv)<br>[development_gray_objective_contrasts_20261214.csv](../docs/development_gray_objective_contrasts_20261214.csv)<br>[development_gray_objective_directions_20261214.csv](../docs/development_gray_objective_directions_20261214.csv) | `python -m research_supplement.rebuild plots` | [en/FigS2.pdf](../paper/figures/witw/FigS2.pdf)<br><code>0adf9f6278c96b7c24a627b6098683f10b54ea25d88e354008c00b76946f661c</code> | [zh/FigS2.pdf](../paper/figures/witw-zh/FigS2.pdf)<br><code>1647ae33eb7d4fd042043b98a535b571ad1694a0724f9a96223e42efa8eaffd2</code> |

### 正文表 1–3、补充材料 1 的投影表

两种语言使用同一批含双语标签的 TeX 文件。表 2、3 逐块校验，行序与原稿一致。用 [原表格程序](../scripts/witw/tables.py) 的 build 函数读取下列底数。各图表及其输入均保留原精度，四舍五入只用于显示。

| 编号及内容 | 脚本及输入 | 命令 | 预期输出及 SHA-256 |
|---|---|---|---|
| **表 1**　样本与参考类别支持数 | [tables.py · build](../scripts/witw/tables.py)<br>[receipt_main_results_20261204.json](../docs/receipt_main_results_20261204.json) | `python -m research_supplement.rebuild tables` | [tables/support.tex](../paper/witw-tables/support.tex)<br><code>742cb6ece59fea5f177e520188d5e723db5dd1c51197b258f6284802f66c84df</code> |
| **表 2 上**　主比较与错误数 | [tables.py · build](../scripts/witw/tables.py)<br>[receipt_main_results_20261204.json](../docs/receipt_main_results_20261204.json)<br>[pairs.csv](../docs/boundary_20261215/pairs.csv)<br>[paired.csv](../docs/boundary_20261215/paired.csv) | `python -m research_supplement.rebuild tables` | [tables/primary.tex](../paper/witw-tables/primary.tex)<br><code>e9f2d46a7a8ffed2b078fe1a2c0fe433bee8b5b1b15753f050e91def4d3c711f</code> |
| **表 2 下**　规模、中心及差值的变化 | [tables.py · build](../scripts/witw/tables.py)<br>[receipt_main_results_20261204.json](../docs/receipt_main_results_20261204.json)<br>[paired.csv](../docs/boundary_20261215/paired.csv) | `python -m research_supplement.rebuild tables` | [tables/scale.tex](../paper/witw-tables/scale.tex)<br><code>e8bba009d185ccab9b242e7022576743ca29b01d95d64d9b80a33fa6da891d30</code> |
| **表 3 上**　开发读出差分 | [tables.py · build](../scripts/witw/tables.py)<br>[readout.csv](../docs/boundary_20261215/readout.csv)<br>[development_detail_depth_averages_20261214.csv](../docs/development_detail_depth_averages_20261214.csv) | `python -m research_supplement.rebuild tables` | [tables/readout.tex](../paper/witw-tables/readout.tex)<br><code>2babd28c6c5c1952430f76132c43f9b80a96e5afccd98f9c8c835019d704f5ac</code> |
| **表 3 下**　开发近邻保持率 | [tables.py · build](../scripts/witw/tables.py)<br>[development_detail_depth_averages_20261214.csv](../docs/development_detail_depth_averages_20261214.csv) | `python -m research_supplement.rebuild tables` | [tables/neighbors.tex](../paper/witw-tables/neighbors.tex)<br><code>d468f53180160288629160be248b6e60aeb0e48910b1ae0d2fe1a3eab4d3dcf2</code> |
| **补充表 S1**　降维的五近邻保留和迭代上限 | [tables.py · build](../scripts/witw/tables.py)<br>[projection_audit.csv](../docs/witw_20261219/projection_audit.csv)<br>[query_counts.csv](../docs/witw_20261219/query_counts.csv) | `python -m research_supplement.rebuild tables` | [tables/projection.tex](../paper/witw-tables/projection.tex)<br><code>9d68d94204d92a8acda1f698d1f735e87bf9895c8c728bea531d72d6fd943b06</code> |

### 受控作者版图 S3

已交公开补充稿以投影核验表呈现，不含逐图散点。作者版的 [fig_s3](../scripts/witw/figures.py) 读取 04 的 `projection/coordinates` 与 `projection/colors`。运行 `python -m scripts.witw.figures "$NEW/en" --private "$D/projection" --s3-only --pdf-only`，中文改输出目录为 `"$NEW/zh"` 并加 `--zh`。预期两份 FigS3.pdf。两份受控图件的 SHA-256 与逐图资料同存于交接目录的 SHA256SUMS。详见[坐标和色标核对](figures/README.md)。公开复核对应如下两项。

| 可公开的核验数据 | 来源和命令 | 预期输出及 SHA-256 |
|---|---|---|
| [projection_audit.csv](../docs/witw_20261219/projection_audit.csv) | [verify_bundle](../scripts/witw/figures.py) · `python -m research_supplement.verify` | 48 行，<code>a286e9d41d4a84dcf213f95d5f092aac564d819436251eb137ca590d7aff964b</code> |
| [query_counts.csv](../docs/witw_20261219/query_counts.csv) | [verify_bundle](../scripts/witw/figures.py) · `python -m research_supplement.verify` | 4 行，<code>97ae5762b886b3ef56de360e661105b8197a947473e7040d123e18ea39d2a37b</code> |

### 补充材料 2 的 42 张数值表

[tables.py · package](../scripts/witw/tables.py) 读取以下 CSV 及[归档字段说明](../docs/witw_20261219/data_dictionary.md)。执行 `python -m research_supplement.rebuild tables`，得到 [ESM_2.zip](../paper/ESM_2.zip)<br><code>fc0b9145bfed3167baa7ec7c8627c88c23b00c38c98c52b96debce106644dae1</code>。压缩包内含 42 张数据表、1,880 行数据以及目录和字段说明。表中校验值针对解压后各 CSV 的原始字节。

<details>
<summary>S1 · 6 张表</summary>

| 脚本与输入 | 命令 | 包内路径及数据行数 | SHA-256 |
|---|---|---|---|
| [package](../scripts/witw/tables.py) · [pairs.csv](../docs/boundary_20261215/pairs.csv) | `python -m research_supplement.rebuild tables` | `S1/pairs.csv` · 72 | <code>f6e316a59355b113e26b92f8e031a29ddc052c40d560a5a8e2f8ac9f0eab9214</code> |
| [package](../scripts/witw/tables.py) · [paired.csv](../docs/boundary_20261215/paired.csv) | `python -m research_supplement.rebuild tables` | `S1/paired.csv` · 36 | <code>152eae5ba3720f82d207f4edbc5b8720fc5a7a0ee40fb8cad65ef0a3458530d5</code> |
| [package](../scripts/witw/tables.py) · [fit_shift.csv](../docs/boundary_20261215/fit_shift.csv) | `python -m research_supplement.rebuild tables` | `S1/fit_shift.csv` · 18 | <code>ee0fd9ddd178bbd066c901a1865a85048aaa3fa84e47c387e0d1b6c6080210e5</code> |
| [package](../scripts/witw/tables.py) · [occupancy.csv](../docs/boundary_20261215/occupancy.csv) | `python -m research_supplement.rebuild tables` | `S1/occupancy.csv` · 72 | <code>30c5c8ba9496310428556244fe7144dea80788ad52346114c35e15aae3eea8be</code> |
| [package](../scripts/witw/tables.py) · [overlap.csv](../docs/boundary_20261215/overlap.csv) | `python -m research_supplement.rebuild tables` | `S1/overlap.csv` · 36 | <code>f326369a73e5942a917aa9b2a7966eb366fdb6ccfe5950d1a423d71802c0f3e0</code> |
| [package](../scripts/witw/tables.py) · [transitions.csv](../docs/boundary_20261215/transitions.csv) | `python -m research_supplement.rebuild tables` | `S1/transitions.csv` · 36 | <code>1b1e1f50288d44a76bd673b08fd573c98b3303f5185c2ae417e5e51273722184</code> |

</details>

<details>
<summary>S2 · 22 张表</summary>

| 脚本与输入 | 命令 | 包内路径及数据行数 | SHA-256 |
|---|---|---|---|
| [package](../scripts/witw/tables.py) · [geometry.csv](../docs/boundary_20261215/geometry.csv) | `python -m research_supplement.rebuild tables` | `S2/geometry.csv` · 256 | <code>15758b65041f0e67fe7af9bfb65bc6a5bede309f95a0f3d05ee3b06dc0ad6fda</code> |
| [package](../scripts/witw/tables.py) · [readout.csv](../docs/boundary_20261215/readout.csv) | `python -m research_supplement.rebuild tables` | `S2/readout.csv` · 70 | <code>4289dcf56e81a737737090f30f6c4f3b5d7bde28a4b6936ae5f5a563ce17dda7</code> |
| [package](../scripts/witw/tables.py) · [development_spatial_ab_contrasts_20261212.csv](../docs/development_spatial_ab_contrasts_20261212.csv) | `python -m research_supplement.rebuild tables` | `S2/development_spatial_ab_contrasts_20261212.csv` · 88 | <code>e6fb1367ec3360882bd561c8f4f64c4396186aaf669903520a8c0c868ca88210</code> |
| [package](../scripts/witw/tables.py) · [development_attention_budget_contrasts_20261212.csv](../docs/development_attention_budget_contrasts_20261212.csv) | `python -m research_supplement.rebuild tables` | `S2/development_attention_budget_contrasts_20261212.csv` · 92 | <code>cc4694fe9dff2df92951e299dab2162473ece5ba4ce3043f6e98a678984a2c92</code> |
| [package](../scripts/witw/tables.py) · [development_attention_budget_criteria_20261212.csv](../docs/development_attention_budget_criteria_20261212.csv) | `python -m research_supplement.rebuild tables` | `S2/development_attention_budget_criteria_20261212.csv` · 8 | <code>8820fe3f9e3cad34f3f8ff19507cc97fb8d27688d38b38d26eb0157270b25dd4</code> |
| [package](../scripts/witw/tables.py) · [development_attention_seeds_contrasts_20261213.csv](../docs/development_attention_seeds_contrasts_20261213.csv) | `python -m research_supplement.rebuild tables` | `S2/development_attention_seeds_contrasts_20261213.csv` · 96 | <code>efaf2eb44659af345a407c1f3612ab884a6270794baea2305066d5ae4ac76b3e</code> |
| [package](../scripts/witw/tables.py) · [development_attention_seeds_directions_20261213.csv](../docs/development_attention_seeds_directions_20261213.csv) | `python -m research_supplement.rebuild tables` | `S2/development_attention_seeds_directions_20261213.csv` · 14 | <code>a9affb44cc61d603edbdb68a9c4be6e5bd53973ccffac9143a0be48d6ff27343</code> |
| [package](../scripts/witw/tables.py) · [development_attention_seeds_practical_20261213.csv](../docs/development_attention_seeds_practical_20261213.csv) | `python -m research_supplement.rebuild tables` | `S2/development_attention_seeds_practical_20261213.csv` · 7 | <code>d205cf317d84abf7965d75888685d3b735ee70ab47a09f923d83015eb8a6e48e</code> |
| [package](../scripts/witw/tables.py) · [development_attention_seeds_attribution_20261213.csv](../docs/development_attention_seeds_attribution_20261213.csv) | `python -m research_supplement.rebuild tables` | `S2/development_attention_seeds_attribution_20261213.csv` · 5 | <code>f507d59a962d48c74a70d5c6ee783ab33c4384e166092f93f54b9c71e27211ad</code> |
| [package](../scripts/witw/tables.py) · [development_kernel_scale_contrasts_20261213.csv](../docs/development_kernel_scale_contrasts_20261213.csv) | `python -m research_supplement.rebuild tables` | `S2/development_kernel_scale_contrasts_20261213.csv` · 112 | <code>5494a97b8818e344357c1306cec3ca1e12240bc7e4cd9f76fdcc40b4f0a3a69b</code> |
| [package](../scripts/witw/tables.py) · [development_kernel_scale_directions_20261213.csv](../docs/development_kernel_scale_directions_20261213.csv) | `python -m research_supplement.rebuild tables` | `S2/development_kernel_scale_directions_20261213.csv` · 14 | <code>2437fa61702d935207337a4075f5b005e14c82be6e0d9ff71978ec9ff3bcfd62</code> |
| [package](../scripts/witw/tables.py) · [development_kernel_scale_practical_20261213.csv](../docs/development_kernel_scale_practical_20261213.csv) | `python -m research_supplement.rebuild tables` | `S2/development_kernel_scale_practical_20261213.csv` · 6 | <code>11bf219f7bee83679247d2610be3931e43e7bbce0c05ae5b38b95308f9340eb8</code> |
| [package](../scripts/witw/tables.py) · [development_kernel_scale_attribution_20261213.csv](../docs/development_kernel_scale_attribution_20261213.csv) | `python -m research_supplement.rebuild tables` | `S2/development_kernel_scale_attribution_20261213.csv` · 7 | <code>a2367cd0f62381b6f9fc4846ef4d6bfed98e12329c0100c7b775abd65cd08795</code> |
| [package](../scripts/witw/tables.py) · [development_gate_learning_contrasts_20261214.csv](../docs/development_gate_learning_contrasts_20261214.csv) | `python -m research_supplement.rebuild tables` | `S2/development_gate_learning_contrasts_20261214.csv` · 20 | <code>9ff9ca593bc943728cf33a8d114883a356bcee6234210475839da30912ded1b7</code> |
| [package](../scripts/witw/tables.py) · [development_gate_learning_look_20261214.csv](../docs/development_gate_learning_look_20261214.csv) | `python -m research_supplement.rebuild tables` | `S2/development_gate_learning_look_20261214.csv` · 96 | <code>f18662de0767ce294f0996bebc4ed9256f744bb4aee070e817801e460758c260</code> |
| [package](../scripts/witw/tables.py) · [development_gate_learning_decision_20261214.csv](../docs/development_gate_learning_decision_20261214.csv) | `python -m research_supplement.rebuild tables` | `S2/development_gate_learning_decision_20261214.csv` · 1 | <code>d49b21c4b902355e66f5ff209d8e593857c815db9b3c835dfa4b2d5bcf00a455</code> |
| [package](../scripts/witw/tables.py) · [development_detail_depth_averages_20261214.csv](../docs/development_detail_depth_averages_20261214.csv) | `python -m research_supplement.rebuild tables` | `S2/development_detail_depth_averages_20261214.csv` · 48 | <code>68060c030002548bb081022b18c5a37ccc55218a59e6867279d8e1a9852c5a89</code> |
| [package](../scripts/witw/tables.py) · [development_detail_depth_contrasts_20261214.csv](../docs/development_detail_depth_contrasts_20261214.csv) | `python -m research_supplement.rebuild tables` | `S2/development_detail_depth_contrasts_20261214.csv` · 60 | <code>162b0ece586d9600aa0f88b58aaf7899bce2ab90b444c70c9dfbe61117a3a63d</code> |
| [package](../scripts/witw/tables.py) · [development_detail_depth_directions_20261214.csv](../docs/development_detail_depth_directions_20261214.csv) | `python -m research_supplement.rebuild tables` | `S2/development_detail_depth_directions_20261214.csv` · 20 | <code>5ab62e5406c529f1ca0f392a370d9b41691b31e4c848cdda3172356f18e88216</code> |
| [package](../scripts/witw/tables.py) · [development_detail_depth_practical_20261214.csv](../docs/development_detail_depth_practical_20261214.csv) | `python -m research_supplement.rebuild tables` | `S2/development_detail_depth_practical_20261214.csv` · 4 | <code>d5d2c4576084cfb9932612120f9e27f22b965ec60b6bdcb46b5dd800649ebd1d</code> |
| [package](../scripts/witw/tables.py) · [development_detail_depth_decision_20261214.csv](../docs/development_detail_depth_decision_20261214.csv) | `python -m research_supplement.rebuild tables` | `S2/development_detail_depth_decision_20261214.csv` · 3 | <code>6c3894b4193eacd67664d76f96f56d009c89d1b39649305c3d150e416b1cb15f</code> |
| [package](../scripts/witw/tables.py) · [development_placement_contrasts_20261214.csv](../docs/development_placement_contrasts_20261214.csv) | `python -m research_supplement.rebuild tables` | `S2/development_placement_contrasts_20261214.csv` · 56 | <code>b9bdcb5d76c83bb8df6ea1cdbf83785ba88153507cf1e6161a6668fa347ee358</code> |

</details>

<details>
<summary>S3 · 5 张表</summary>

| 脚本与输入 | 命令 | 包内路径及数据行数 | SHA-256 |
|---|---|---|---|
| [package](../scripts/witw/tables.py) · [pore.csv](../docs/boundary_20261215/pore.csv) | `python -m research_supplement.rebuild tables` | `S3/pore.csv` · 48 | <code>f74a830fefae9ec0d0c135a8b5a4decc4d50a210c19423b06cdbfe48a85805c8</code> |
| [package](../scripts/witw/tables.py) · [external.csv](../docs/boundary_20261215/external.csv) | `python -m research_supplement.rebuild tables` | `S3/external.csv` · 8 | <code>e0da6c881a141b8938503f7271cf703ff2520ee91e4bbdb5fcc30512baffa7d4</code> |
| [package](../scripts/witw/tables.py) · [development_frozen_reference_averages_20261212.csv](../docs/development_frozen_reference_averages_20261212.csv) | `python -m research_supplement.rebuild tables` | `S3/development_frozen_reference_averages_20261212.csv` · 60 | <code>5c292802d233ffdd94e2ddc188c908305f313b44041a6c6d2fafd7ba152d375e</code> |
| [package](../scripts/witw/tables.py) · [development_frozen_reference_contrasts_20261212.csv](../docs/development_frozen_reference_contrasts_20261212.csv) | `python -m research_supplement.rebuild tables` | `S3/development_frozen_reference_contrasts_20261212.csv` · 76 | <code>91422cd1c6cb4ef57ef4fe7b52a38df1779c0230c2dce4efdfde48cc40728f8c</code> |
| [package](../scripts/witw/tables.py) · [development_frozen_reference_criteria_20261212.csv](../docs/development_frozen_reference_criteria_20261212.csv) | `python -m research_supplement.rebuild tables` | `S3/development_frozen_reference_criteria_20261212.csv` · 2 | <code>fa1a28e7e7191c676024ba06558bccfb48a2042338f03ad2bef072207cb21191</code> |

</details>

<details>
<summary>S4 · 7 张表</summary>

| 脚本与输入 | 命令 | 包内路径及数据行数 | SHA-256 |
|---|---|---|---|
| [package](../scripts/witw/tables.py) · [development_gray_objective_gray_fields_20261214.csv](../docs/development_gray_objective_gray_fields_20261214.csv) | `python -m research_supplement.rebuild tables` | `S4/development_gray_objective_gray_fields_20261214.csv` · 144 | <code>377b700e12a9861b52a5d66bf4fcf80c382dfb1a0d69cba6a848af3a1b82da03</code> |
| [package](../scripts/witw/tables.py) · [development_gray_objective_pair_rates_20261214.csv](../docs/development_gray_objective_pair_rates_20261214.csv) | `python -m research_supplement.rebuild tables` | `S4/development_gray_objective_pair_rates_20261214.csv` · 20 | <code>8de3d9a48078bf99e6635bcff69f5da2c362690ef3e28467a79c8802692f77d5</code> |
| [package](../scripts/witw/tables.py) · [development_gray_objective_averages_20261214.csv](../docs/development_gray_objective_averages_20261214.csv) | `python -m research_supplement.rebuild tables` | `S4/development_gray_objective_averages_20261214.csv` · 40 | <code>19b2cf83cc57199cfce2cf843ad857736d65ef740e081e01c9f41f57d3e5a691</code> |
| [package](../scripts/witw/tables.py) · [development_gray_objective_contrasts_20261214.csv](../docs/development_gray_objective_contrasts_20261214.csv) | `python -m research_supplement.rebuild tables` | `S4/development_gray_objective_contrasts_20261214.csv` · 56 | <code>096bb552b330d510846f4df6046138ad68cf83699821583c7a21d77886bf62de</code> |
| [package](../scripts/witw/tables.py) · [development_gray_objective_directions_20261214.csv](../docs/development_gray_objective_directions_20261214.csv) | `python -m research_supplement.rebuild tables` | `S4/development_gray_objective_directions_20261214.csv` · 11 | <code>c59795be73a5d0bf2ee5afc5558d32b099b24fb9337649c4ba2aba2897cefdac</code> |
| [package](../scripts/witw/tables.py) · [development_gray_objective_practical_20261214.csv](../docs/development_gray_objective_practical_20261214.csv) | `python -m research_supplement.rebuild tables` | `S4/development_gray_objective_practical_20261214.csv` · 7 | <code>a111f44a899eab70d2fcb9b0665ba3a6ec626840011686e384c55560f2600c68</code> |
| [package](../scripts/witw/tables.py) · [development_gray_objective_decisions_20261214.csv](../docs/development_gray_objective_decisions_20261214.csv) | `python -m research_supplement.rebuild tables` | `S4/development_gray_objective_decisions_20261214.csv` · 3 | <code>f07a8e9b4d025c20013a2c7b1ce17b91001f88c51bb5c4192da88f7d44246b3d</code> |

</details>

<details>
<summary>S5 · 2 张表</summary>

| 脚本与输入 | 命令 | 包内路径及数据行数 | SHA-256 |
|---|---|---|---|
| [package](../scripts/witw/tables.py) · [projection_audit.csv](../docs/witw_20261219/projection_audit.csv) | `python -m research_supplement.rebuild tables` | `S5/projection_audit.csv` · 48 | <code>a286e9d41d4a84dcf213f95d5f092aac564d819436251eb137ca590d7aff964b</code> |
| [package](../scripts/witw/tables.py) · [query_counts.csv](../docs/witw_20261219/query_counts.csv) | `python -m research_supplement.rebuild tables` | `S5/query_counts.csv` · 4 | <code>97ae5762b886b3ef56de360e661105b8197a947473e7040d123e18ea39d2a37b</code> |

</details>

## 如何解释复核结果

- 这里的校验值用于识别特定交稿文件。跨平台字体、渲染库或压缩库会影响文件字节。先检查原始 CSV、图对整数和数值误差，再单独报告渲染差异。
- [实验条件、负结果和缺口](evaluation/README.md)包括开发任务的复用、训练预算限制、拟合集敏感性、未通过的方向检验与未知物理来源。补充材料沿用原有冻结评价，没有覆盖历史结论。
- [原论文和补充材料索引](../docs/witw_20261219/README.md)给出全文编译与作者版投影说明。已保存论文全文的文件校验值也列入总清单。
