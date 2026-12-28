# 模型终点、冻结特征与中心

**[六个冻结终点的文件路径和核验步骤](../FROZEN_SIX.md)** · [特征矩阵](../evaluation/six_features.csv) · [中心与评分](../evaluation/six_centers.csv)。运行 `core` 导出矩阵、文件及顺序的 SHA-256。运行 `all` 还会直接读取权重核验。

[终点清单](endpoints.csv)中每一行对应一次终点训练。主比较有六个终点，即最大档的 A（baseline）、B（spatial）各三个种子。全矩阵另含两个小档，共 18 个终点。每个网络在更新 276 次后固定。

## 导师免密核验

登录协作者账号后，从 [RC-M01 发布草稿](https://github.com/JTR892/30-/releases)下载 `01-core6.zip` 和 `00-SHA256SUMS.txt`。从主分支根目录运行 `python -m research_supplement.review "$HOME/rc-review" core`，目录替换为附件所在文件夹。该包可核验六个终点、12 套中心和 24 个 ARI。全矩阵用 `02-archive18.zip` 和 `all`。见[附件和操作说明](../REVIEW.md)。

## 从公开的数值密文核验最大训练档

[加密数值包](https://github.com/JTR892/30-/tree/rc-m01-data-v1/research_supplement/checkpoints/ciphertext) · [逐文件字节与 SHA-256](six_encrypted.csv) · [下载及核验脚本](../evaluation/six.py)

12 份密文共 73,194,352 字节，按 3 个种子、2 个模型、训练与最终评价两个分区命名。只含浮点特征、训练中心和整数簇号。没有图像编号、原始文件名、XML、参考类别、训练权重和历史台账。每个文件的行序与对应分区的原始学习清单相同。若有图像集密钥，使用同一身份文件即可解密。

在主分支根目录运行，使用 Python 3.12、NumPy 和 age 1.4.0。`$IDENTITY` 指向保管人单独交接的密钥文件。解密内容默认仅在内存中核对。

~~~sh
umask 077
SIX="$HOME/rc-m01-six"
python -m research_supplement.evaluation.six download "$SIX"
python -m research_supplement.evaluation.six verify "$SIX" --identity "$IDENTITY"
~~~

预期核验 6 个终点、81,408,000 字节特征、12 套聚类中心和 26,508 次最终指派，另检查训练指派及公开簇占用、最近两中心平方距离差中位数。若需提取 NPZ 并重拟合中心，安装[训练依赖](../environment/README.md)后另运行下列命令。提取目录须尚不存在。重拟合只读训练前缀，核对误差上限为 10⁻⁶。

~~~sh
python -m research_supplement.evaluation.six verify "$SIX" --identity "$IDENTITY" --extract "$HOME/rc-m01-six-arrays" --refit
~~~

| 解密后文件 | 数值字段 |
|---|---|
| 每终点的 train.npz | features 为 4,416 × 512 的 float32 矩阵。common_centers、own_centers 各为 9 × 512。common、own 分别是 1,104、4,416 个原训练簇号 |
| 每终点的 final.npz | features 为 2,209 × 512 的 float32 矩阵。common、own 各为 2,209 个原最终簇号 |

已有数据分支的本地副本时，可给 download 增加 `--from-checkout "$DATA_REPO/research_supplement/checkpoints/ciphertext"`。公开 ARI 可由[类别与簇计数](../predictions/cluster_counts.csv)复算。需要对照每一张图的参考类别时，给 verify 增加 `--packet "$P/core6"` 或 `--packet "$P/archive18"`。程序先核验原归档，再逐元素核对所有数值矩阵。保管人从已验收的 01 或 02 重建该子集时用 `python -m research_supplement.evaluation.six pack "$P/core6" "$NEW/six" "$RECIPIENTS"`。最后一个参数为 age 公钥文件。

## 受控清单指针

下表中的 01 至 06 是保管人编号，与图像集的第 01 至 32 卷分开编号。01、02 同时用于协作者草稿。03-images 含原始文件，只在保管人处保留。草稿的 03-views 仅含模型输入数组、划分及输入记录。完整包 SHA-256 及逐项清单与资料同存。

| 逻辑包 | 可执行的核对 | 独立性 |
|---|---|---|
| 01-core6.zip → core6 | 六套训练及最终向量、12 套中心、原预测、分区、隔离参考、训练轨迹、封存总清单 | 单独即可重算 26,508 次最终指派和 24 个 ARI，未含权重文件 |
| 02-archive18.zip → archive18 | 覆盖三档的全部向量、36 套中心、原预测、18 份权重、日志、固定软件源码及配置 | 单独即可重算 79,524 次指派和 72 个 ARI，已覆盖 01 的分析范围 |
| 03-images.zip → images | 研究入选 TIFF、原配 XML、无损数组和校验索引 | 加 01 或 02 校验收件代表，加 02 可从权重复提训练特征 |
| 04-development.zip → development | 训练侧 32 组开发运行的查询向量、拟合、预测、位移与投影档案子集 | 见[开发几何及 S3](../figures/README.md) |
| 05-lineage.zip → lineage | 原始收件索引、XML 审计配置、参考台账及已知关系证据 | 保管人限制更高的原标识档，与 01 或 02 一起重建记录关联组 |
| 06-development-index.zip → development-index | 相关开发目录的历史代码、日志、配置和大文件索引 | 保管人档。开发权重等大文件按目录和 SHA-256 定位，文件数不等于独立模型数 |

每个最大档终点都有 4,416 × 512 个训练数和 2,209 × 512 个最终评价数。六端合计 6 × (4,416 + 2,209) × 512 × 4 = **81,408,000 字节**，仅为 float32 特征，压缩包大小另计。每套中心为 9 × 512。共同拟合使用同一组训练图，各自计算中心。1,104 档重复引用同一拟合，36 套记录对应 30 次独立拟合操作。

## 在归档里定位文件

将前缀 `work/train/run/seed{17|42|101}-n{1104|2208|4416}/` 记作训练目录。下列路径相对于解压后的核心包或完整包。

| 归档成员 | 内容 |
|---|---|
| 训练目录中的 `{baseline,spatial}.pt` | 权重、训练配方与最终步数，仅 02 包 |
| 训练目录中的 `{模型}_clusters.npz` | 按本档顺序的 sample_ids、features、assignments 和全量拟合 centers |
| 训练目录中的 `{模型}_common.npz` | 前 1,104 张的 ID、共同拟合 centers 和训练指派。向量取上项前缀 |
| 训练目录中的 `pair_summary.json`、`pair_frozen.json` | 每一步损失、配对批次摘要、原训练信息与文件绑定 |
| `work/final/inference/models/u276-n{规模}-s{种子}-{模型}.centers.npz` | 推理时的 common、own 两套中心 |
| `work/final/inference/run/u276-n{规模}-s{种子}-{模型}.npz` | 评价顺序、512 维向量及两套逐图簇号 |
| `work/train/run/outputs_frozen.json`、`work/final/inference/run/outputs_frozen.json` | 原始总封存记录。01 只读取最大档子集，02 可覆盖全部终点 |

## 复核顺序

先核对保管人提供的 SHA256SUMS。将 01 或 02 解压到仓库外 `$P`。以下命令在原仓库根目录、安装[训练依赖](../environment/README.md)后执行。第一行只需要 NumPy。

~~~sh
python -m research_supplement.evaluation.replay "$P/core6"
python -m research_supplement.evaluation.replay "$P/archive18"
python -m research_supplement.evaluation.centers "$P/archive18"
~~~

前两条从冻结特征按平方欧氏距离取最近中心，核对原始簇号、两套中心、类别支持数、图对整数、ARI 和公开计数。同时核对图 4 的跨拟合交叉表、簇占用和最近两中心的平方距离差中位数。第三条只用训练向量重新运行 K-means，按最小总距离对齐无意义的簇号，核对中心坐标与训练指派。未选取新超参数。重拟合的数组只留在内存中。

以下需要 02 和已还原的[模型输入目录](../data/README.md) `$VIEWS`。若持有 03，也可在第一条命令中将 `"$VIEWS"` 换成 `"$Z/03-images.zip"`。`$STAGE` 指向仓库外不存在的新目录。预留约 7 GB 空间。

~~~sh
python -m research_supplement.evaluation.stage "$P/archive18" "$VIEWS" "$STAGE"
python -m research_supplement.evaluation.weights "$P/archive18" "$STAGE"
~~~

第一条校验原版软件和数组，建立全新的输入目录。第二条在登记的 MPS 环境中，使用原编码器对三档训练视图前向推理，逐项比较 46,368 条特征。未再次推理最终集。原始训练与最终预测的独立运行方法见[评价与实验流程](../evaluation/README.md)。
