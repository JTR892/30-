# RC-M01 六个冻结模型的复核入口

[六个终点的特征摘要](evaluation/six_features.csv) · [12 套中心与 24 个 ARI](evaluation/six_centers.csv) · [划分和锚图计数](configs/lineage_summary.csv) · [裁剪图来源核对](data/lineage_counts.csv) · [17 项原始时间记录](configs/freeze_timeline.csv)

论文主比较固定 4,416 张训练图、2,209 张最终评价图，比较三个随机种子下的基线 A 和空间门控 B。**数据划分于北京时间 2026-12-04 01:21:02.405882 冻结**。六个终点的共同中心拟合使用顺序完全相同的 1,104 张训练图。现有记录可以追溯到接收的裁剪图，物理母片和焊口身份未知。

## 1　从哪里开始复核六个模型

登录有写入权限的协作者账号，在[原仓库 Releases](https://github.com/JTR892/30-/releases) 找到 **RC-M01 导师复核** 草稿，展开 Assets。请把附件保存在仓库外，保持草稿状态。

**直接查阅**　下载 **`08-six-review.zip`**，解压后进入 `archive18-review/`。先看 `endpoints.csv`，再看 `arrays.csv`、`anchors_1104.csv`、`record_lineage.csv` 和 `freeze_timeline.csv`。九张表由 02 完整权重包生成，无需运行代码。08 的文件大小为 300,016 字节，外层 SHA-256 见 GitHub 附件摘要，九张表的 SHA-256 见包内清单。

**独立复算**　下载 `00-SHA256SUMS.txt` 和下列一个普通 ZIP。00 校验单覆盖原附件，后加的 08 单独核验。

| 想核对什么 | 下载的附件 | 运行后查看 |
|---|---|---|
| 向量、中心、锚图、划分、时间和论文评分 | `01-core6.zip`，77,774,326 字节 | `rc-m01/core6-review/`。`weight_check=record_only` 表示比对训练和推理记录中的权重摘要 |
| 还要核对原始模型权重文件 | `02-archive18.zip`，978,045,248 字节。单独下载此包即可 | `rc-m01/archive18-review/`。`weight_check=file_and_record` 表示重算了 .pt 文件的 SHA-256。该包涵盖全部三档共 18 个终点 |

解压[主分支代码](https://github.com/JTR892/30-/archive/refs/heads/main.zip)，保留附件 ZIP，在包含 `research_supplement/` 的根目录用 Python 3.12 运行。以下假设附件放在 `$HOME/rc-review`。若使用 02，将命令末尾的 `core` 换成 `all`。

~~~sh
python -m pip install numpy==2.5.5
python -m research_supplement.review "$HOME/rc-review" core
~~~

[程序](review.py)先核对附件与包内文件，再按冻结顺序[重算簇号和评分](evaluation/replay.py)，最后[生成复核表](evaluation/frozen.py)。输出目录含九张 CSV 和 `SHA256SUMS`。再次运行会核对原输出。按训练原环境从权重重提训练特征，见[复核训练中心和权重](REVIEW.md#复核训练中心和权重)。

### 六个终点与论文表 2

下表列出 959 张具名缺陷图的 ARI，保留五位小数。A 为 ResNet18，B 在同一主干的 layer4 引入空间门控。每个网络从随机初始化训练到第 276 次参数更新。每行两列共用同一个冻结模型。

| 终点 ID | 组别 | 随机种子 | 共同拟合 1,104 张 | 全量拟合 4,416 张 |
|---|---|---:|---:|---:|
| `u276-n4416-s17-baseline` | A | 17 | −0.04581 | −0.04273 |
| `u276-n4416-s17-spatial` | B | 17 | +0.03447 | −0.03925 |
| `u276-n4416-s42-baseline` | A | 42 | −0.02625 | −0.02912 |
| `u276-n4416-s42-spatial` | B | 42 | −0.05290 | −0.05350 |
| `u276-n4416-s101-baseline` | A | 101 | −0.05364 | −0.05471 |
| `u276-n4416-s101-spatial` | B | 101 | −0.05020 | −0.04502 |
| **按种子配对后取平均** | **B − A** | **3 对** | **+0.01903** | **−0.00374** |

差值使用[未舍入的原始值](../docs/receipt_main_results_20261204.json)。先对 2,209 张最终图分簇，再取其中 959 张具名缺陷图的原簇号评分，其余 1,250 张为研究者定义的 good。两个范围各算 12 个 ARI。更换拟合范围后，具名缺陷的平均差值变号，逐种子差值也有正有负。[逐种子配对结果](../docs/boundary_20261215/paired.csv)

### 从终点 ID 找到具体文件

以下相对路径从 `core6/` 或 `archive18/` 起算。`s` 为 17、42 或 101，`arm` 为 baseline 或 spatial，`id` 为上表完整终点 ID。`endpoints.csv` 已逐行展开路径，记录文件 SHA-256 和锚图顺序摘要。

| 文件或字段 | 数值含义 |
|---|---|
| `work/train/run/seed{s}-n4416/{arm}.pt` | 02 中的权重，原摘要在 `work/train/run/outputs_frozen.json` 及 `work/final/inference/models/bundle.json` |
| `work/train/run/seed{s}-n4416/{arm}_clusters.npz` | `sample_ids`、训练 `features`、全量 `centers` 和 `assignments` |
| `work/train/run/seed{s}-n4416/{arm}_common.npz` | 共同拟合的 `sample_ids`、`centers` 和 `assignments`。对应特征取上行前 1,104 行 |
| `work/final/inference/models/{id}.centers.npz` | 两个中心矩阵 `common` 和 `own`。逐元素、逐字节核对训练侧副本 |
| `work/final/inference/run/{id}.npz` | `sample_ids`、最终 `features` 与两组簇号 `common`、`own` |
| `scoring/references.csv` | 评分用参考，簇分配核对完成后按匿名 ID 关联 |

## 2　特征和中心的摘要怎样核对

| 核验对象 | 每个终点 | 六个终点合计 |
|---|---:|---:|
| 训练特征 | 4,416 × 512 | 26,496 行 |
| 最终特征 | 2,209 × 512 | 13,254 行 |
| 两套 K-means 中心 | 2 × 9 × 512 | 108 个中心向量 |
| 对最终图的簇分配 | 2 × 2,209 | 26,508 次 |

特征来自编码器，经过 L2 归一化，未做 PCA。12 个特征矩阵共 39,750 行，按小端 float32 计 **81,408,000 字节**。12 套中心共 **221,184 字节**。以上为数组的数值载荷，不含文件头、ID、簇号或重复副本。[特征表](evaluation/six_features.csv)和[中心表](evaluation/six_centers.csv)记录矩阵形状、字节数与逐行 L2 范数的最小值和最大值。

输出目录内的 `arrays.csv` 对 12 个特征矩阵和 12 个中心矩阵逐项给出 SHA-256。算法为 `sha256(array.tobytes(order="C"))`，矩阵类型为 `<f4`。`centroids.csv` 逐个列出 108 个中心在原矩阵中的行号、行摘要和训练、最终分配数。原始簇号从 0 开始，各模型独立编号。公开表的 `final_sizes_desc` 按最终占用数降序列出全部九项，保留 0。17-A 全量、42-B 共同和 42-B 全量各有一个中心未分到最终图。

每个模型分别使用自己的特征拟合 K=9 个中心，随机种子 0、20 次初始化、每次最多 300 次迭代。用原中心与最终特征按平方欧氏距离重算最近中心，若并列则取第一个。另在[训练环境](environment/README.md)中运行以下命令，可独立重拟合训练中心。按最小总距离对齐簇号后，本次 12 套中心的最大坐标绝对差为 1.49 × 10⁻⁸，训练指派全部一致。[重拟合程序](evaluation/centers.py)

~~~sh
python -m research_supplement.evaluation.centers "$HOME/rc-review/rc-m01/core6"
~~~

<a name="anchors"></a>

## 3　1,104 张锚图的确切顺序

在 `anchors_1104.csv` 按 `row` 读取，每行给出从 1 开始的训练行号、从 0 开始的数组索引、匿名 ID、已知关联组和排序摘要。六个终点逐行一致，合计涉及 139 个已知关联组。锚图指参与共同拟合的图像，训练时的小批次顺序另由种子控制。

1. 在 `configs/components.jsonl` 中汇集 `role=development_linked` 的 `eligible_members`，得到 22,163 个候选 ID。资格筛选已使用来源目录与 XML 参考，排序不读取类别。
2. 对每个 ID 计算 `SHA256(UTF8("RC-M01:train:" + ID))`，输入末尾无换行。按摘要字节升序，摘要相同按 ID 升序。取前 4,416 行，前 1,104 和 2,208 行分别为两个较小训练档。
3. 将前 1,104 行与 `configs/split.csv` 中 `train_1104=1` 的记录、`work/train/view/samples.csv` 前缀、六个 `_clusters.npz` 前缀和六个 `_common.npz` 的完整 ID 序列逐行比对。
4. 计算顺序摘要时按行连接 `ID + LF`，含末行换行，UTF-8 编码，无标题。六行 `endpoints.csv` 的 `anchor_order_sha256` 应完全相同。每个模型各自计算九个中心。

[登记配置](../config/receipt_main.v1.json) · [原分配实现](../scripts/prepare_receipt_main.py) · [独立重建](evaluation/replay.py)

<a name="lineage"></a>

## 4　从裁剪图能追溯到哪里

[接收台账汇总](data/lineage_counts.csv)显示，正式样本对应 7,362 条 TIFF 接收记录，其中一张训练图有两份字节相同的原文件。按像素内容合并后保留 7,361 个代表，其中 2,474 个有配套 XML。两份原文件均保留在接收档案中。

| 角色 | 入选图像 | 已知关联组 | 物理母片编号已知 |
|---|---:|---:|---:|
| 训练 | 4,416 | 327 | 0 |
| 预留，未用于训练、拟合或选模 | 736 | 328 | 0 |
| 最终评价 | 2,209 | 980 | 0 |
| 合计 | **7,361** | **1,635** | **0** |

**协作者可查**　`record_lineage.csv` 的 7,361 行把分区、行号、匿名 ID 连到记录组，列出全图成员数、组内合格候选数和入选数。原台账用 `component` 标识关联组。旧留图 2,049 张所在的 938 组整体排除。训练、预留、最终评价和旧留图的已知组两两交集为零。[分区汇总](configs/lineage_summary.csv)

**保管人可查**　在原始接收 ZIP 中逐项核对 32,932 个 TIFF 和 13,859 个 XML，再从来源证据重建 32,676 个内容节点、62,328 条无向关联边、3,552 个连通组。图中保留不符合入选条件的中间节点。`with_record_relation` 统计具有登记关系编号的代表图像。原始文件对应表由[保管人程序](data/lineage.py)从 05 台账生成，包含原文件名，留在受控环境。[来源复核方法](data/README.md)

**母片谱系的缺口**　32,676 条原始来源记录中，`physical_source_id` 全为空，`source_group_status` 均为 `UNVERIFIED`。接收材料缺少原始母片、母片到裁剪图的映射及物理焊口记录。关联组含文件记录与影像相似线索，不能据此识别独立母片。可核实的结论是同库已知关联组隔离，物理母片和焊口的跨区情况未知。[原调查](../docs/SOURCE_EVIDENCE_REGISTER_2026-12-01.md) · [分组代码](../scripts/prepare_receipt_holdout.py)

## 5　划分在何时冻结

数据分配记录 `evidence/allocation.json` 的 `frozen_utc` 为 **2026-12-03T17:21:02.405882+00:00**，换算为北京时间如下。训练在分配冻结后 143.032535 秒启动。[完整时间表](configs/freeze_timeline.csv)逐行列出两个时区、原始相对路径和字段。

| 2026-12-04 北京时间 | 事件 | 依据 |
|---|---|---|
| 01:19:15 | 方案与分配规则登记 | [Git 提交 abb66f0](https://github.com/JTR892/30-/commit/abb66f006a304705cbc7a08cd4b42b19b781055e) 的提交者时间 |
| **01:21:02.405882** | **三个分区的分配冻结** | `evidence/allocation.json` → `frozen_utc` |
| 01:22:42.336082 | 复核分区及原始顺序 | `evidence/split_verification.json` → `verified_utc` |
| 01:23:25.438417 | 启动正式训练 | `work/train/run/outputs_frozen.json` → `started_utc` |
| 01:31:21.098226 | 18 个训练终点全部冻结 | 同一文件的 `frozen_utc` |
| 01:37:32.728935 | 最终预测全部冻结 | `work/final/inference/run/outputs_frozen.json` → `frozen_utc` |
| 01:38:20.151746 | 开启本次正式评分参考 | `evidence/final_score/receipt.json` → `reference_opened_utc` |

`allocation.json` 通过 SHA-256 关联原配置、父级分组台账及三个分区的输入封存记录。各分区的封存记录绑定样本清单和图像数组。划分复核、训练准入及最终交接记录均指向这份分配记录。`configs/split.csv` 由[归档程序](evaluation/export.py)根据原清单和分组台账整理。冻结日期取自原实验记录，精度按程序写入值列示，未经第三方授时认证。`configs/registration.json` 属于上游 FC-P04 研究。

---

[公开文件 SHA-256](SHA256SUMS) · [全部图表复算](README.md) · [附件及训练复核](REVIEW.md) · [本次核验记录](logs/reproduction.md)
