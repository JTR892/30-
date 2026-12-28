# 导师复核 · 普通 ZIP

[六个模型的路径及复核表](FROZEN_SIX.md) · [特征](evaluation/six_features.csv) · [中心](evaluation/six_centers.csv) · [划分时间](configs/freeze_timeline.csv)

用协作者账号登录 [GitHub Releases](https://github.com/JTR892/30-/releases)，找到 **RC-M01 导师复核** 草稿，展开 **Assets**。附件限授权协作者使用，请保留草稿状态。发布草稿将公开附件。

## 直接打开九张复核表

下载 **`08-six-review.zip`**，解压后查看 `00-READ-ME.txt` 和 `archive18-review/`。该包是 02 完整复算的九张输出表。原 `00-SHA256SUMS.txt` 不含后加的 08。可将 ZIP 的 SHA-256 与 GitHub 在附件旁显示的摘要比对，再在解压后的 `archive18-review/` 中执行 `shasum -a 256 -c SHA256SUMS` 核查九张表。

## 先算主结果

取[主分支代码 ZIP](https://github.com/JTR892/30-/archive/refs/heads/main.zip)，只解压主分支。将 `01-core6.zip` 和 `00-SHA256SUMS.txt` 放在仓库外同一文件夹，保留原文件名。使用 Python 3.12，在包含 `research_supplement/` 的代码根目录运行。下文以附件放在 `$HOME/rc-review` 为例。Windows 下将目录参数改为实际下载目录的完整路径。

~~~sh
python -m pip install numpy==2.5.5
python -m research_supplement.review "$HOME/rc-review" core
~~~

[程序](review.py)先核对附件摘要，再解压到附件目录下的 `rc-m01/`。有结果目录时重新核验该目录。包内有独立的原始文件校验记录。无需密码、密钥、GPU 或重新训练。六个终点是 4,416 训练档的两个模型各三个种子，每个终点有共同拟合及全量拟合两套中心。程序先用冻结的 512 维向量和原中心重新分簇，核对簇号后再关联独立评分表。预期得到 6 × 2 × 2,209 = **26,508** 次最终指派，按全体及具名子集核算 **24** 个 ARI。

959 张具名缺陷图的平均 ARI 差为共同拟合 **+0.01903**、全量拟合 **−0.00374**。这两个数均为门控组减基线组的配对平均。原始精度和逐种子结果见[配对数据](../docs/boundary_20261215/paired.csv)。

## 复核后打开哪些文件

在附件目录下打开 `rc-m01/core6-review/`，使用 `all` 时打开 `rc-m01/archive18-review/`。两者都列出主比较的六个终点。后者额外核对了权重文件本身。

| 输出文件 | 复核内容 |
|---|---|
| `endpoints.csv` | 六个终点的完整包内路径，.pt 和 NPZ 的 SHA-256，权重核对方式与锚图顺序摘要 |
| `arrays.csv`、`centroids.csv` | 12 个特征和 12 个中心矩阵的数值摘要、108 个中心逐行 SHA-256 及对应簇大小 |
| `anchors_1104.csv` | 训练前 1,104 行的有序匿名 ID、索引、组号和排序摘要 |
| `record_lineage.csv` | 7,361 张图与已知关联组、分区、未知物理来源的对应关系 |
| `six_features.csv`、`six_centers.csv` | 可与论文及公开结果核对的特征和中心汇总 |
| `lineage_summary.csv`、`freeze_timeline.csv` | 各分区组数、物理来源未知数、冻结时间和原字段 |
| `SHA256SUMS` | 以上九张表的文件摘要。逐图明细留在授权环境 |

## 按复核范围选择附件

| 任务 | 所需普通 ZIP | 命令及输出 |
|---|---|---|
| 六终点 | `01-core6.zip` | `python -m research_supplement.review "$HOME/rc-review" core` → `rc-m01/core6/`，含 81,408,000 字节原始特征、12 套中心、预测、划分和单独评分表 |
| 三档及全部权重 | `02-archive18.zip` | `python -m research_supplement.review "$HOME/rc-review" all` → `rc-m01/archive18/`，18 个终点、36 套登记中心、79,524 次指派、72 个 ARI。含六终点的计算范围 |
| 只看划分 | `03-views-01.zip` | `python -m research_supplement.review "$HOME/rc-review" split` → `rc-m01/split/configs/split.csv` 和三份样本表、三份封存记录 |
| 全部模型输入 | `03-views-01.zip` 至 `03-views-32.zip` | `python -m research_supplement.review "$HOME/rc-review" images` → `rc-m01/images/`，7,361 张二维 uint16 无损数组及划分。解压另留 8 GB |

已安装并登录 GitHub CLI 的协作者可在四条命令末尾加 `--download`，按任务下载所需附件与校验单。下载器通过当前协作者凭据读取本仓库 RC-M01 草稿和附件 SHA-256。已有完整文件时只核验。手动下载的附件可完全离线复算。核验值见草稿中对应文件的 SHA-256 与 `00-SHA256SUMS.txt`。主分支的 [SHA256SUMS](SHA256SUMS) 单独覆盖公开材料。

## 定位原始数值

- 训练分区的第 1–1,104、1–2,208、1–4,416 行分别对应三档。训练图 4,416 张，预留 736 张从未参与拟合和选模，最终 2,209 张仅作冻结评价。第 02–13 卷为训练，第 14–18 卷为预留，第 19–32 卷为最终。已知记录组无交集。母片和物理焊口身份未知。
- 在 `core6` 或 `archive18` 中，`configs/split.csv` 是同一份原划分，`work/train/run/` 中的 `*_clusters.npz` 与 `*_common.npz` 保存特征、中心和训练分配。`work/final/inference/run/` 是封存最终向量与簇分配。`scoring/references.csv` 只用于事后评分。逐字段见[终点说明](checkpoints/README.md)。
- 仅协作者可见的 03-views 分卷含模型实际读取的数组和匿名清单。保管人的 03-images.zip 另含接收的 TIFF 和 XML。像素内可能留有标记，请在授权环境使用。数据分支的密文是另一份备份，走本页流程不需要它。
- 逐图表复算与 SHA-256 见[主清单](README.md)。既有负结果和测试范围见[评价说明](evaluation/README.md)。

## 复核训练中心和权重

完成 `all` 和 `images` 后，按[原训练环境](environment/README.md)安装依赖，另留 8 GB，确保 `$P/recheck` 是尚不存在的目录。在主分支根目录运行。

~~~sh
P="$HOME/rc-review/rc-m01"
python -m research_supplement.data.views verify "$P/images" --packet "$P/archive18"
python -m research_supplement.evaluation.centers "$P/archive18"
python -m research_supplement.evaluation.stage "$P/archive18" "$P/images" "$P/recheck"
python -m research_supplement.evaluation.weights "$P/archive18" "$P/recheck"
~~~

第二条只从训练特征重拟合。1,104 档两套拟合相同，36 套登记中心对应 30 次独立拟合。最后一条在登记的 macOS MPS 环境提取 46,368 条训练向量，与原权重的归档输出逐元素比较。正式最终图仅重放原预测，不参与新一轮拟合。
