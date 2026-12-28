# 收件、处理与数据权限

[裁剪图与母片谱系](../FROZEN_SIX.md#lineage) · [接收记录和入选内容的分区计数](lineage_counts.csv)。入选内容对应 7,362 条原 TIFF 记录，其中一张训练图有两份字节相同的原件，按内容保留一个代表。正式样本仍为 7,361 张。

[数量台账](receipt_counts.csv)按文件、不同像素内容和入选记录分列。原始数据指收到的单幅焊缝区域 TIFF 和原配 XML。研究者此前确认没有原始底片。可核查的记录关联组不等于母片编号。母片文件、裁剪图到母片的映射、物理焊口和现场采集参数均未补造。

## 从接收到正式分配

| 步骤 | 可核查的分母 | 证据 |
|---|---|---|
| 收件 | 32,932 张 TIFF、13,859 份 XML，32,676 种不同像素 | [审计](../../docs/DATA_AUDIT_2026-11-27.md) |
| 目录、XML 和重复记录筛选 | 27,457 个文件对应 27,305 种候选内容，其余 5,475 个文件保留 | [筛选](../../docs/SCREENING_MASKING_2026-11-29.md) |
| 严格候选 | 初筛中另有 148 种内容存在同像素记录的 XML 差异。27,305 − 148 = 27,157 | [规则](../../config/receipt_holdout.v1.json) |
| 记录关联与旧用途 | 22,163 种在开发关联侧，2,049 种为旧留图，2,945 种预留。合计 27,157 | [关联调查](../../docs/SOURCE_SURVEY_2026-11-30.md) · [旧留图](../../docs/RECEIPT_HOLDOUT_2026-12-02.md) |
| RC-M01 | 训练侧取 4,416，预留侧按组分出 736 和 2,209。共 7,361 种 | [划分说明](../configs/README.md) |

具名缺陷的入选使用目录与 XML 的参考信息。研究者将 good 定为无缺陷参考。只凭缺 XML 不能推断合格。筛选验证了记录的一致性，现场判读没有经独立复鉴。保留此前的[待核任务](../../docs/REVIEW_TASK_PACKAGE_2026-11-27.md)。

## 7,361 张正式研究图像

**协作者免密复核**　按[普通 ZIP 指南](../REVIEW.md)在[原仓库发布草稿](https://github.com/JTR892/30-/releases)中下载 03-views 分卷。只核验划分用 `03-views-01.zip`。在主分支根目录运行 `python -m research_supplement.review "$HOME/rc-review" split`。若已下载所有 32 卷，改为 `images`。两种方式均使用原冻结清单核验。以下为公开加密备份的恢复方法。

[原仓库数据分支](https://github.com/JTR892/30-/tree/rc-m01-data-v1/research_supplement/data/ciphertext) · [408 块密文的 SHA-256](blocks.csv) · [32 卷校验清单](encrypted_parts.csv) · [下载与拼接程序](download.py)

### 只核查划分

只需[第 01 卷](https://raw.githubusercontent.com/JTR892/30-/rc-m01-data-v1/research_supplement/data/ciphertext/rc-m01-01.zip.age.001)（867,745 字节）。在主分支根目录用 Python 3.12、NumPy 和 age 运行以下命令。`$IDENTITY` 指向单独交接的私钥文件。`$SPLIT` 选择仓库外尚不存在的目录。

~~~sh
umask 077
PARTS="$HOME/rc-m01-encrypted"
SPLIT="$HOME/rc-m01-split"
python -m research_supplement.data.download "$PARTS" --manifests-only
python -m research_supplement.data.views unpack "$PARTS" "$SPLIT" --identity "$IDENTITY" --manifests-only
~~~

解密后查看 `$SPLIT/configs/split.csv`。程序逐行核对 7,361 个匿名编号、三档训练成员资格和顺序，训练、预留、最终评价的已知组分别为 327、328、980，分区间交集为零。此项不读取图像，也不能确定物理母片归属。第 01 卷 SHA-256 为 `4aadb76ba3938b47a6ffff17cf2deb4ad8b71ca17abf0f01c73ebedc0a3f6807`。

### 恢复完整输入

只复算公开指标时，下载主分支即可。需恢复实际输入时，从主分支根目录运行以下命令。下载和拼接只用 Python 3.12 标准库。下例令 `$PARTS` 指向仓库外的目录。程序逐块比对 SHA-256，合并后逐卷比对。中断后重复同一命令会继续下载。

~~~sh
umask 077
PARTS="$HOME/rc-m01-encrypted"
python -m research_supplement.data.download "$PARTS"
~~~

如果已经有数据分支的副本，可在上条命令末尾加 `--from-checkout "$DATA_REPO/research_supplement/data/ciphertext"` 从本地拼接。两种方式的预期结果相同，均生成 `rc-m01-01.zip.age` 至 `rc-m01-32.zip.age`。单独下载主分支 ZIP 不包含密文。下载与解密合计建议预留 13 GB 可用空间，如另克隆数据分支，还要计入工作树和 Git 对象空间。

模型实际读取的三部分输入共 6,745,015,496 字节（含 NPY 头）。保留原始分辨率、位深和学习清单行序。经过 ZIP 无损压缩和 [age](https://github.com/FiloSottile/age) 加密，32 卷共 4,952,036,175 字节。此版本不含 TIFF 文件头、原始路径、XML、缺陷类别、权重或解密密钥。原图像内的像素标记可能保留，解密后的文件仅限获准的复核环境。

| [分卷](encrypted_parts.csv) | 内容 | 数量 |
|---|---|---:|
| 01 | 匿名划分表、三个分区的 samples.csv 和 input_seal.json | 7 份清单 |
| 02–13 | 训练图，含三个嵌套训练档 | 4,416 张 |
| 14–18 | 预留，未参与选模或参数更新 | 736 张 |
| 19–32 | 冻结后的最终评价 | 2,209 张 |

在仓库根目录使用 Python 3.12、NumPy 2.5.5、age 1.4.0。将 `$PARTS` 指向 32 份密文所在目录，`$IDENTITY` 指向单独交接的本地密钥文件，`$VIEWS` 指向仓库外一个尚不存在的目录。预留至少 8 GB 解密空间。密钥内容不需要粘贴到命令中。若 age 未加入 PATH，可在解密命令中加 `--age "$AGE"` 指向可执行文件的完整路径。

~~~sh
python -m research_supplement.data.views unpack "$PARTS" "$VIEWS" --identity "$IDENTITY"
python -m research_supplement.data.views verify "$VIEWS"
~~~

[恢复程序](views.py)先逐卷核对公开的密文 SHA-256，再解密。它检查全部数组的输入哈希、二维 uint16 类型、匿名编号、嵌套行序和跨分区已知组交集。还原的 `configs/split.csv` 是逐图划分记录。三部分分别位于 `train/view`、`calibration/view` 和 `final/view`。若已解压 01 或 02，可在上述任一命令末尾加 `--packet "$P/archive18"` 或 `--packet "$P/core6"` 逐字节比对七份清单。随后可按[终点说明](../checkpoints/README.md)用权重重提训练特征。

保管人按原封存目录运行[打包程序](pack_views.py)。每次加密会产生新的密文和清单，核对原实验应使用封存输入的哈希，不能要求重新加密后密文字节相同。

~~~sh
python -m research_supplement.data.pack_views "$P/core6" "$ARCHIVE/work/receipt-main-20261204-r1" "$NEW/volumes" "$RECIPIENTS"
~~~

`$RECIPIENTS` 是由 age-keygen 导出的接收方公钥文件。只有项目保管人保有与之对应的解密密钥。

## 原始收件与对照资料

原始 TIFF、XML 与来源记录留在保管人的归档目录中，按包名与内部路径定位。GitHub 提供的图像密文只包含匿名模型输入及划分资料。

- 原接收目录及其原始压缩包由保管人保存。05-lineage 中的 `audit_images.jsonl` 和 `xml_records.jsonl` 记录全部收件及原始字节校验值。另附 `content_groups.jsonl`、关联证据、候选清单和当时的 XML 审计配置。不分发匿名编号的生成密钥。
- 03-images 的 `images/receipt/` 包含正式入选像素内容各一个代表文件，共 7,361 张原样 TIFF、2,474 份原配 XML。外部索引名由匿名 ID 组成。图像内标记、TIFF 元数据和 XML 均可能包含来源信息。
- `images/{train,calibration,final}/view/arrays/` 是逐图无损 uint16 二维 NPY，未作模型缩放。`images/index.csv` 给出分区、行序、外部索引名及 TIFF、实际存在的 XML、NPY 的 SHA-256。保留未知来源字段。
- 图像进入编码器时再除以 65,535，按比例缩放、补零至 128 × 192、复制为三通道。训练视图独立水平翻转和调整亮度。推理关闭随机增强。见[预处理实现](../../src/weldstudy/augment.py)。

## 核对及重建

使用[训练环境](../environment/README.md)。`$P` 指向受控资料解压根目录，`$Z` 指向本地包目录。第二条须另有保管人资料 05，逐条检查候选资格、已知组和原评分标签。

~~~sh
python -m research_supplement.evaluation.replay "$P/core6" --images "$Z/03-images.zip"
python -m research_supplement.data.lineage verify "$P/core6" "$P/lineage"
python -m research_supplement.data.lineage verify "$P/core6" "$P/lineage" --intake-zip "$INTAKE_ZIP" --images "$Z/03-images.zip"
~~~

保管人可在上一条命令末尾加 `--trace-out "$P/crop-links.csv"`，写到仓库和原始材料之外的新文件。它逐行关联接收 TIFF、配套 XML、代表图、记录组和正式分区，含原始标识，限保管人本地核对。05 的 32,676 条来源记录均无物理来源 ID。协作者使用 `core` 生成的 `record_lineage.csv` 查看匿名关系。

最后一条将原接收压缩包 `$INTAKE_ZIP` 中的全部 TIFF、XML 与原审计逐文件比对，再将 03 的图像索引逐行连接至接收记录和分区。

仅在作者本机以原接收目录 `$SOURCE`、原归档工程 `$ARCHIVE` 和仓库外新目录 `$NEW` 操作。以下重审与再筛选写入新目录。

~~~sh
python -m weldstudy.xml_audit --root "$SOURCE" --config "$P/lineage/xml-settings.json" --out "$NEW/audit"
python -m weldstudy.prepare --audit "$NEW/audit" --root "$SOURCE" --out "$NEW/screen" --model-view "$NEW/masked"
python -m research_supplement.data.receipt --project "$ARCHIVE" --source "$SOURCE" --out "$NEW/intake-check"
~~~

重新筛选会生成新匿名编号。核对原实验时使用冻结编号与原顺序。最后一条从原档案逐文件比对收件哈希、解码代表 TIFF，与原始训练缓存逐像素比对，生成新的受控图像包。以上程序不修正原图、框或参考类别。
