# 评价、独立重放和已知问题

协作者可按[免密复核](../REVIEW.md)解开 01 或 02，程序会按封存的原始行序重算指派和评分。复算主结果只需 Python 和 NumPy。

[六终点复核入口](../FROZEN_SIX.md)列出各个模型的路径、特征、中心、1,104 张锚图和划分时间。[复核表导出程序](frozen.py)在原分配与评分重放通过后，写出匿名顺序及数值摘要，结果保存在仓库外。

## 公开核算

- [类别 × 簇计数](../predictions/cluster_counts.csv) → [图对算法](../verify.py) → [72 项整数记录](../../docs/receipt_main_pair_totals_20261204.json) → [72 个 ARI、36 组配对及均值](../../docs/receipt_main_results_20261204.json)。
- [逐项指标和错误数](../../docs/boundary_20261215/pairs.csv) · [逐种子差](../../docs/boundary_20261215/paired.csv) · [拟合范围对齐](../../docs/boundary_20261215/fit_shift.csv) · [最优重编号与变化图对](../../docs/boundary_20261215/transitions.csv)。
- 从全部 2,209 张得到九簇分配后，对 959 张具名缺陷沿用原簇号。先计算各个种子 B−A，再等权平均。差值用原始精度计算。三个种子反映给定样本下的训练波动。

~~~sh
python -m research_supplement.verify
python -m scripts.verify_receipt_main_counts
python -m scripts.verify_boundary
python -m research_supplement.rebuild development
~~~

前三条只读公开文件。最后一条使用绘图环境依次复核九组开发对照。原始单步损失和最终评价的 ARI 衡量不同任务，不能相互替换。

## 从归档复核与独立重训练

直接复核论文使用[只读重放](../checkpoints/README.md)。需要从原版代码另起重训练时，先按该页的 stage 命令在外部新目录还原代码和三部分图像，准备原接收目录 `$SOURCE` 和 05 保管人台账。不在已解压的原始模型目录或正式工作目录里启动训练。以下命令仅用于有权接触原始记录的独立重复。

在 macOS arm64 的训练环境中，从仓库根目录设置 `P`、`Z`、`STAGE`、`SOURCE` 为绝对路径，使用新的 `$STAGE`。本段假定此前未运行 stage。原训练器要求 MPS 和 sandbox-exec。工程内不放其他标签表，引用台账位于受限的 evidence 目录。

~~~sh
set -e
umask 077
python -m research_supplement.evaluation.stage "$P/archive18" "$Z/03-images.zip" "$STAGE"
cp "$P/lineage/content_groups.jsonl" "$STAGE/evidence/content_groups.jsonl"
cd "$STAGE"
export PYTHONPATH="$STAGE/src:$STAGE"
python -c 'import json,sys; json.dump(dict(dataset_root=sys.argv[1]),open("config/paths.local.json","x"))' "$SOURCE"
PLAN="$STAGE/config/receipt_main.v1.json"
W="$STAGE/work"
E="$STAGE/evidence"
R="$E/content_groups.jsonl"
python -m scripts.run_receipt_main_training --plan-path "$PLAN" --work "$W" --private "$E" --source "$SOURCE" --reference "$R" --check-only
~~~

预期通过只读训练视图和拒绝读取校准、最终、标签、源图的探针。以下为新重复的训练、检查、固定中心推理与解锁评分命令。原始训练程序将共同拟合与全量拟合一起封存，评分脚本逐一复核训练权重、中心和最终分配后才读参考类别。两个命令块在同一 shell 中执行。

~~~sh
python -m scripts.run_receipt_main_training --plan-path "$PLAN" --work "$W" --private "$E" --source "$SOURCE" --reference "$R" >"$E/repeat-training.log" 2>&1
python -m scripts.verify_receipt_main_training --plan-path "$PLAN" --work "$W" --private "$E"
python -m scripts.evaluate_receipt_main predict --plan-path "$PLAN" --work "$W" --evidence "$E" --reference-path "$R" --allocation-path "$E/allocation.json"
python -m scripts.evaluate_receipt_main score --plan-path "$PLAN" --work "$W" --evidence "$E" --reference-path "$R" --allocation-path "$E/allocation.json" --historical-registration "$P/archive18/configs/registration.json" --public-output "$E/repeat-aggregate.json"
~~~

预期输出为新目录中的 9 个训练对、18 个终点、两份 outputs_frozen.json 和独立评分结果。原始模型与预测不变。新运行记录应另行命名，报告软硬件差异，禁止按最终集反馈挑选种子、调参或覆盖正式结果。已实际核对的步骤见[核验记录](../logs/reproduction.md)。

## 负结果、失败条件与尚未完成的部分

| 观察 | 解释限制与证据 |
|---|---|
| 4,416 档共同拟合的三次缺陷 ARI 差为 +0.08029、−0.02665、+0.00344。平均 +0.01903。全量拟合平均 −0.00374 | 各个种子在最大档的符号未翻转。平均排序依赖中心拟合范围。不同拟合集同时改变数量和构成。见[正式结果](../../docs/RECEIPT_MAIN_RESULTS_2026-12-04.md) |
| 959 张具名图的 15 项不同配对中，8 项少错并、多拆散，7 项相反 | 1,104 档两种拟合相同，每种子只计一次。全体 2,209 张有不同结果。见[图对明细](../../docs/boundary_20261215/paired.csv) |
| 开发中固定主干和起点中心，空间加权换簇率为 1.08% 和 1.67% | 仅限开发诊断，三折与单组有图像复用。未独立证实焊接物理机制。见[几何分解](../../docs/boundary_20261215/geometry.csv) |
| 气孔与未焊透的局部缓解伴随类内拆散代价，灰度开窗和解耦损失的 11 项双范围方向检验经 Holm 校正后无一通过 | [错并权衡与历史勘误](../../docs/DEVELOPMENT_PORE_MIXING_2026-12-12.md) · [灰度与损失](../../docs/DEVELOPMENT_GRAY_OBJECTIVE_2026-12-14.md)。未证实稳定收益，亦未检验等效性 |
| 固定更新次数使三档单图重复 4、2、1 次，单组查询只来自一个记录关联组 | 未分离样本量与重复次数。开发结果不作为独立外部验证 |
| 现场母片、焊口标识及原始裁剪对应表缺失 | 只能验证同库已知记录组隔离。新焊口泛化、工业验收和原判读独立鉴定均未完成。发表授权仍需按原协议核实 |

正式主实验与开发试验的配置分别留存。论文所用旧图及训练侧的逐图资料按受控清单定位。未重新执行全部开发训练、现场重采或独立盲判。
