# 冻结预测及最小复算数据

[六终点数值包](../checkpoints/README.md)保留最大档原始整数簇号，解密后可从 512 维向量直接核对每次分配。类别与逐图匿名编号由保管人分开管理。

[cluster_counts.csv](cluster_counts.csv) 有 324 行。三档 × 三个种子 × 两个模型 × 两种拟合共 36 张列联表，每张含九个簇和九个参考类别。rank 只按本张表全部 2,209 张的簇占用降序排列，同数按原簇编号稳定排序。不同表的同名 rank 不代表同一簇。用公开交叉表无法还原逐图归属。

[核验程序](../verify.py)对每张表先算全部类别，再去掉无缺陷列重算 959 张的图对关系。九簇保留，未重新拟合。对行和、列和、格内人数各自计算二项组合数并累加，得到同簇、同类、同类同簇图对数。与[原始整数](../../docs/receipt_main_pair_totals_20261204.json)逐格比对，并复算[72 个 ARI 和 36 项配对差](../../docs/receipt_main_results_20261204.json)。

受控包中的 `work/final/inference/run/u276-n{规模}-s{种子}-{模型}.npz` 含顺序一致的 sample_ids、features、common 与 own。后两列是两组固定训练中心分别产生的原始簇号。预测收据与冻结记录在相同目录。参考标签由另一评分进程关联，原时序记录在 `evidence/final_score/receipt.json`。一套预测用于两个计分范围。

从 02 解压档导出公开汇总到一个新目录时运行以下命令。只输出汇总计数、训练轨迹及终点清单。

~~~sh
python -m research_supplement.evaluation.replay "$P/archive18" --write-aggregates "$NEW/aggregates"
~~~
