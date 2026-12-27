# 图表底数与开发档案

[逐图表命令及校验值](../README.md) · [输出清单](outputs.csv) · [补充表逐文件索引](source_tables.csv) · [字段说明](../../docs/witw_20261219/data_dictionary-zh.md)

英文与中文同用一套数值和版式脚本。正文表 2、3 各有两块排版数据，按块校验。补充材料 1 的公开版包含两幅图和一张投影核验表。补充材料 2 的 S1–S5 是五组机器可读数据，并非同名的图号。公开复算不会访问私有投影或最终集图像。

## 从开发向量重建位移及作者版图 S3

04 解压至 `$P/development`。从仓库根目录运行。新建 `$NEW` 于仓库外的受控位置。该目录须与原封存材料分开。先使用训练环境。

~~~sh
D="$P/development"
A="$D/attention-detail-20261214-r1"
python -m scripts.boundary_archives --out "$NEW/geometry" development --archive "$A"
cmp "$NEW/geometry/geometry.csv" docs/boundary_20261215/geometry.csv
python -m scripts.witw.link_reference "$A" "$D/assessment" "$D/projection/coordinates" "$NEW/colors"
python -m scripts.witw.check_maps "$A" "$D/projection/coordinates"
~~~

预期核对 256 行双向几何、384 张八类列联表和首组 48 幅投影的坐标。两次读出比较始终在同一门控主干上进行。换簇率先在每折计算，再对折及配对重复等权平均。三折和单组用了复用的开发查询，不能当作独立外部测试。

用绘图环境重绘作者版，输出必须位于仓库外。命令核对全部 1,536 幅封存投影，再绘出预先规定的首组面板。

~~~sh
.venv-plot/bin/python -m scripts.witw.figures "$NEW/en" --private "$D/projection" --s3-only --pdf-only
.venv-plot/bin/python -m scripts.witw.figures "$NEW/zh" --private "$D/projection" --s3-only --pdf-only --zh
cmp "$NEW/en/aggregate/projection_audit.csv" docs/witw_20261219/projection_audit.csv
cmp "$NEW/en/aggregate/query_counts.csv" docs/witw_20261219/query_counts.csv
~~~

逐图坐标、颜色映射和 S3 图的完整 SHA-256 留在受控版清单。公开版以 48 行投影核对表和 4 行支持数追踪 1,203 个开发查询。投影仅用于可视化，正式聚类与评价未使用二维坐标。397/1,536 次投影达到 2,000 步上限。重新计算所有投影的原脚本是 [embed.py](../../scripts/witw/embed.py)，需要使用新的输出目录。
