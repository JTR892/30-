# 焊缝X射线图像多类别聚类研究

工作题目：不同训练样本规模下空间注意力对焊缝X射线图像多类别无监督聚类的影响。

当前方向为v0.7：按原目录/XML参考形成研究池，good为研究无缺陷参考；学习只读图像，结果固定后核对。工业验收标准按研究者说明暂搁置。建议60/10/30来源组分区、训练池25/50/100%嵌套及已知K=9；实际分区与预算未冻结。详见[新任务设计](docs/EXPERIMENT_DESIGN_v0.7.md)与[可行性/创新性复核](docs/FEASIBILITY_NOVELTY_2026-11-29.md)。

## 2026-11-29实际进展

[实施已启动](docs/IMPLEMENTATION_ROADMAP_2026-11-29.md)：独立Python 3.12.14环境已建立，MPS基础合成前后向/参数更新及42项既有测试通过；27,305条模型清单与参考表ID一致，对应数组文件均存在。完整双视图训练器和真实Pilot仍未完成。研究者确认无额外来源信息；下一工作包是内容关系证据调查与合成数据上的配对流程，来源资格未通过前不进入真实实验。

[全量筛选与标签隔离](docs/SCREENING_MASKING_2026-11-29.md)已完成：32,932个原文件逐项核对，27,457个原文件对应27,305组候选内容，5,475个原文件待核保留。good全部按本次研究定义纳入候选，像素去重后19,070组；8种具名缺陷合计8,235组。不同内容数不是独立焊口数或最终训练样本量。

模型侧已生成随机ID的无损16位数组和两列清单，与原图、目录/XML及参考标签分开。独立核验覆盖全部源文件、XML和27,305份数组，像素一致且清单没有标签/原路径。5,371组待核内容均有参考案例索引；实际视觉辅助覆盖18幅参照及25组同像素类别分歧，未冒称全量视觉认证或自动修订标签。尚无正式分区或模型训练结果。

## 2026-11-27实际进展（历史记录）

本次收到32,932张TIFF和13,859份XML。图像均完整解码，XML均解析且尺寸与对应图像一致。审计发现目录/XML类别冲突、多缺陷、重复标注冲突以及跨现成分区的完全重复。详细数字、候选定义和裁剪证据边界见[全量审计](docs/DATA_AUDIT_2026-11-27.md)及[机器汇总](docs/data_audit_summary.json)。

当时数据资格为 **HOLD**；11月29日已按新的研究参考定义形成上述候选池。47张不同图像完成AI视觉分诊，专业语义核验仍待完成。用户确认good代表合格，但目前没有原始底片和标注规范；不能把AI抽查当作全部图像的专业判读认证。尺寸不证明逐张裁剪史，像素去重数不等于独立焊口数。

本次为预分区审计，包含对现成train/val/test目录标签的访问；这些目录不构成尚未接触的最终测试集。正式测试、来源连通组与协议须后续冻结。没有模型训练或聚类实验结果。

第一步整理已将重复、类别、名称与坐标问题合并为[1,884个去重复核任务](docs/REVIEW_TASK_PACKAGE_2026-11-27.md)，覆盖2,140个原图文件，其余30,792张有完整剩余记录。原图/XML保留；任务包已完成四轮剩余集合独立复算，专业类别裁决与数据资格仍待完成。

[类别字典](docs/LABEL_DICTIONARY_DRAFT.md)与[标注判读规则](docs/ANNOTATION_RULES_DRAFT.md)v0.1草案已完成，保留11项原始名称/人群声明并列出[20项人工确认问题](docs/HUMAN_CONFIRMATION_DRAFT.md)。全部原任务和逐图记录已关联到问题；标准适用性、专家定义和裁决字段保持待确认。公开术语资料的访问深度单列于[专门台账](docs/ANNOTATION_REFERENCES.md)。

## 审计与代码状态

已实现：

- 逐图完整解码、16位/通道/帧数与尺寸登记；
- 同目录同主名XML解析、filename/尺寸/对象类别/坐标包络检查；
- 文件字节与未经归一化的像素SHA256，重复、标注集合和跨分区冲突检查；
- 保留多标签及未知状态，生成全量私有问题队列；
- 独立字节重哈希与XML复算；有限文件名候选的逐像素重叠诊断。

主入口：

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
# 先依据真实结构填写本地配置，输出使用新的空目录。
python -m weldstudy.xml_audit --root /actual/data/root \
  --config config/xml_audit.local.json --out reports/audit/NEW_VERSION
python scripts/verify_xml_audit.py --root /actual/data/root --audit reports/audit/NEW_VERSION
python -m weldstudy.protocol --config config/protocol.json
```

`/actual/...`为示例。本地配置结构见[示例](config/xml_audit.example.json)。审计读取原始数据，输出在原始目录之外；不修复框、不重标、不移动文件。

`config/protocol.json`现为v0.7 DRAFT，CLI应返回2；[v0.6](config/protocol.legacy_v0.6.json)、[v0.5](config/protocol.legacy_v0.5.json)和[v0.4](config/protocol.legacy_v0.4.json)保留历史。旧二分类`audit.py`/`split.py`和split CLI不用于新分区。筛选缓存及[规划数量](docs/experimental_budget_20261129.json)不替代来源分组、实际清单或独立Pilot协议。

可以开始环境与训练器实现、合成双视图/空间分支检查和来源调查；工业验收标准不是启动条件。尚未完成来源合格的正式分区、完整SimCLR/Attention训练器、真实图像Pilot及正式聚类分析；逐图专业语义认证据实另记，不补写为已完成。

## 研究边界

- 目录/XML参考标签可用于候选资格筛选；固定池后规模抽样不读参考标签。类别不进入训练损失、PCA/K-means拟合、checkpoint或参数选择，结果固定后才评价；外部监督预训练如使用须披露。
- 同一焊口、源图及重复连通组件不能跨分区；未知来源不冒称独立。
- 多缺陷图保留多标签，未知标签不当正常，`其它缺陷`待专业定义，焊缝标签暂按辅助区域登记。
- K值、类别、预算、主对比和统计方案待审计及训练侧Pilot后冻结；不沿用K=2作为多类别默认值。
- 测试不参与拟合、调参或checkpoint选择。热图与几何变化不单独证明因果机制，灰度不替代曝光记录。
- 保留零效应、负效应、失败和覆盖范围；不把合成测试、CI或数据审计写成模型实验成功。

## 文档和计划

[研究任务书](docs/RESEARCH_BRIEF.md) · [分析计划](docs/ANALYSIS_PLAN.md) · [当前状态](docs/STATUS.md) · [资源](docs/RESOURCES.md) · [代码审查](docs/CODE_REVIEW_2026-11-27.md) · [修订后进度计划](docs/ONE_MONTH_MANUSCRIPT_PLAN.md) · [变更记录](docs/PROTOCOL_CHANGELOG.md)

**12月19日交付**：新增[验收产物、标准与替代路线](docs/ACCEPTANCE_2026-12-19.md)，按完整实验阶段稿A、预实验/部分实验阶段稿B、数据与方法工程包C验收。12/09依据有效Pilot与资源决定完整实验排期，12/18复核。零效应和负效应可构成合格完整结果；没有实际运行时交付对应阶段材料。活动交付日由12/20改为12/19，历史记录保留，实验协议仍为DRAFT。

论文为未填模型结果的通用LaTeX骨架，并非官方期刊模板。编译：

```sh
cd paper
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

论文台账共24条，实际阅读深度见[LITERATURE_ACCESS](docs/LITERATURE_ACCESS.md)。关于6∶1∶3、九类构成和稀有类取舍，新增[10篇定向文献对照及比例复算](docs/SPLIT_CLASS_COMPOSITION_REVIEW_2026-11-29.md)；来源组分层为修订建议，未替换活动配置。既有8条标注术语资料单列[专门台账](docs/ANNOTATION_REFERENCES.md)。原始工业图像/XML、用户PDF、真实路径、逐图清单、审阅图、权重与训练产物不上传公开GitHub。公开内容为通用代码、协议、草案与聚合结论。
