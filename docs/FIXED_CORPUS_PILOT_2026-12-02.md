# 固定样本真实训练预实验 · FC-P01

2026年12月2日，研究者确认已交付全部可用材料，优先使用图像和参考记录相符的样本开展训练。本预实验的统计对象是一批固定的现有焊缝X射线图像。问题是在相同输入和更新预算下，两种表征模型能否完成真实训练，以及所得簇在这批图像中与现有参考类别如何对应。跨焊口评价由来源分组的v0.7方案定义。 [来源台账](SOURCE_EVIDENCE_REGISTER_2026-12-01.md) · [v0.7设计](EXPERIMENT_DESIGN_v0.7.md)

## 启动前登记

| 项目 | FC-P01固定规则 |
|---|---|
| 样本资格 | 从已完成结构核查的候选中，按像素内容去重，排除同像素而XML标注版本不同的组。缺陷组的图像文件类别与配对XML的唯一具名缺陷一致，XML身份、尺寸及坐标通过审计。`good`按研究者定义作为无缺陷参考，允许该目录的样本无XML。该规则用于参考筛选，物理来源及独立专业复判按证据状态记录 |
| 抽取与读取 | 对固定候选池以种子20261202和不透明ID的散列顺序取512种内容，抽取过程不使用类别。对所选TIFF、XML和缓存像素复核摘要。训练目录含允许清单、随机ID与uint16数组。参考表和未纳入图像置于训练进程不可读范围。训练前绑定协议、清单及数组版本，并验证实际读取权限 |
| 模型与预算 | ResNet18＋SimCLR基线与layer4后加入空间注意力的配对模型。以同一随机种子初始化公共骨干和投影头，用相同批次、增强和SGD参数。每组16张原图生成32个视图，执行96次更新，固定使用末次检查点。共享初值由参数逐项核对 |
| 图像处理 | 将完整16位灰度范围转换到浮点，等比例缩放并补边到128×192，再扩展到三个通道。两视图各自应用亮度变化及水平翻转，固定输入、强度和随机流 |
| 拟合及报告对象 | 使用同一批512张图上的512维归一化特征拟合K-means。K=9来自先验参考类别数。两组检查点、特征、中心和簇号保存并冻结后，对照私有参考，报告全体ARI、缺陷子集ARI与全体AMI，以及支持数和实际更新覆盖。所有指标均描述这批训练和拟合图像 |
| 验收证据 | 两组实际更新完成、重复曝光闭合、公共权重与空间分支权重都实际更新、损失和梯度有限、簇分配可由保存中心独立复算。检查参考表解封时序。保留偏低、零或负的配对差 |

该预实验的模型配置、预算和读取规则在首轮真实更新前固定。预训练权重获取超时，启动前登记为共享随机初值。 [机器配置](../config/fixed_corpus_pilot.v1.json)

## 12月2日实测与验收

候选池27,305种内容中，有148组同像素成员的XML标注版本不同。应用本轮规则后有27,157种内容可供抽取。抽中的512张图逐一对照原件，复验512份TIFF和164份配对XML。348张`good`采用研究者定义的无缺陷参考。八种缺陷的实际支持分别为气孔75、裂纹1、未熔合26、未焊透28、咬边12、内凹3、焊瘤8、成形不良11。

北京时间00:33:21封存输入。00:36:31通过macOS进程读取检查，确认允许图像和清单可读，原TIFF、XML、参考表、全量候选清单及队列外数组均被拒绝。两组在Apple MPS上各实做96次优化器更新，每组覆盖512张图，每张出现3次，共1,536次原图曝光。两组96个批次的样本顺序和增强视图摘要逐一相符。检查点和所有簇分配于00:36:53冻结，00:38:37读取私有参考表进行核对。

| 模型 | 更新用时，含准备（秒） | 首5步到末5步平均损失 | 有样本的簇数 | 全体ARI | 缺陷子集ARI | 全体AMI |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18＋SimCLR | 9.675 | 2.7662 → 0.6053 | 9 | 0.03037 | 0.03770 | 0.07078 |
| 同骨干＋layer4空间分支 | 7.784 | 2.8427 → 0.6818 | 9 | 0.01065 | 0.03075 | 0.04388 |

验收复算重读两份检查点和全部输入像素，按保存中心独立核对1,024个簇分配。全体和缺陷子集ARI用计数公式独立复算相符。两组骨干与投影头的权重更新通过核查，空间分支最后一步的梯度范数为0.18974，并发生了权重更新。56项数据与协议测试和17项网络与隔离测试通过。两组按基线、空间分支的顺序执行，上表时间描述单次运行。

结论为现有材料支持经筛选后开展真实图像训练。此次空间分支的全体ARI配对差为−0.01971，缺陷子集为−0.00695。两项差值均属于本固定样本和一次初始化的描述。将来若建立来源独立的评价范围，本轮已暴露的样本归入开发记录，并按可核验的来源组件排除最终评价使用。原v0.7正式运行仍为 **0/18**。 [正式实验登记](EXPERIMENT_REGISTER_v0.7.md)

## 复现入口

使用已有的本地审计版本，训练在具备MPS的macOS上执行。选择受Git忽略的全新工作和私有输出目录。逐图台账、输出冻结凭据和模型产物留在本地。

```sh
python -m scripts.prepare_fixed_corpus_pilot \
  --plan-path config/fixed_corpus_pilot.v1.json --policy-path config/selection_policy.v0.6.draft.json \
  --audit reports/audit/AUDIT_VERSION --screening reports/audit/SCREENING_VERSION \
  --candidate-view work/masked-pool/CACHE_VERSION --output work/NEW_FIXED_PILOT \
  --private reports/local/NEW_FIXED_PILOT/prepared
python -m scripts.run_fixed_corpus_isolated \
  --plan-path config/fixed_corpus_pilot.v1.json --work work/NEW_FIXED_PILOT \
  --audit reports/audit/AUDIT_VERSION --candidate-view work/masked-pool/CACHE_VERSION \
  --private reports/local/NEW_FIXED_PILOT/prepared
python -m scripts.score_fixed_corpus_pilot \
  --plan-path config/fixed_corpus_pilot.v1.json --policy-path config/selection_policy.v0.6.draft.json \
  --work work/NEW_FIXED_PILOT --private reports/local/NEW_FIXED_PILOT/prepared
```
