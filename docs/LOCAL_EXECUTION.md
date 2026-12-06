# 本地审计执行说明 · v0.7 · 2026-11-29

复算已完成的同库实验 RC-M01 时，在仓库根目录执行 `python3 -I -S scripts/verify_receipt_main_counts.py`。该命令读取公开聚合计数。获授权的本地训练与封存材料见[同库主实验报告](RECEIPT_MAIN_RESULTS_2026-12-04.md)。下文记录11月29日的数据审计流程。

原始图像/XML始终只读，详细产物均保存在Git忽略的reports/audit/。真实路径只写config/paths.local.json；按实际目录填写config/xml_audit.local.json，结构见xml_audit.example.json。

2026-11-29实施启动已建立项目内`.venv`，解释器为Python 3.12.14。当前系统默认`python3`为3.9.6，不用于该项目。下面旧示例中的`python`均需先激活该环境，或替换为`.venv/bin/python`：

```sh
source .venv/bin/activate
python -m pip check
python -m unittest discover -s tests -v
```

已安装版本记录于macOS arm64依赖快照。复建时先用Python 3.12建立虚拟环境，安装该快照，再执行`python -m pip install --no-deps -e .`。该环境已测试配对模型、双视图更新和固定中心分配。 [依赖快照](../requirements-training-macos-arm64.lock.txt) · [合成复现命令](NETWORK_IMPLEMENTATION_2026-11-30.md#复现)

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python -m weldstudy.xml_audit --root /actual/data/root \
  --config config/xml_audit.local.json --out reports/audit/NEW_EMPTY_VERSION
python scripts/verify_xml_audit.py --root /actual/data/root --audit reports/audit/NEW_EMPTY_VERSION
# 可选：有限文件名候选平移重叠诊断，不证明已经排除所有近重复/同源
python scripts/check_content_overlap.py --root /actual/data/root --audit reports/audit/NEW_EMPTY_VERSION
python -m weldstudy.protocol --config config/protocol.json
```

最后一项在当前v0.7 DRAFT下必须返回2。旧binary split入口不用于新研究。工业验收暂搁置；环境与训练器/合成验证可立即开始，实际来源分区和真实Pilot另行冻结。新设计与规划数见[EXPERIMENT_DESIGN_v0.7.md](EXPERIMENT_DESIGN_v0.7.md)。

## 逐图筛选和模型端标签隔离

```sh
python -m weldstudy.prepare --audit reports/audit/AUDIT_VERSION --root /actual/data/root \
  --out reports/audit/NEW_SCREEN_VERSION --model-view work/masked-pool/NEW_VERSION
python scripts/verify_prepared_pool.py --audit reports/audit/AUDIT_VERSION --root /actual/data/root \
  --screen reports/audit/NEW_SCREEN_VERSION --model-view work/masked-pool/NEW_VERSION
```

私有筛选表与模型缓存必须分开，原图/XML不覆盖。`MaskedArrayDataset`只读取两列随机ID清单并返回uint16像素，没有目标标签或原始路径。模型缓存尚未划分；其存在不授权把全部内容用于训练和最终评价。参考表在结果固定后核对，见[本轮规则](SCREENING_MASKING_2026-11-29.md)。

outputs：images.csv/jsonl逐图、objects.csv逐对象、xml_records.jsonl逐XML、dimensions.csv全尺寸、review_queue.csv全量待专业语义复核、duplicates报告，以及independent_verification.json复算。输出目录非空时全量审计拒绝覆盖，以保留历史。

## 合并去重复核任务

在完整审计后，以同一真实数据根目录构建新的私有任务版本：

```sh
python -m weldstudy.review_tasks --root /actual/data/root \
  --audit reports/audit/AUDIT_VERSION --out reports/audit/NEW_TASK_VERSION
python scripts/verify_review_tasks.py --root /actual/data/root \
  --audit reports/audit/AUDIT_VERSION --package reports/audit/NEW_TASK_VERSION
python scripts/render_review_tasks.py --package reports/audit/NEW_TASK_VERSION
```

独立验证重新读全部原图/XML并核对CSV，失败返回2。HTML与JPEG只供定位，原始TIFF链接保留；专业复核在原图上进行，结论另存版本。构建程序拒绝覆盖已有非空输出。完整任务范围、合并规则和本次统计见[交付汇总](REVIEW_TASK_PACKAGE_2026-11-27.md)。

## 历史v0.1类别与规则草案的问题关联

```sh
python -m weldstudy.annotation_draft --audit reports/audit/AUDIT_VERSION \
  --package reports/audit/TASK_VERSION --out reports/audit/NEW_DRAFT_VERSION
```

默认读取`config/taxonomy.draft.json`与`config/annotation_questions.draft.json`。输出全量逐图问题范围、与既有任务的关联、原标签统计和空白人工填报表；选择器仅表示复核范围，不生成诊断、排除、训练子集或K。既有审计、任务包和原始目录作为只读输入，输出必须为独立新目录。专家定义、适用标准和实际确认字段保留待填。

47张不同图像的本地AI抽查已经完成；专业缺陷分类仍待标注人员依据规范复核。图库生成脚本只读取已固定的visual/selection.json，需提供本地CJK字体；图库不上传GitHub。

当前可运行`make test-network PYTHON=.venv/bin/python`及`weldstudy.synthetic_run`的CPU与MPS入口。真实双视图吞吐、峰值内存和预处理选择留待冻结范围内的预实验。 [计划](ONE_MONTH_MANUSCRIPT_PLAN.md)
