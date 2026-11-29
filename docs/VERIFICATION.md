# 当前验证入口 · 2026-11-29 · v0.7

本次任务设计复核通过：候选清单中的27,305种内容、60/10/30规划取整、25/50/100%嵌套目标数、9类参考定义、协议/分析设置和文献引用一致。核对既有筛选包35个校验条目未变，本次未重新执行全量原图审计。数量是规划值，来源分区尚未建立。

本地42项软件测试通过，v0.7 DRAFT检查按预期返回2，旧版本不能授权当前实验。论文骨架以XeLaTeX成功构建4页，并检查页面排版与引用。文献台账共20条；L06、L13–L17原记录保持不变。源码差异检查通过。这些是工程与设计验证，尚无训练、聚类性能或来源独立性结果。

本次本地记录位于Git忽略的`reports/local/`。远端同步和CI以对应提交及工作流的实际状态为准；下方保留历史记录。

## 既有数据准备与验证记录

2026-11-29：全量源文件/XML重核、候选/待核逐项复算、27,305份无损数组及模型清单独立检查通过，见[本轮报告](SCREENING_MASKING_2026-11-29.md)。本地共41项合成软件测试通过，新增模型清单标签/源链接拒绝、像素篡改检出及v0.6标签选择/学习隔离约定检查。DRAFT返回2为预期。此处不代表已训练模型或全量专业语义认证。

全量审计阶段23项合成测试、DRAFT/旧split关闭、实际审计与独立复算、论文构建见[审查与验证](CODE_REVIEW_2026-11-27.md)。随后任务包新增6项测试，本地共29项通过；四轮剩余集合和逐文件/CSV复核见[任务包汇总](REVIEW_TASK_PACKAGE_2026-11-27.md)。下方保留先前版本历史记录，不代表本次远端CI状态。

类别/规则草案阶段新增4项合成检查，共33项：无XML未知人群不变正常、同类多框与多类型区分、重复成员保留且问题按任务去重、新名称显式保留及既有证据不覆盖。私有交付复核重新校验全部原图/XML字节与原任务包，独立从原XML重计标签统计并复核逐图问题关联；详见本地草案包的`delivery_verification.json`。检查不产生专业诊断结论。

# 验证记录 v0.3 · 2026-11-24

## GitHub 云端 CI：已通过

最新工作流：`.github/workflows/ci.yml`

- 运行编号：#2
- Commit：`3a152cb59299ac42ca844d72b7ad57ca86ba1ee8`
- 运行结果：`success`
- 运行链接：https://github.com/JTR892/30-/actions/runs/45390330753

| 检查项 | 结果 |
|---|---|
| Python 3.10 合成测试 + DRAFT 门槛 | PASS |
| Python 3.11 合成测试 + DRAFT 门槛 | PASS |
| Python 3.12 合成测试 + DRAFT 门槛 | PASS |
| Python 3.13 合成测试 + DRAFT 门槛 | PASS |
| XeLaTeX 论文编译 | PASS |
| PDF artifact 上传 | PASS |

测试覆盖目录标签映射、图像级划分、嵌套训练子集、标签隔离、完全重复冲突拒绝和协议冻结门槛。DRAFT协议返回非零是预期行为，说明正式训练被正确拦截。

编译产物：`manuscript-pdf`，约 164 KB。Artifact 保留至 2026-12-08 12:08 UTC，可从上述 Actions 运行页面下载。PDF 由 CI 构建，没有自动提交到仓库。

## v0.3当时待完成的验证（历史，不作为当前入口）

| 项目 | 状态 | 验证方式 |
|---|---|---|
| 真实数据审计 | 未执行 | `make audit DATA_ROOT="/实际数据路径"` |
| 数据划分 | 未执行 | `make split`；检查数量、比例、标签隔离和报告 |
| M1 Max MPS 环境 | 未执行 | `make environment` |
| 合成数据 MPS 冒烟测试 | 脚本已加入，未在 M1 Max 执行 | 安装 `requirements-mps.txt` 后运行 `make mps-smoke` |
| SimCLR/Attention 正式训练 | 尚未实现 | 训练器与参数冻结前不得启动 |
| 真实实验分析 | 未执行 | 训练与聚类代码完成后执行 |

真实数据、路径、label map、split manifests、测试标签、检查点和训练日志不得上传公开 GitHub。CI 不读取这些本地文件，也不访问用户的 M1 Max。

## v0.3历史命令

```sh
make install
make test
make paper
make audit DATA_ROOT="/实际数据路径"
make split
python -m pip install -r requirements-mps.txt
make environment
make mps-smoke
```

DRAFT协议检查返回非零为预期。真实数据、许可、MPS、测试标签锁定和参数冻结前，不得将协议改为 FROZEN。
