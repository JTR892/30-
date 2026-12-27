# 环境与版本

从仓库根目录运行，以下均以 CPython 3.12.14、macOS arm64 为例。仅核算公开 ARI、图对和清单使用标准库。不要用 `python -O`，原研究脚本含断言。

~~~sh
python3.12 -m venv .venv-plot
.venv-plot/bin/python -m pip install -r research_supplement/environment/plot.lock.txt
.venv-plot/bin/python -m pip check
.venv-plot/bin/python -m research_supplement.rebuild all
~~~

[绘图环境](plot.lock.txt)按本次成功重绘的解释器锁定，包括 Matplotlib 3.11.2、NumPy 2.5.5、Pillow 13.0.0、pypdf 7.4.1 和 fonttools 4.69.1。使用 Arial 和 STHeiti，中文字体粗体可能回退至常规字重。无同款字体时可用 `--zh-font` 指定安装的中文 TrueType 字体。替换字体会改变 PDF 字节，必须另报差异。论文排版另需 XeLaTeX、latexmk、xeCJK 和 Fandol，见[原排版命令](../../docs/witw_20261219/README.md)。

~~~sh
python3.12 -m venv .venv-train
.venv-train/bin/python -m pip install -r requirements-training-macos-arm64.lock.txt
.venv-train/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv-train/bin/python -m pip check
.venv-train/bin/python -m unittest discover -s tests -v
.venv-train/bin/python -m unittest discover -s tests/network -v
~~~

[正式训练环境](../../requirements-training-macos-arm64.lock.txt)包括 PyTorch 2.15.0、torchvision 0.29.2、scikit-learn 1.9.1、SciPy 1.18.1 和 NumPy 2.5.5。PyTorch 的正式设备为 MPS。归档重放的向量与中心指派使用 CPU。训练脚本的隔离检查依赖 macOS 的 sandbox-exec。其他机器上的重训练轨迹不保证逐位一致。

**代码版本。** [登记](https://github.com/JTR892/30-/tree/abb66f006a304705cbc7a08cd4b42b19b781055e)在分配前保存。正式运行用到的代码由 [8504398](https://github.com/JTR892/30-/tree/85043980599e4f8c6710ea9610ca70d372c07d06) 归集。训练记录绑定的 8 个模块和启动器，以及推理引擎、启动器与依赖锁均与该版本相符。后续开发修改了 models.py 和 features.py。重放以 02 中的原版软件和 [98 项源文件 SHA-256](frozen-source.sha256) 为准。该清单的相对目录是复原的原版工程，不能直接套用到当前分支。

~~~sh
(cd "$STAGE" && shasum -a 256 -c "$SOURCE_LOCK")
~~~

此处 `$SOURCE_LOCK` 为本目录 frozen-source.sha256 的绝对路径。公共材料总清单 `research_supplement/SHA256SUMS` 的相对路径则以当前仓库根目录为准。
