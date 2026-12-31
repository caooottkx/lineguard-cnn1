# LineGuard CNN

**当手写数字被遮住两行，先找出遮挡位置，能否比单靠数据增强认得更准？**

[English](README.en.md) · [完整报告 PDF](docs/report/LineGuardCNN-Report.pdf) · [实验手册](docs/experiments.md) · [全部指标](results/comparison.csv) · [核心算法](lineguard/innovation.py)

LineGuard 用 NumPy 实现条带检测、双通道卷积网络和最近邻对照。在 UCI Optdigits 的六种模拟条带上，相同训练增强下的 CNN 准确率从 **88.43% 提升到 91.27%**。把同一检测规则用于最近邻距离，准确率达到 **94.25%**。

![两例渐变遮挡。上行数字 5 从误判为 9 恢复为 5，下行数字 2 却被完整模型误判为 1。](docs/preview.svg)

图中青色表示估计的遮挡区域。两例都准确找到了受损位置，但第二例失去了区分数字的关键笔画。样例来自种子 11、测试集索引 33 和 2。

## 先看结果

下载或克隆仓库后，用浏览器打开 `docs/index.html` 比较方法，打开 `docs/demo.html` 逐张查看预测。两页均可离线使用。

| 分类器与检测规则 | 干净图 | 渐变条带 | 六类条带平均 |
|---|---:|---:|---:|
| CNN，仅恒定条带增强 | 97.10% | 89.43% | 88.43% |
| CNN，去掉趋势判据并重训 | 96.84% | 84.22% | 88.90% |
| **LineGuard CNN** | **96.75%** | **91.56%** | **91.27%** |
| 最近邻，极差与相邻约束 | 97.94% | 87.62% | 92.02% |
| 最近邻，加入趋势检测 | 97.94% | 94.40% | 94.25% |

- **趋势检测有用。** 每行和每列先拟合直线，再检查去趋势后的灰度极差。开启该判据后，CNN 在渐变条带上提升 7.34 个百分点。
- **有些约束会失效。** 单线遮挡时，取消相邻约束能把准确率从 91.20% 提高到 94.89%。局部方块遮挡下，匹配方块增强的基线优于完整 CNN。
- **结果有适用范围。** 主实验覆盖 1,797 张测试原图、6 种填充和 14 个位置。各受损版本共享原图。CNN 汇总 5 个种子，最近邻为确定性计算。结论限于本数据集的模拟遮挡。

[配对差值与区间](results/contrasts.csv) · [其他遮挡条件](results/stress.csv) · [掩膜误差分析](results/localization.csv)

## 快速开始

在仓库根目录执行。推荐 Python 3.12，唯一运行依赖为 NumPy 2.3.5。数据、权重和参考预测已随仓库提供，安装依赖后无需联网或 GPU。

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m lineguard verify
python -m lineguard predict --model full --index 33 --fill gradient
~~~

最后一条命令应输出真实标签 5 和预测 5。把 `full` 换成 `aug` 即可复现图中的基线误判。Windows 环境见[安装说明](docs/experiments.md#环境与复现)。

## 复现实验

| 命令 | 运行内容 |
|---|---|
| `python -m lineguard summary` | 从已有预测重算表格、配对区间和结果浏览页 |
| `python -m lineguard evaluate` | 加载已有权重，重新评估 CNN 与最近邻对照 |
| `python -m lineguard train` | 从头训练 21 种配置 × 5 个种子，运行全部评估 |
| `python -m unittest discover -s tests -v` | 检查检测器、梯度、样例推理和输出保护 |

新结果默认写入 `runs/<命令名>/`。重复运行可用 `--out runs/trial-02` 选择新目录，避免覆盖原始数据。旧入口 `python reproduce.py verify` 与 `python predict.py --help` 仍然可用。

## 仓库导航

| 路径 | 内容 |
|---|---|
| [lineguard/](lineguard/) | [创新模块](lineguard/innovation.py)、[卷积网络](lineguard/cnn.py)、[训练](lineguard/run.py)、[消融](lineguard/ablations.py)、[最近邻](lineguard/classical.py)、[跨条件测试](lineguard/stress.py) |
| [data/](data/) | 按书写者划分的原始训练集、测试集与数据说明 |
| [models/](models/) | 105 份权重，程序从归档中按需读取 |
| [results/](results/) | 逐轮损失、逐图预测、准确率、宏 F1 和耗时 |
| [docs/](docs/) | [实验手册](docs/experiments.md)、[可编辑报告](docs/report/LineGuardCNN-Report.docx)、离线演示及图表 |
| [tests/](tests/) | 独立回归测试与样例核验 |

## 数据来源

E. Alpaydin 与 C. Kaynak（1998），[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)，UCI Machine Learning Repository。原始数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。遮挡、掩膜和示例图由本项目生成。详见[数据说明](data/README.md)。代码未指定开源许可证。
