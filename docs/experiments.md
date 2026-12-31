# LineGuard CNN 实验手册

[仓库首页](../README.md) · [论文 PDF](report/LineGuardCNN-Report.pdf) · [原始对照](../results/comparison.csv) · [配对区间](../results/contrasts.csv) · [跨条件结果](../results/stress.csv)

## 主要结论

在 8×8 灰度矩阵中，逐行、逐列拟合直线，用原始极差和去趋势后的残差极差检测遮挡。完整 CNN 将掩膜内像素填为中灰，同时把掩膜作为第 2 个通道。检测阶段不使用真实条带位置。该改动针对当前场景设计，未作学术首创性认定。

|检验目的|对照|结果与解释|
|---|---|---|
|排除单纯增强的贡献|相同恒定条带增强下比较 aug 和 full|六类双线平均从 88.43% 升至 91.27%，五次配对均提高。干净图从 97.10% 降至 96.75%|
|趋势检测是否有效|range_only 和 full|渐变带从 84.22% 升至 91.56%，平均提升 7.34 个百分点|
|是否依赖分类器|knn_paired 和 knn_trend|最近邻的双线平均从 92.02% 升至 94.25%，超过完整 CNN|
|相邻约束是否必要|no_pair 和 full|双线只差 0.02 个百分点。单线时去掉相邻约束从 91.20% 升至 94.89%|
|填补方式是否关键|局部均值与中灰|91.33% 和 91.27%，配对差值区间含 0，不能据此认定局部均值稳定占优|
|形状是否影响效果|4×4 中灰方块|匹配方块增强为 87.67%，完整 CNN 为 79.60%，不宜直接迁移到局部遮挡|

表中平均准确率均基于未舍入结果。比较的是同一公开数据集上的模拟损坏，观察早期结果后补做了多项对照，测试集并非首次使用。结论仅适用于当前输入和实验条件。

## 环境与复现

先解压整个目录，在仓库根目录（包含 requirements.txt）打开终端。已在 macOS arm64、Python 3.12.16 和 NumPy 2.3.5 上测试。无需 GPU，安装依赖后不再下载数据或模型。

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m lineguard verify
~~~

Windows 可用 `py -3.12 -m venv .venv` 创建环境，使用 `.venv\Scripts\python.exe` 代替下列命令中的 `python`。

|运行目标|命令|读取和写入|
|---|---|---|
|验证数据、权重、样例推理、预测维度及主要统计| `python -m lineguard verify` |读取随包文件|
|使用已存预测重算结果、置信区间与浏览页| `python -m lineguard summary` |新建 runs/summary|
|加载全部权重重评，含最近邻、扩展测试与耗时| `python -m lineguard evaluate` |新建 runs/evaluate|
|从头训练并完成上列全部实验| `python -m lineguard train` |新建 runs/train|

重复执行时用 `--out 新目录名` 指定未使用的路径，如 `python -m lineguard train --out runs/trial_02`。以上入口保留原始结果。请从根目录使用命令行入口，内部模块单独执行时可能写入参考结果目录。Word 和 PDF 为此次实验的固定版本，不随重跑改写。跨平台的数值库和硬件可能影响末位结果，耗时依赖设备与负载。

### 单张图推理

~~~bash
python -m lineguard predict --index 33 --fill gradient --axis H --start 2 --model aug
python -m lineguard predict --index 33 --fill gradient --axis H --start 2 --model full
python -m lineguard predict --index 33 --fill gradient --axis H --start 2 --model knn_trend
python -m lineguard predict --index 2 --fill gradient --model no_pair --seed 11
~~~

上述首例的真值为 5，增强 CNN 判为 9，完整 CNN 判为 5。位置与测试图索引从 0 起算。自带样本用 `python -m lineguard predict --csv sample.csv --model full`，CSV 需为无表头 8 行 8 列的 0 至 16 灰度值，暗底亮字。参数列表用 `python -m lineguard predict --help`。真实位置组只用于受控实验，推理界面不开放该选项。

使用重训结果推理时，指定新的权重目录。

~~~bash
python -m lineguard predict --weights-dir runs/train/models --model full --index 33 --fill gradient
~~~

## 实验配置与代码索引

所有模块都在 [lineguard 目录](../lineguard/)。分类器与检测器分开实现。要复查一个对比，先在下表找到配置名，再从 [全量结果](../results/comparison.csv) 查看指标。每个配置的逐次结果保存在 [all_seeds.csv](../results/all_seeds.csv)。

共 21 种 CNN 训练配置，每种使用 11、23、37、51、79 五个种子，形成 105 份权重。另有 1 项仅推理时的消融和 4 个确定性最近邻对照，共 26 行评价结果。最近邻直接读取训练库，无独立权重。已知位置参照需额外信息，不参与可部署模型的公平排名。

|代码名|变化|实现文件|
|---|---|---|
|clean_cnn、aug|不遮挡训练、标准恒定条带增强|[run.py](../lineguard/run.py)|
|replace、mask、full|只替换、只增加掩膜、两者同时使用|[innovation.py](../lineguard/innovation.py)、[run.py](../lineguard/run.py)|
|rich_aug、rich_full|混合增强对照及完整方法|[run.py](../lineguard/run.py)|
|range_only、no_affine|取消趋势检测并重训、仅在推理时关闭|[run.py](../lineguard/run.py)|
|rows、cols、no_pair、residual_only|单向检测、取消相邻约束、只用残差|[ablations.py](../lineguard/ablations.py)|
|tau1、tau4|残差阈值改为 1 或 4，原始极差阈值仍为 2|[ablations.py](../lineguard/ablations.py)|
|zero、visible_mean、local_mean|零值、全局可见均值、5×5 局部可见均值填补|[ablations.py](../lineguard/ablations.py)|
|median、square_aug、pixel_aug|中值滤波、等面积方块增强、独立随机灰度条带增强|[ablations.py](../lineguard/ablations.py)|
|oracle|训练与测试均用生成器位置作中灰填补及掩膜通道|[ablations.py](../lineguard/ablations.py)|
|knn_plain、knn_range、knn_paired、knn_trend|普通最近邻、逐线极差、加相邻限制、再加趋势检测|[classical.py](../lineguard/classical.py)|

- `cnn.py` 实现卷积网络、反向传播、Adam 和 32 个方向的梯度检查。输入形状为批量×8×8×2，经过两层有效卷积和两层全连接，共 18,418 个参数。固定 30 轮，批量 128，前 22 轮学习率 0.002，后 8 轮 0.0006。
- `innovation.py` 的 candidate_lines、detect、fuse 依次对应报告式（1）至（6）。趋势检测的默认残差极差阈值为 2.5，相邻至少两条候选线才能标记。最近邻按同一掩膜跳过像素，CNN 使用独立掩膜通道。
- `stress.py` 冻结 8 组模型，比较单线、三线、反向渐变、交替亮度及局部方块。每张原图增加 96、72、14、14、25 种测试变体，共 221 种。各项单列，未用于挑选 CNN 训练轮次。
- `compare.py` 计算六类平均、横纵分项、宏 F1 与 10,000 次配对图像重采样区间。先对每张图的种子与位置取均值，再重采样 1,797 张原图，保留方法间配对。区间不包含重新训练的波动，未按书写者聚类或校正多重比较。
- `diagnostics.py` 计算掩膜误检、按类别及位置的表现、两类分类器对相同图的预测分歧。`benchmark.py` 在批量 1 和 128 下各预热 2 轮，按 9 次计时的中位数报告每张图的平均耗时，不含磁盘读取。
- `demo.py` 生成案例页。`viewer.py` 从 CSV 生成对照页。`verify.py` 检查数据哈希、方向选择、填补、训练样本配对、全部模型在固定渐变位置上的预测和汇总结果。

## 怎样保证比较条件一致

每个种子独立初始化。标准增强在每轮以 0.65 的概率覆盖两行或两列，两个方向等概率，从 7 个合法位置均匀选取起点。整条条带使用一个随机整数灰度（0 至 16）。主消融各组共享初始权重、样本次序和训练扰动。方块增强和逐像素增强共享遮挡事件，但改变几何或灰度分布。混合增强组内配对，生成恒定、随机灰、渐变及带噪渐变四种条带。

测试集的每张图先保留一份干净版本，随后按黑、中灰、白、随机灰、渐变、带噪渐变的顺序生成 6×14 个版本。每种条件先横向再纵向，均依起点递增。渐变灰度为 4 至 11，噪声为等概率的 −1、0、1。每组模型共测 1,797×84 个受损样本。报告中的“提升”指两个百分数之差，单位为百分点。

- 验证是否需要去趋势，用同一分类器比较 `full` 与 `range_only`，或比较 `knn_trend` 与 `knn_paired`。
- 验证数据增强之外的贡献，比较 `full` 与 `aug`。不能把 `clean_cnn` 与 `full` 的差值全部归于检测器。
- 验证相邻约束的边界，在 [跨条件结果](../results/stress.csv) 的 `width1`、`width3` 两组中比较 `full` 和 `no_pair`。
- 查看可重复性的范围时，区分跨种子样本标准差和图像级配对区间。后者固定了训练结果。

## 原始结果怎么查

`results/comparison.csv` 汇总全部配置。clean 是干净图准确率，damaged 是 6 种双线遮挡等权平均，sd 为 5 个种子的样本标准差，macro_f1 为受损图宏 F1，H、V 是横带和纵带。以上均采用百分数。确定性最近邻的 sd 留空。差值的单位为百分点。

|结果文件|可复核的内容|
|---|---|
|loss.csv、extra_loss.csv|原实验及新增配置逐轮交叉熵，合计 3,150 条记录|
|all_seeds.csv、positions.csv|逐种子、逐位置结果。positions 的 start 从 0 起算|
|contrasts.csv|model 减 reference 的差值、配对胜出次数、种子范围和图像级 95% 区间|
|stress.csv、timing.csv|跨条件测试与 9 轮推理计时|
|localization.csv、detection.csv、clean_masks.csv|报告表 11、附录表 A3 及干净图误检|
|digits.csv、by_start.csv|逐类别与图 2 的逐位置结果，by_start 从 1 起算|
|summary.csv、seeds.csv、paired.csv|原实验的独立汇总，包含 8 项训练和 1 项仅推理消融|

预测归档均使用 NumPy NPZ 格式。predictions.npz、extra.npz、stress.npz 中 pred 的轴依次为种子、方法、条件与位置、原图编号。classical.npz 没有种子轴。labels、modes、specs 记录真值、方法名和测试条件，含种子轴的文件另存 seeds。对任一主实验方法，去掉第 0 个干净图条件后，可按下面的方式复算平均准确率。

~~~python
import numpy as np
with np.load("results/predictions.npz") as d:
    i = list(d["modes"]).index("full")
    scores = (d["pred"][:, i, 1:] == d["labels"]).mean(axis=(1, 2)) * 100
    print(scores.mean(), scores.std(ddof=1))
~~~

示例应得到约 91.2724 和 0.3625。报告第 5、6 节及附录给出了适用边界、误判样例和统计口径。

## 文件完整性与测试

[校验清单](../SHA256SUMS.txt) 覆盖原始数据、模型归档、结果 CSV、预测归档与两份报告。在根目录执行下列命令即可复核。单元测试还会检查 32 个方向上的梯度、遮挡掩膜、最近邻距离、权重加载与首页样例。

~~~bash
python -m unittest discover -s tests -v
python -m lineguard verify
~~~

需要逐文件核对 SHA-256 时，可在根目录执行下列 Python 代码。

~~~python
from hashlib import sha256
from pathlib import Path

for line in Path("SHA256SUMS.txt").read_text().splitlines():
    expected, name = line.split("  ", 1)
    assert sha256(Path(name).read_bytes()).hexdigest() == expected, name
~~~
