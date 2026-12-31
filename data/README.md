# 数据来源与授权

E. Alpaydin 和 C. Kaynak（1998），Optical Recognition of Handwritten Digits，UCI Machine Learning Repository。[数据集 DOI](https://doi.org/10.24432/C50P49) · [官方数据说明](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) · [原始压缩包](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip)

数据按 [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) 许可分发。随包保存本项目实际使用的三个原始文件，内容未改动。

|文件|内容|
|---|---|
|optdigits.tra|训练集，30 名书写者，3,823 条|
|optdigits.tes|独立书写者测试集，13 名书写者，1,797 条|
|optdigits.names|原作者的数据说明及类别统计|

每条记录的前 64 列为 8×8 计数矩阵按行展开的数值，范围为 0 至 16，最后一列是类别 0 至 9。训练集与测试集没有再合并或重新划分。训练和测试时模拟遮挡，案例页和报告使用从原始数据计算的图像及掩膜。数据包未重复保存可由代码生成的每个受损版本。原始 32×32 二值图未用于实验。

使用 [run.py](../lineguard/run.py) 的 cases 和 [stress.py](../lineguard/stress.py) 的 stress_cases 可按固定顺序重建全部测试输入。[verify.py](../lineguard/verify.py) 校验原始训练、测试文件的 SHA-256 值。安装 NumPy 后无需联网读取数据。
