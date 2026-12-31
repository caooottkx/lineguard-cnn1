# 模型权重

[checkpoints.zip](checkpoints.zip) 中包含 21 种训练配置各 5 个种子的 105 份原始 NumPy 权重文件。每个成员名为 `<配置名>_<种子>.npz`。例如 `full_11.npz` 对应完整 CNN 的第一个种子。推理时直接读取归档，无需解压。

在项目根目录执行以下代码可加载单个模型。

~~~python
from lineguard.cnn import CNN
from lineguard.paths import MODELS
from lineguard.run import load, prepare

x, y = load("tes")
model = CNN.load(MODELS / "full_11.npz")
scores = model.forward(prepare(x[:8], "full"))
print(scores.argmax(axis=1), y[:8])
~~~

每个文件的 `arr_0` 到 `arr_7` 为两层卷积和两层全连接的权重、偏置，按层依次成对存储。文件只保存最后一轮参数，不含优化器历史。预测程序通过 [checkpoint](../lineguard/paths.py) 读取本地文件或归档成员。重训权重存入新运行目录的 models 子目录，不写回此归档。

- 默认种子为 11，另有 23、37、51、79。
- `no_affine` 复用 `full` 的参数，只在推理时关闭趋势检测。
- `oracle` 使用模拟器真值位置，仅用于诊断。四种最近邻配置直接使用训练库。
- [实验配置与代码索引](../docs/experiments.md#实验配置与代码索引) 列出全部方法。
