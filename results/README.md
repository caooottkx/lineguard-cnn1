# 参考结果

[主结果表](comparison.csv) 对应完整发布实验。先看 `damaged`（六类双线平均准确率），再结合 `clean` 和 [stress.csv](stress.csv) 判断适用场景。百分数差值按未舍入结果计算。更详细的配置和配对规则见[实验手册](../docs/experiments.md)。

| 问题 | 文件 |
|---|---|
| 每个方法和种子各自表现如何？ | [all_seeds.csv](all_seeds.csv)、[positions.csv](positions.csv) |
| 误差是否随位置和类别变化？ | [by_start.csv](by_start.csv)、[digits.csv](digits.csv) |
| 模块贡献有多大？ | [contrasts.csv](contrasts.csv) 中的 gain_pp 表示 model 减 reference |
| 检测掩膜有多准确？ | [detection.csv](detection.csv)、[clean_masks.csv](clean_masks.csv)、[localization.csv](localization.csv) |
| 训练是否收敛？ | [loss.csv](loss.csv)、[extra_loss.csv](extra_loss.csv) |
| 批量推理的耗时如何？ | [timing.csv](timing.csv) 中的 microseconds_per_image 是平均每图微秒数 |

## 逐样本预测

| 文件 | 维度 | 内容 |
|---|---|---|
| predictions.npz | 5 × 9 × 85 × 1797 | 8 组 CNN 及 1 项只在推理时消融的对照 |
| extra.npz | 5 × 13 × 85 × 1797 | 新增的 13 组重训配置 |
| classical.npz | 4 × 85 × 1797 | 4 种确定性最近邻方法，无训练种子维度 |
| stress.npz | 5 × 8 × 221 × 1797 | 8 组冻结权重在其他遮挡条件下的测试 |

主实验数组第 0 个条件为干净图。跨条件数组使用独立的条件顺序，详见各文件的 specs。summary.csv、seeds.csv、paired.csv 仅覆盖第一轮实验，汇总比较请使用 comparison.csv、all_seeds.csv、contrasts.csv。
