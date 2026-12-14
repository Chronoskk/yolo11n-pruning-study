# VisDrone 上的 YOLO11n 通道组剪枝

[English](README.md) · [数据来源](docs/evidence.md) · [版本记录](CHANGELOG.md) · [贡献指南](CONTRIBUTING.md)

![Python 3.12，仅依赖标准库](assets/runtime.svg) [![自动测试](https://github.com/Chronoskk/yolo11n-pruning-study/actions/workflows/replay.yml/badge.svg?branch=main)](https://github.com/Chronoskk/yolo11n-pruning-study/actions/workflows/replay.yml)

**按目标尺寸给通道组排序，能提高小目标检测精度吗？** 在固定校准集上，直接缩放、4% 预算下替换一个通道组，Small AP 比全局排序高 0.178 个百分点，仍低于未剪枝基线。但在十次随机抽样中，两种校准方式都没有显示稳定增益。

![固定校准子集上直接缩放的六档预算对比。4% 时最大秩比全局排序高 0.178 个百分点。](assets/ap-sweep-zh.gif)

[六档预算数据](data/budget.csv) · [实板报告](docs/jetson-rerun.md) · [v0.6.0](https://github.com/Chronoskk/yolo11n-pruning-study/releases/tag/v0.6.0)

本仓库配套论文 *Evaluating Scale-Conditioned Channel-Group Ranking for YOLO11n Pruning in Aerial Detection on Jetson Orin Nano*，作者为 Fengyuan Dong 和 Zexing Liu。

## 从这里开始

在仓库根目录用 Python 3.12 运行。以下命令只需标准库，无需下载权重或数据。

```sh
python replay.py
python -m jetson.pilot
python -m unittest -v
```

第一条命令核对 1%、2%、4% 预算下的 **18 条选组顺序**，以及六档预算下的 **36 个参数量**。第二条复算 18 条历史计时记录，只涉及两个模型、三轮构建。最后一条运行测试，缺少可选依赖时会跳过相应测试。

| 想做什么 | 还需要什么 | 从哪里开始 |
|---|---|---|
| 用随机模型试剪枝 | Python 3.11、剪枝依赖 | [演示教程](docs/pruning.md) |
| 复建论文剪枝模型 | 原实验十类基线权重 | [模型校验](docs/pruning.md) |
| 重算 Taylor 分数和开发集精度 | 原权重、VisDrone 数据、实验环境 | [分步教程](docs/study.md) |
| 新测 GPU 计算耗时 | 原权重生成的部署包、Jetson Orin Nano | [板端指南](docs/jetson.md) |

**复现范围**　仓库未附带原权重或数据集。新训练的权重可以单独评估，不能直接用于固定权重的评分和剪枝流程。GitHub Actions 只检查轻量流程。[Jetson 实板复测](docs/jetson-rerun.md)已完成 198 个测速窗口。[查看验证记录与限制](docs/validation.md)

## 一个通道组的差别

![第 7 层剪枝动画。全局排序移除 32–39，最大秩移除 136–143，两者均保留 184 个通道。](assets/pruning-zh.gif)

每格表示 8 个通道，数字表示选中次序。先看两行各自如何选满 9 组，再看哪些通道保留下来。[静态流程图](assets/workflow.svg) · [重建动画](docs/animations.md)

输出中的 `7.32` 表示第 7 层从编号 32 开始的通道组，通道从 0 编号。直接缩放校准、预算为 4% 时，全局排序移除 **32–39**，平均秩和最大秩排序改为移除 **136–143**。其余八组相同，三个模型均从 2,591,790 个参数减至 2,490,270 个。

## 预算和校准方式如何影响精度？

![两种校准方式下六档参数预算的开发集 Small AP](assets/budget.svg)

六条曲线均使用种子 42、优先覆盖类别与尺度组合的固定校准子集。4% 预算下，最大秩相对全局排序的 Small AP 差值在直接缩放时为 **+0.178 个百分点**，在等比例缩放并补边时为 **−0.007 个百分点**。两种变换用于校准。801 张开发集图像也用于基线模型选优。

| 4% 参数预算 | 全局排序 | 平均秩 | 最大秩 |
|---|---:|---:|---:|
| 直接缩放 · 开发集 Small AP (%) | 5.573 | 5.751 | 5.751 |
| 等比例补边 · 开发集 Small AP (%) | 5.686 | 5.679 | 5.679 |
| 直接缩放 · 官方验证集 Overall AP (%) | 15.545 | 15.820 | 15.820 |
| 等比例补边 · 官方验证集 Overall AP (%) | 15.801 | 15.804 | 15.804 |

在该预算下，同一校准方式中的平均秩与最大秩选择了相同的通道集合。在 548 张官方验证图像上，四个不同的剪枝模型均低于 **16.127%** 的未剪枝基线。直接缩放下，按[未舍入的原始评分](docs/evidence.md#precision)计算，最大秩比全局排序高 0.276 个百分点。

### 论文报告的十次随机校准（4% 预算）

各方法在每次抽样中共享同一批 256 张训练图像。下表为最大秩减去全局排序的 Small AP 差值，单位为百分点。两个 95% 置信区间均包含零。

| 校准方式 | 均值 | 95% t 置信区间 |
|---|---:|---:|
| 直接缩放 | +0.0021 | [−0.0375, +0.0417] |
| 等比例补边 | +0.0099 | [−0.0181, +0.0379] |

## 匹配数量一样，检出的目标也一样吗？

![三张开发集场景的检测框回放。编号标注在不同模型下的匹配状态有差异。](assets/detections-zh.gif)

第一张图中，两种 4% 剪枝模型都匹配了 34 个标注。全局排序匹配了编号 1 的轿车，最大秩排序匹配了编号 2 的厢式车。图中编号对应同一场景的标注，按未剪枝、全局排序、最大秩依次播放。仅作定性对比。[选图、阈值与复现方法](docs/detections.md)

## Jetson 上能否稳定加速？

![八个候选的 GPU 计算耗时平均变化及五轮达标次数](assets/timing.svg)

D、L 分别表示直接缩放和等比例补边，数字为预算百分比，G、M、X 分别表示全局、平均秩和最大秩。斜杠连接选组相同的方案。

论文表 VIII 中，D1 X 的平均耗时降幅最大，为 0.567%，但只有一轮达到 1% 的降幅。**八个候选都没有连续五轮达标。** 这里仅统计 TensorRT GPU 计算耗时，未测量完整的端到端延迟。引擎精度仅在第一次构建时评估。

## 实板复测 · 2026-12-14

五轮复测中，D4 G 的平均耗时降幅最大（0.403%），仅一轮达标。八个候选最多达标两轮，与论文关于稳定加速的结论一致。第二轮基线最慢，10 次达标中有 7 次出现在这一轮。[查看逐轮对照与复算方法](docs/jetson-rerun.md)

![Jetson 五轮 P50 变化，第二轮七个候选达标，全部五轮均达标的候选为零。](assets/cycle-sweep-zh.gif)

[静态对照图](assets/jetson-rerun.svg) · [逐轮数据](data/jetson-rerun/cycles.csv) · [重建动图](docs/animations.md)

### 测速时，GPU 的工作状态如何变化？

![五轮实板遥测回放。上方为 GPU 计算耗时 P50，下方为同一窗口的负载、频率、温度和整板输入功率均值。](assets/telemetry-zh.gif)

每帧对应一个测速窗口。198 个窗口共采集 12,721 次，窗口平均 GPU 负载为 95.51%–97.83%。横轴省略构建和等待时间，各行纵轴独立。采样包含启动与预热，曲线仅展示同时发生的变化。[窗口数据](data/jetson-rerun/windows.csv) · [GPU 负载](data/jetson-rerun/load.csv) · [本地回放说明](docs/animations.md)

运行 `python figures.py` 可重新生成四张图。[数据说明](docs/evidence.md)记录了选组规则、各项指标的定义和复现范围。
