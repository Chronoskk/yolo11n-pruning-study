![VisDrone 上的 YOLO11n 通道组剪枝 · 第 7 层的两种选组方案](assets/cover-zh.png)

**中文** · [English](README.md)　 /　 [快速复现](#快速复现) · [剪枝方法](#剪枝方法) · [检测精度](#检测精度) · [实板测速](#实板测速) · [研究资料](#研究资料)

[![Release v1.0.0](assets/release.svg)](https://github.com/Chronoskk/yolo11n-pruning-study/releases/tag/v1.0.0) ![Python 3.12，仅依赖标准库](assets/runtime.svg) [![Check selection](https://github.com/Chronoskk/yolo11n-pruning-study/actions/workflows/replay.yml/badge.svg?branch=main)](https://github.com/Chronoskk/yolo11n-pruning-study/actions/workflows/replay.yml)

**换一个通道组，小目标检测会更准吗？** 在固定校准子集上，直接缩放、4% 参数预算下，最大秩排序比全局排序高 **0.178 个百分点**，仍低于未剪枝基线。论文另做了十次随机校准，两种校准方式均未显示稳定增益。

**参数变少，Jetson 就会更快吗？** 五轮实板复测中，**8 个候选均未稳定加速**。达标要求是每轮的 GPU 计算耗时中位数都比同轮基线至少低 1%。

**海报数据** · 海报中的基线 P50 为 7.028 ms，见[论文表 VIII](data/timing.csv)。[后续实板复测](docs/jetson-rerun.md)的基线为 7.037 ms。两次实验均在同一轮内比较各模型与基线。

## 快速复现

**正式版 v1.0.0** · [验收记录](docs/validation.md) · [相对 v0.7.0 的改动](CHANGELOG.md)。下方命令可离线核对仓库中的实验结果。

在仓库根目录用 Python 3.12 运行。以下命令只需标准库，无需下载权重或数据。

```sh
python replay.py
python -m unittest -v test_board_report
python -m jetson.pilot
python -m unittest -v
```

只看实板结果时，运行第二条即可从 198 个窗口复算[五轮报告](docs/jetson-rerun.md)。第一条核对 **18 条选组顺序**和 **36 个参数量**。第三条单独回放早期的双模型三轮试验。最后一条运行完整测试集，缺少可选依赖时会跳过相应测试。

<details>
<summary>展开查看模型、数据与板端实验所需环境</summary>

| 想做什么 | 还需要什么 | 从哪里开始 |
|---|---|---|
| 用随机模型试剪枝 | Python 3.11、剪枝依赖 | [演示教程](docs/pruning.md) |
| 复建论文剪枝模型 | 原实验十类基线权重 | [模型校验](docs/pruning.md) |
| 重算 Taylor 分数和开发集精度 | 原权重、VisDrone 数据、实验环境 | [分步教程](docs/study.md) |
| 新测 GPU 计算耗时 | 原权重生成的部署包、Jetson Orin Nano | [板端指南](docs/jetson.md) |

**复现范围**　仓库未附带原权重或数据集。新训练的权重可以单独评估，不能直接用于固定权重的评分和剪枝流程。GitHub Actions 只检查轻量流程。[Jetson 实板复测](docs/jetson-rerun.md)已完成 198 个测速窗口。[查看验证记录与限制](docs/validation.md)

</details>

## 剪枝方法

输出中的 `7.32` 表示第 7 层从编号 32 开始的通道组，通道从 0 编号。直接缩放校准、预算为 4% 时，全局排序移除 **32–39**，平均秩和最大秩排序改为移除 **136–143**。其余八组相同，三个模型均从 2,591,790 个参数减至 2,490,270 个。

![第 7 层剪枝动画。全局排序移除 32–39，最大秩移除 136–143，两者均保留 184 个通道。](assets/pruning-zh.gif)

每格代表 8 个通道，数字是选中次序。封面浅蓝色表示共同移除的八组，橙色和青色分别标出全局排序与最大秩排序独有的选择。[静态流程图](assets/workflow.svg) · [结构化剪枝](docs/pruning.md)

## 检测精度

六档预算使用同一批 256 张校准图像，按随机种子 42 抽取，优先覆盖类别与尺度组合。4% 预算下，最大秩相对全局排序的 Small AP 差值在直接缩放时为 **+0.178 个百分点**，在等比例缩放并补边时为 **−0.007 个百分点**。两种变换用于校准。801 张开发集图像也用于基线模型选优。

| 4% 参数预算 | 全局排序 | 平均秩 | 最大秩 |
|---|---:|---:|---:|
| 直接缩放 · 开发集 Small AP (%) | 5.573 | 5.751 | 5.751 |
| 等比例补边 · 开发集 Small AP (%) | 5.686 | 5.679 | 5.679 |
| 直接缩放 · 官方验证集 Overall AP (%) | 15.545 | 15.820 | 15.820 |
| 等比例补边 · 官方验证集 Overall AP (%) | 15.801 | 15.804 | 15.804 |

在该预算下，同一校准方式中的平均秩与最大秩选择了相同的通道集合。在 548 张官方验证图像上，四个不同的剪枝模型均低于 **16.127%** 的未剪枝基线。直接缩放下，按[未舍入的原始评分](docs/evidence.md#precision)计算，最大秩比全局排序高 0.276 个百分点。

<details>
<summary>论文中的十次随机校准 · 4% 预算下的配对置信区间</summary>

各方法在每次抽样中共享同一批 256 张训练图像。下表为最大秩减去全局排序的 Small AP 差值，单位为百分点。两个 95% 置信区间均包含零。

| 校准方式 | 均值 | 95% t 置信区间 |
|---|---:|---:|
| 直接缩放 | +0.0021 | [−0.0375, +0.0417] |
| 等比例补边 | +0.0099 | [−0.0181, +0.0379] |

</details>

<details>
<summary>播放六档预算下的精度变化 · 直接缩放</summary>

![固定校准子集上直接缩放的六档预算对比。4% 时最大秩比全局排序高 0.178 个百分点。](assets/ap-sweep-zh.gif)

[两种校准方式的静态曲线](assets/budget.svg) · [原始表格](data/budget.csv)

</details>

<details>
<summary>播放三个场景的检测框对比 · 相同数量是否对应相同目标</summary>

![三张开发集场景的检测框回放。编号标注在不同模型下的匹配状态有差异。](assets/detections-zh.gif)

第一张图中，两种 4% 剪枝模型都匹配了 34 个标注。全局排序匹配了编号 1 的轿车，最大秩排序匹配了编号 2 的厢式车。图中编号对应同一场景的标注，按未剪枝、全局排序、最大秩依次播放。仅作定性对比。[选图、阈值与复现方法](docs/detections.md)

</details>

## 实板测速

| 实验 | 平均降幅最大的方案 | 平均降幅 | 该方案达标轮次 |
|---|---|---:|---:|
| [论文表 VIII](data/timing.csv) | D1 X · 直接缩放 1% 最大秩 | 0.567% | 1/5 |
| [独立复测](docs/jetson-rerun.md) | D4 G · 直接缩放 4% 全局排序 | 0.403% | 1/5 |

复测覆盖 **9 个模型、45 次构建、198 个测速窗口**。第二轮的基线最慢，全部 10 次达标中有 7 次出现在这一轮。各候选共享同轮基线，因此这些达标记录并非相互独立。

两次实验均只统计 TensorRT GPU 计算时间。论文只在首轮构建时评估引擎精度，本次复测未评估引擎精度或端到端延迟。

<details>
<summary>播放五轮复测 · 各候选相对同轮基线的 P50 变化</summary>

D、L 分别表示直接缩放和等比例补边，数字为预算百分比，G、M、X 分别表示全局、平均秩和最大秩。斜杠连接选组相同的方案。

![Jetson 五轮 P50 变化，第二轮七个候选达标，全部五轮均达标的候选为零。](assets/cycle-sweep-zh.gif)

[论文静态图](assets/timing.svg) · [复测静态图](assets/jetson-rerun.svg) · [逐轮数据](data/jetson-rerun/cycles.csv)

</details>

<details>
<summary>回放 198 个窗口的硬件均值 · 共 12,721 条采样</summary>

![五轮实板遥测回放。上方为 GPU 计算耗时 P50，下方为同一窗口的负载、频率、温度和整板输入功率均值。](assets/telemetry-zh.gif)

每帧对应一个测速窗口。198 个窗口共采集 12,721 次，窗口平均 GPU 负载为 95.51%–97.83%。横轴省略构建和等待时间，各行纵轴独立。采样包含启动与预热，曲线仅展示同时发生的变化。[窗口数据](data/jetson-rerun/windows.csv) · [GPU 负载](data/jetson-rerun/load.csv) · [本地回放说明](docs/animations.md)

</details>

## 研究资料

[数据来源](docs/evidence.md) · [验证范围](docs/validation.md) · [实板报告](docs/jetson-rerun.md) · [图表与动画](docs/animations.md) · [更新日志](CHANGELOG.md) · [贡献指南](CONTRIBUTING.md)

本仓库配套论文 *Evaluating Scale-Conditioned Channel-Group Ranking for YOLO11n Pruning in Aerial Detection on Jetson Orin Nano*，作者为 Fengyuan Dong 和 Zexing Liu。

## 许可

本项目的原创源代码（含测试、工作流和交互页面模板）按 [GNU Affero 通用公共许可证第 3 版](LICENSE) 或你选择的任何后续版本授权（`AGPL-3.0-or-later`），不提供担保。该授权仅适用于上述代码。论文、实验数据、图表和第三方材料不在此授权范围内。请参阅[第三方说明](THIRD_PARTY_NOTICES.md)。
