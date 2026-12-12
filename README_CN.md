# VisDrone 上的 YOLO11n 通道组剪枝

[English](README.md) · [数据来源](docs/evidence.md) · [版本记录](CHANGELOG.md)

![Python 3.12，仅依赖标准库](assets/runtime.svg) [![自动测试](https://github.com/Chronoskk/yolo11n-pruning-study/actions/workflows/replay.yml/badge.svg?branch=main)](https://github.com/Chronoskk/yolo11n-pruning-study/actions/workflows/replay.yml)

**按目标尺寸给通道组排序，能提高小目标检测精度吗？** 在一组固定校准图像上，替换一个通道组就能提高 Small AP。但在十次随机抽样中，两种校准方式都没有显示稳定增益。

本仓库配套论文 *Evaluating Scale-Conditioned Channel-Group Ranking for YOLO11n Pruning in Aerial Detection on Jetson Orin Nano*，作者为 Fengyuan Dong 和 Zexing Liu。

## 复现开发集精度

按[分步教程](docs/study.md)从原始 VisDrone 数据生成清单、重算 Taylor 梯度、剪枝并评估 ONNX。数据和原实验权重需另备。801 张开发图上，4% 直接缩放校准的最大秩方案 Small AP 为 5.751%，全局方案为 5.573%，未剪枝基线为 5.814%。

## 生成剪枝模型

在 Python 3.11 下安装[剪枝依赖](docs/pruning.md)后，可用随机权重演示结构化剪枝。持有原实验权重时，将 `--demo` 换成 `--weights path/to/best.pt`。仓库不包含模型权重。

```sh
python -m pip install -r requirements-prune.txt
python prune.py --demo --output outputs/demo.pt
```

## 离线复算通道选择

在仓库根目录用 Python 3.12 运行以下命令。无需 GPU、数据集、模型权重或第三方依赖。

```sh
python replay.py
python -m unittest -v
```

程序从已保存的敏感度分数开始，核对 1%、2%、4% 三档预算的 **18 条选组顺序**，以及六档预算对应的 **36 个参数量**，并根据汇总表检查两项结论。轻量复算无需执行模型。按[Jetson 测速指南](docs/jetson.md)可复算三轮历史记录或准备五轮新实验。新版脚本仍待实板验证。

![从 60 个候选组到第 7 层的选组差异](assets/workflow.svg)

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

### 4% 预算下的十次随机校准

各方法在每次抽样中共享同一批 256 张训练图像。下表为最大秩减去全局排序的 Small AP 差值，单位为百分点。两个 95% 置信区间均包含零。

| 校准方式 | 均值 | 95% t 置信区间 |
|---|---:|---:|
| 直接缩放 | +0.0021 | [−0.0375, +0.0417] |
| 等比例补边 | +0.0099 | [−0.0181, +0.0379] |

## Jetson 上能否稳定加速？

![八个候选的 GPU 计算耗时平均变化及五轮达标次数](assets/timing.svg)

D、L 分别表示直接缩放和等比例补边，数字为预算百分比，G、M、X 分别表示全局、平均秩和最大秩。斜杠连接选组相同的方案。

D1 X 的平均耗时降幅最大，为 0.567%，但只有一轮达到 1% 的降幅。**八个候选都没有连续五轮达标。** 这里仅统计 TensorRT GPU 计算耗时，不含端到端处理时间。引擎精度仅在第一次构建时评估。

运行 `python figures.py` 可重新生成三张图。[数据说明](docs/evidence.md)记录了选组规则、各项指标的定义和复现范围。
