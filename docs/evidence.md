# Evidence guide / 数据说明

[English](../README.md) · [中文](../README_CN.md)

## What can be reproduced?

| File | Source in the experiment archive | Use |
|---|---|---|
| [direct.csv](../data/direct.csv) | 31_external_scores / 20261119_182703_676112 / primary.csv | Direct-resize sensitivities |
| [letterbox.csv](../data/letterbox.csv) | 31_letterbox_scores / 20261123_204415_560382 / primary.csv | Aspect-preserving resize with padding |
| [expected.csv](../data/expected.csv) | 46 selection audit, 72 mean-rank panel, 82 letterbox protocol | Ordered group IDs at 1%, 2%, 4% |
| [budget.csv](../data/budget.csv) | Paper Table IV | Development Small AP (%), six caps |
| [official.csv](../data/official.csv) | Paper Table VI | Official validation Overall AP (%) |
| [timing.csv](../data/timing.csv) | Paper Table VIII | Five-build TensorRT summaries |

The following files support additional checks introduced after the first replay.

| File | Contents | Limit |
|---|---|---|
| [states.json](../data/states.json) | Tensor fingerprints for 18 plans | Requires the original checkpoint to rebuild the models |
| [splits.json](../data/splits.json) | Digests of ordered filename lists, image dimensions and normalized labels | Image pixels are outside the digest |
| [dev_reference.json](../data/dev_reference.json) | Prediction counts and AP in percent for three models | Development split only |
| [pilot_timing.csv](../data/pilot_timing.csv) | GPU P50 and P95 in ms for 18 archived runs | Separate three-cycle pilot |

新增文件只保存张量指纹、清单校验值、三份开发集指标和三轮历史计时。详见[验证范围](validation.md)。

The first two score files include per-group parameter costs from the step 42 joint budget audit. The repository contains extracts. Original experiment directories are not required. The replay compares all 36 retained counts with Table III. At 3%, 5% and 6% it does not verify group identities against archived plans.

前三份文件支持选组复算。后三份为论文汇总表，不能据此重算逐图 AP、逐轮耗时或置信区间。3%、5%、6% 仅核对参数量。图表按数值重新绘制，未从论文图片中提取散点。

## Selection rules

1. Start with the same 60 candidate groups per transform. Each group has eight channels. Within each size bin, rank sensitivity in ascending order and assign tied values their average rank.
2. Global uses the full-loss score, including background classification. Mean-rank uses the sum of three ranks divided by 180. Scale-max uses the greatest rank divided by 60.
3. Sort ascending by score, then layer and starting channel. Skip groups that would remove more than half of an edge. Stop when the next eligible group exceeds the parameter cap, even if a cheaper group would fit later.

每组含八个通道。各尺度内并列取平均秩，低分优先。先跳过会超过单条边 50% 通道上限的组。若下一可选组超出参数预算，立即停止。相同集合可能有不同的移除顺序。

## Precision

Step 78 official scoring gave 15.8204520630103% for direct scale-max and 15.5446574603173% for direct global. The difference rounds to **+0.276 percentage points**. Subtracting the rounded cells gives +0.275. These measurements compare two pruned models.

直接缩放下，先将原始评分相减再保留三位小数，得到 +0.276 个百分点。表中已舍入的两数相减为 +0.275。两者都以全局剪枝模型为对照。

The development split used 801 of 6,471 images for checkpoint selection, leaving 5,670 for training. Its converted annotations omit the official ignore-region protocol. The 548-image official split was evaluated separately. Table V supplies the paired intervals over ten random calibration draws, separate from the seed-42 coverage-first run. The unpruned ONNX Small AP line (5.814%) comes from Table VII.

## Timing

Table VIII reports GPU compute time in milliseconds. P50 and P95 average the first three run percentiles within a build, then weight each of five builds equally. SD W uses ten medians from build 1. SD B uses five build means. The mean paired percentage change cannot generally be recovered by dividing rounded aggregate P50 values. Hits count cycles at least 1% faster than their own baseline.

每轮与同轮基线配对。图中使用论文报告的平均变化率和达标次数。五轮均达到至少 1% 的降幅才算稳定加速，不能用两个汇总 P50 的比值代替逐轮计算。
