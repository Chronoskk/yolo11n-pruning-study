# Jetson Orin Nano · 五轮复测 / Five-cycle rerun

2026-12-14 · [中文首页](../README_CN.md) · [English](../README.md) · [Board protocol](jetson.md)

**八个候选均未达到五轮稳定加速标准。** 本次平均降幅最大的 D4 G 只达标 1/5。表 VIII 中排名第一的 D1 X 本次达标 2/5。两次测量在同一判据下得出一致结论，平均降幅排名发生变化。

**None of eight candidates reduced P50 by at least 1% in all five cycles.** D4 G had the largest mean reduction in the rerun, with one hit. D1 X led in the paper and recorded two hits in this rerun. The ranking changed while the pass/fail conclusion held.

![Paired changes for each of five cycles](../assets/jetson-rerun.svg)

## 表 VIII 对照 / Comparison with Table VIII

单位为毫秒。变化率按同轮配对后平均，负值表示更快。论文和复测各用自己的基线。SD W 取首次构建的十个 P50，SD B 取五轮各自前三次 P50 的均值，再计算样本标准差。

All times and standard deviations are in ms. P50 and P95 average the first three run percentiles per build and then the five builds equally. Δ averages the five percentage changes against each cycle’s own baseline. Negative means faster. Each hit requires Δ ≤ −1% in that cycle before rounding. SD W uses ten first-build medians. SD B uses the five build means.

| Model | Paper P50 | New P50 | New P95 | SD W | SD B | Paper Δ | New Δ | Paper hits | New hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 7.028 | 7.037 | 7.062 | 0.018 | 0.097 | 0.000% | 0.000% | -- | -- |
| D1 G | 7.071 | 7.011 | 7.033 | 0.016 | 0.030 | 0.636% | -0.365% | 1/5 | 1/5 |
| D1 M/L1 G | 7.024 | 7.100 | 7.121 | 0.018 | 0.046 | -0.048% | 0.896% | 1/5 | 1/5 |
| D1 X | 6.987 | 7.021 | 7.046 | 0.018 | 0.040 | -0.567% | -0.209% | 1/5 | 2/5 |
| L1 M/X | 7.043 | 7.046 | 7.072 | 0.027 | 0.035 | 0.220% | 0.131% | 0/5 | 1/5 |
| D4 G | 7.053 | 7.009 | 7.033 | 0.013 | 0.057 | 0.374% | -0.403% | 0/5 | 1/5 |
| D4 M/X | 7.060 | 7.032 | 7.059 | 0.016 | 0.076 | 0.466% | -0.072% | 0/5 | 2/5 |
| L4 G | 7.014 | 7.043 | 7.066 | 0.015 | 0.042 | -0.174% | 0.090% | 2/5 | 2/5 |
| L4 M/X | 7.031 | 7.060 | 7.083 | 0.015 | 0.052 | 0.060% | 0.333% | 1/5 | 0/5 |

[Paper / 论文](../data/timing.csv) · [Summary / 汇总](../data/jetson-rerun/summary.csv) · [Cycles / 逐轮结果](../data/jetson-rerun/cycles.csv)

## 为什么要逐轮看 / Why the baseline matters

第二轮基线 P50 为 7.183 ms，第一轮为 6.925 ms。八个候选共享同轮基线，第二轮有七个达标，第一轮没有。D4 G 的五轮变化依次为 +0.216%、−1.883%、+0.125%、−0.303%、−0.168%。若仅作敏感性分析，去掉第二轮后其余四轮平均为 −0.033%。正式统计仍保留全部五轮。基线的跨构建标准差为 0.097 ms，约为首次构建内标准差 0.018 ms 的 5.4 倍。

All eight candidates share a baseline within each cycle. Seven passed in cycle 2 (base 7.183 ms), while none passed in cycle 1 (base 6.925 ms). As a sensitivity check, omitting cycle 2 changes the mean for D4 G from −0.403% to −0.033%. The main table retains all cycles. These hits share a denominator and cannot be treated as independent replications.

## 遥测 / Telemetry

[198 windows](../data/jetson-rerun/windows.csv) · [Correlations](../data/jetson-rerun/correlations.json)

Each window contributed 64–65 valid samples, 12,721 in total. Correlations use 198 window averages after subtracting each model/build mean from P50 and the sensor variable. Measurement windows include process startup and warm-up.

| P50 correlation | Paper | Rerun |
|---|---:|---:|
| GPU temperature / 温度 | −0.516 | −0.301 |
| GPU frequency / 频率 | −0.496 | −0.699 |
| Board input power / 整板输入功率 | −0.646 | −0.608 |

每个模型在每轮内分别中心化，再汇总 198 个窗口计算相关系数。温度、频率和功率均与 P50 负相关。单板重复观测无法确定因果。这里只测 GPU 计算时间，未复测端到端延迟或引擎 AP。

These are descriptive associations on one board. No causal mechanism, end-to-end latency or engine AP was established by this timing run.

## 复算与限制 / Verification and limits

Orin Nano Super · MAXN_SUPER 2 · L4T R36.4.7 · TensorRT 10.7.0.23 · Python 3.10.12. The local V3 runner matched [run.py](../jetson/run.py) byte for byte at review. FP32 with TF32 allowed, batch 1, 640 × 640, 3 s warm-up and 30 s measurement excluding transfers. The new rotation is documented in the [protocol](../jetson/protocol.py). The original five-cycle order was unavailable.

From the repository root, run the standard-library check with Python 3.12.

```sh
python -m unittest -v test_board_report
```

The check recomputes 45 paired rows, nine summaries and three correlations directly from windows.csv.

## 原始记录核验 / Raw archive audit

| Check | Result |
|---|---|
| Manifest | 585/585 SHA-256 matches plus complete.json itself. No unlisted files |
| Deployment | All nine local ONNX hashes matched the run plan |
| Schedule | 45 builds and 198 measurements in the same order in the plan, events and console log |
| Board state | MAXN_SUPER mode 2 at all seven recorded snapshots |
| Time (UTC+8) | 2026-12-14 14:14:00.893 to approximately 20:09:25.228, or 5 h 55 min 24 s |
| TensorRT | 243 successful logs, no error lines. 45 new timing caches |
| Recalculation | windows.csv and cycles.csv identical byte for byte. Correlations equal after JSON parsing. Three SD cells differed by less than 7 × 10⁻¹⁸ ms |

The end time adds the last event duration to its timestamp. Durations include monitor cleanup. All event gaps were under 0.25 s. Hash checks establish consistency with the downloaded manifest. The raw archive remains private.

**Timing warnings.** TensorRT flagged seven windows for variability (CV 1.45–2.25%). Four were cycle 1, run 9 (base, D4 G, L1 M, D1 M). Those contribute to SD W and telemetry only. Three entered cycle 2 means (run 1 L4 M, run 2 D1 M, run 3 L1 M). D1 M and L1 M passed in that cycle. All windows were retained under the original rule. Even if both hits were discounted, no candidate could reach 5/5.

**原始数据已核验。** 585 个文件与完成清单的哈希一致，另有清单本身。九个 ONNX 文件与计划一致，243 项任务顺序与事件记录及控制台日志相符。首项开始至末项结束约 5 小时 55 分 24 秒，含监控退出等待。重算后两个明细表逐字节一致，相关系数一致，仅有三个标准差在浮点末位不同。

**波动告警。** 七个窗口收到 TensorRT 波动告警。首轮第九次的四个窗口仅影响构建内波动和遥测分析。第二轮有三个窗口进入配对均值，涉及 L4 M、D1 M 和 L1 M，后两者该轮达标。保留全部窗口，未事后筛选。原始引擎及日志仅在本地归档。本次核验针对新测数据，论文原始五轮记录仍缺失。
