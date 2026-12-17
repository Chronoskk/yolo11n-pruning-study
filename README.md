![YOLO11n channel pruning on VisDrone · Two selections on layer 7](assets/cover.png)

**English** · [中文](README_CN.md)　 /　 [Quick start](#quick-start) · [Pruning](#pruning) · [Accuracy](#accuracy) · [Jetson](#jetson) · [Resources](#resources)

[![Release v1.0.0](assets/release.svg)](https://github.com/Chronoskk/yolo11n-pruning-study/releases/tag/v1.0.0) ![Python 3.12, standard library only](assets/runtime.svg) [![Check selection](https://github.com/Chronoskk/yolo11n-pruning-study/actions/workflows/replay.yml/badge.svg?branch=main)](https://github.com/Chronoskk/yolo11n-pruning-study/actions/workflows/replay.yml)

**Does swapping one channel group help small-object detection?** With direct resize and a 4% parameter cap, scale-max beat global ranking by **0.178 percentage points** on one fixed calibration subset. Both trailed the unpruned baseline. Neither transform showed a consistent gain across ten random draws.

**Do fewer parameters make inference faster?** On the Jetson Orin Nano, **none of eight candidates** reduced median GPU compute time by at least 1% against the same-cycle baseline in every one of five builds.

**Poster data** · The poster reports a baseline P50 of 7.028 ms from [Table VIII](data/timing.csv). The [later Jetson rerun](docs/jetson-rerun.md) measured 7.037 ms. Each experiment compares models with its own same-cycle baseline.

## Quick start

**Version 1.0.0** · [Validation record](docs/validation.md) · [Changes since v0.7.0](CHANGELOG.md). The commands below check the supplied results offline.

Run from the repository root with Python 3.12. These commands work offline with the standard library alone.

```sh
python replay.py
python -m unittest -v test_board_report
python -m jetson.pilot
python -m unittest -v
```

For the [five-cycle report](docs/jetson-rerun.md), the second command recomputes the tables from 198 windows. The first checks **18 ordered selections** and **36 parameter counts**. The third replays an earlier two-model, three-cycle pilot. The last runs the test suite and skips tests with missing optional dependencies.

<details>
<summary>Run with models, images or a Jetson</summary>

| Goal | Additional inputs | Guide |
|---|---|---|
| Try pruning with random weights | Python 3.11 and pruning dependencies | [Demo](docs/pruning.md) |
| Rebuild a study model | Original ten-class baseline checkpoint | [Model checks](docs/pruning.md) |
| Recompute Taylor scores and development AP | Original checkpoint, VisDrone and study environment | [Study](docs/study.md) |
| Measure GPU compute time | Bundle made with the original checkpoint and a Jetson Orin Nano | [Jetson](docs/jetson.md) |

**Scope** · Weights and images are external. Newly trained models can be evaluated separately. The fixed scoring and pruning paths require the original checkpoint. GitHub Actions runs lightweight checks only. The [Jetson rerun](docs/jetson-rerun.md) includes 198 measurement windows. [Validation record and limits](docs/validation.md)

</details>

## Pruning

In the output, `7.32` means layer 7, starting at zero-based channel 32. With direct resize and a 4% cap, global removes channels **32–39**. Mean-rank and scale-max remove **136–143** instead. The other eight groups match. All three retain 2,490,270 of 2,591,790 parameters.

![Layer 7 pruning. Global removes channels 32–39 and scale-max removes 136–143. Each keeps 184 channels.](assets/pruning.gif)

Each block represents eight channels. Numbers show selection order. The cover marks the eight shared removals in pale blue, the global-only choice in orange and the scale-max-only choice in teal. [Static diagram](assets/workflow.svg) · [Structural pruning](docs/pruning.md)

## Accuracy

All six budgets use the same 256 calibration images, selected with seed 42 to prioritize class and size coverage. At 4%, scale-max minus global is **+0.178 percentage points** for direct resize and **−0.007** for letterbox. The transforms apply to calibration. The 801 development images also served for checkpoint selection.

| 4% cap | Global | Mean-rank | Scale-max |
|---|---:|---:|---:|
| Direct · development Small AP (%) | 5.573 | 5.751 | 5.751 |
| Letterbox · development Small AP (%) | 5.686 | 5.679 | 5.679 |
| Direct · official Overall AP (%) | 15.545 | 15.820 | 15.820 |
| Letterbox · official Overall AP (%) | 15.801 | 15.804 | 15.804 |

At 4%, mean-rank and scale-max select the same set within each transform. On 548 official validation images, all four distinct models trail the **16.127%** baseline. The direct comparison gives +0.276 points using [unrounded scores](docs/evidence.md#precision).

<details>
<summary>Ten random draws at 4% · paired confidence intervals</summary>

Each draw paired the methods on the same 256 training images. The mean Small AP differences below are scale-max minus global in percentage points. Both 95% intervals include zero.

| Transform | Mean | 95% t interval |
|---|---:|---:|
| Direct | +0.0021 | [−0.0375, +0.0417] |
| Letterbox | +0.0099 | [−0.0181, +0.0379] |

</details>

<details>
<summary>Play the six-budget comparison · direct resize</summary>

![Direct resize on the fixed subset across six pruning budgets. Scale-max gains 0.178 AP points over global at 4%.](assets/ap-sweep.gif)

[Both transforms](assets/budget.svg) · [Budget table](data/budget.csv)

</details>

<details>
<summary>Compare matched objects across three scenes</summary>

![Box maps for three development images. Each numbered label changes match status across models.](assets/detections.gif)

Both 4% variants matched 34 labels in the first scene. Global matched car 1 while scale-max matched van 2. The animation cycles through the baseline, global and scale-max with fixed object IDs within each scene. [Scene selection, matching and reproduction](docs/detections.md)

</details>

## Jetson

| Experiment | Largest mean reduction | Reduction | Hits for that model |
|---|---|---:|---:|
| [Paper · Table VIII](data/timing.csv) | D1 X · direct 1% scale-max | 0.567% | 1/5 |
| [Independent rerun](docs/jetson-rerun.md) | D4 G · direct 4% global | 0.403% | 1/5 |

The rerun covered **9 models, 45 builds and 198 timing windows**. Seven of the ten hits occurred in cycle 2, which had the slowest baseline. The candidates share a baseline within each cycle, so the hits are not independent.

Both experiments timed TensorRT GPU computation only. The paper reported engine AP for the first build. The rerun did not measure engine AP or end-to-end latency.

<details>
<summary>Play the five cycles · paired P50 changes</summary>

D and L identify direct and letterbox calibration. The number is the cap in percent. G, M and X denote global, mean-rank and scale-max. A slash joins equivalent selections.

![Five Jetson cycles. Seven candidates passed in cycle 2 and none passed all five.](assets/cycle-sweep.gif)

[Paper chart](assets/timing.svg) · [Rerun chart](assets/jetson-rerun.svg) · [Cycle data](data/jetson-rerun/cycles.csv)

</details>

<details>
<summary>Replay 12,721 sensor samples as 198 window means</summary>

![Five cycles of GPU time P50 and window means for GPU load, clock, temperature and board input power.](assets/telemetry.gif)

Each frame selects one of 198 windows. Across 12,721 samples, window mean GPU load ranged from 95.51% to 97.83%. Tracks use separate scales. The horizontal axis skips builds and waits. Telemetry includes startup and warm-up. These observations do not establish causality. [Windows](data/jetson-rerun/windows.csv) · [GPU load](data/jetson-rerun/load.csv) · [Offline replay](docs/animations.md)

</details>

## Resources

[Evidence](docs/evidence.md) · [Validation](docs/validation.md) · [Board report](docs/jetson-rerun.md) · [Figures and animations](docs/animations.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

This repository accompanies *Evaluating Scale-Conditioned Channel-Group Ranking for YOLO11n Pruning in Aerial Detection on Jetson Orin Nano* by Fengyuan Dong and Zexing Liu.

## License

The original source code in this project, including tests, workflows and interactive page templates, is free software. You may redistribute it and modify it under the [GNU Affero General Public License](LICENSE) as published by the Free Software Foundation, either version 3 or, at your option, any later version (`AGPL-3.0-or-later`). The software is provided without warranty. This grant excludes the paper, research data, figures and third-party materials. See [third-party notices](THIRD_PARTY_NOTICES.md).
