# YOLO11n pruning on VisDrone

[中文](README_CN.md) · [Data sources](docs/evidence.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

![Python 3.12, standard library only](assets/runtime.svg) [![Check selection](https://github.com/Chronoskk/yolo11n-pruning-study/actions/workflows/replay.yml/badge.svg?branch=main)](https://github.com/Chronoskk/yolo11n-pruning-study/actions/workflows/replay.yml)

**Does ranking channels by object size help small-object detection?** At the 4% cap with direct resize on a fixed subset, swapping one group raised Small AP by 0.178 points over global ranking. Both models trailed the unpruned baseline. Across ten random draws, neither calibration transform showed a consistent gain.

![Direct resize on the fixed subset across six pruning budgets. Scale-max gains 0.178 AP points over global at 4%.](assets/ap-sweep.gif)

[Six-budget table](data/budget.csv) · [Jetson rerun](docs/jetson-rerun.md) · [v0.6.0](https://github.com/Chronoskk/yolo11n-pruning-study/releases/tag/v0.6.0)

This repository accompanies *Evaluating Scale-Conditioned Channel-Group Ranking for YOLO11n Pruning in Aerial Detection on Jetson Orin Nano* by Fengyuan Dong and Zexing Liu.

## Start here

Run from the repository root with Python 3.12. These commands work offline with the standard library alone.

```sh
python replay.py
python -m jetson.pilot
python -m unittest -v
```

The first command checks **18 ordered selections** at 1%, 2% and 4% and **36 parameter counts** across six caps. The second summarizes 18 archived timings from a two-model, three-cycle pilot. Tests requiring optional dependencies are skipped when those packages are absent.

| Goal | Additional inputs | Guide |
|---|---|---|
| Try pruning with random weights | Python 3.11 and pruning dependencies | [Demo](docs/pruning.md) |
| Rebuild a study model | Original ten-class baseline checkpoint | [Model checks](docs/pruning.md) |
| Recompute Taylor scores and development AP | Original checkpoint, VisDrone and study environment | [Study](docs/study.md) |
| Measure GPU compute time | Bundle made with the original checkpoint and a Jetson Orin Nano | [Jetson](docs/jetson.md) |

**Scope** · Weights and images are external. Newly trained models can be evaluated separately. The fixed scoring and pruning paths require the original checkpoint. GitHub Actions runs lightweight checks only. The [Jetson rerun](docs/jetson-rerun.md) includes 198 measurement windows. [Validation record and limits](docs/validation.md)

## A one-group exchange

![Layer 7 pruning. Global removes channels 32–39 and scale-max removes 136–143. Each keeps 184 channels.](assets/pruning.gif)

Each block represents eight channels. The numbers show the order in which each rule selects nine groups. The last frame highlights the groups retained by only one rule. [Static diagram](assets/workflow.svg) · [Rebuild the animation](docs/animations.md)

In the output, `7.32` means layer 7, starting at zero-based channel 32. With direct resize and a 4% cap, global removes channels **32–39**. Mean-rank and scale-max remove **136–143** instead. The other eight groups match. All three retain 2,490,270 of 2,591,790 parameters.

## How sensitive is the result to the budget?

![Development Small AP across six parameter caps for direct and letterbox calibration](assets/budget.svg)

Each series uses the same coverage-first seed-42 subset. At 4%, scale-max minus global is **+0.178 percentage points** for direct resize and **−0.007** for letterbox. The transforms apply to calibration. The 801 development images also served for checkpoint selection.

| 4% cap | Global | Mean-rank | Scale-max |
|---|---:|---:|---:|
| Direct · development Small AP (%) | 5.573 | 5.751 | 5.751 |
| Letterbox · development Small AP (%) | 5.686 | 5.679 | 5.679 |
| Direct · official Overall AP (%) | 15.545 | 15.820 | 15.820 |
| Letterbox · official Overall AP (%) | 15.801 | 15.804 | 15.804 |

At 4%, mean-rank and scale-max select the same set within each transform. On 548 official validation images, all four distinct models trail the **16.127%** baseline. The direct comparison gives +0.276 points using [unrounded scores](docs/evidence.md#precision).

### Ten random calibration draws reported in the paper (4%)

Each draw paired the methods on the same 256 training images. The mean Small AP differences below are scale-max minus global in percentage points. Both 95% intervals include zero.

| Transform | Mean | 95% t interval |
|---|---:|---:|
| Direct | +0.0021 | [−0.0375, +0.0417] |
| Letterbox | +0.0099 | [−0.0181, +0.0379] |

## Do equal counts mean the same objects were detected?

![Box maps for three development images. Each numbered label changes match status across models.](assets/detections.gif)

Both 4% variants matched 34 labels in the first scene. Global matched car 1 while scale-max matched van 2. The animation cycles through the baseline, global and scale-max with fixed object IDs within each scene. [Scene selection, matching and reproduction](docs/detections.md)

## Did pruning reliably reduce GPU time?

![Eight candidates, mean paired GPU time change and hits across five cycles](assets/timing.svg)

D and L identify direct and letterbox calibration. The number is the cap in percent. G, M and X denote global, mean-rank and scale-max. A slash joins equivalent selections.

In Table VIII, D1 X had the largest mean reduction (0.567%), yet reached the 1% threshold in only one cycle. **None of eight candidates passed all five cycles.** The metric covers TensorRT GPU compute time only. Engine AP was evaluated on the first build.

## Jetson rerun · 2026-12-14

D4 G led by mean reduction (0.403%) and passed once. No candidate passed more than twice. Seven of ten hits occurred in cycle 2, which had the slowest baseline. [Compare the five cycles with Table VIII](docs/jetson-rerun.md).

![Five Jetson cycles. Seven candidates passed in cycle 2 and none passed all five.](assets/cycle-sweep.gif)

[Static comparison](assets/jetson-rerun.svg) · [Cycle data](data/jetson-rerun/cycles.csv) · [Rebuild the animations](docs/animations.md)

### How did GPU conditions vary during timing?

![Five cycles of GPU time P50 and window means for GPU load, clock, temperature and board input power.](assets/telemetry.gif)

Each frame selects one of 198 windows. Across 12,721 samples, window mean GPU load ranged from 95.51% to 97.83%. Tracks use separate scales. The horizontal axis skips builds and waits. Telemetry includes startup and warm-up. These observations do not establish causality. [Windows](data/jetson-rerun/windows.csv) · [GPU load](data/jetson-rerun/load.csv) · [Offline replay](docs/animations.md)

Run `python figures.py` to rebuild the four charts. See the [evidence guide](docs/evidence.md) for selection rules, timing definitions and limits.
