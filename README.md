# YOLO11n pruning on VisDrone

[中文](README_CN.md) · [Data sources](docs/evidence.md) · [Changelog](CHANGELOG.md)

![Python 3.12, standard library only](assets/runtime.svg) [![Check selection](https://github.com/Chronoskk/yolo11n-pruning-study/actions/workflows/replay.yml/badge.svg?branch=main)](https://github.com/Chronoskk/yolo11n-pruning-study/actions/workflows/replay.yml)

**Does ranking channels by object size help small-object detection?** On one fixed calibration subset, swapping a single group improved Small AP. Across ten random draws, neither calibration transform showed a consistent gain.

This repository accompanies *Evaluating Scale-Conditioned Channel-Group Ranking for YOLO11n Pruning in Aerial Detection on Jetson Orin Nano* by Fengyuan Dong and Zexing Liu.

## Reproduce development AP

The [study guide](docs/study.md) covers VisDrone conversion, two calibration transforms, Taylor gradients, pruning and ONNX evaluation. The original checkpoint and data are external. On 801 development images, direct 4% scale-max reached 5.751% Small AP versus 5.573% for global and 5.814% for the baseline.

## Build a pruned model

With Python 3.11 and the [optional pruning environment](docs/pruning.md), try the ten-class model with random weights. The same command accepts the original study checkpoint via `--weights path/to/best.pt` in place of `--demo`. Weights are excluded from Git.

```sh
python -m pip install -r requirements-prune.txt
python prune.py --demo --output outputs/demo.pt
```

## Replay the selection offline

Run these commands from the repository root with Python 3.12. No GPU, dataset, weights or third-party packages are needed.

```sh
python replay.py
python -m unittest -v
```

The replay starts with saved sensitivity scores. It checks **18 ordered selections** at 1%, 2% and 4%, plus **36 parameter counts** across six caps. It also checks two conclusions against summary tables. The lightweight replay skips model execution. See the [Jetson guide](docs/jetson.md) to replay a three-cycle pilot or prepare a new five-cycle benchmark. The new board runner awaits hardware validation.

![Selection from 60 groups and the one-group exchange on layer 7](assets/workflow.svg)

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

### Ten independent calibration draws at 4%

Each draw paired the methods on the same 256 training images. The mean Small AP differences below are scale-max minus global in percentage points. Both 95% intervals include zero.

| Transform | Mean | 95% t interval |
|---|---:|---:|
| Direct | +0.0021 | [−0.0375, +0.0417] |
| Letterbox | +0.0099 | [−0.0181, +0.0379] |

## Did pruning reliably reduce GPU time?

![Eight candidates, mean paired GPU time change and hits across five cycles](assets/timing.svg)

D and L identify direct and letterbox calibration. The number is the cap in percent. G, M and X denote global, mean-rank and scale-max. A slash joins equivalent selections.

D1 X had the largest mean reduction (0.567%), yet reached the 1% threshold in only one cycle. **None of eight candidates passed all five cycles.** The metric covers TensorRT GPU compute time only. Engine AP was evaluated on the first build.

Run `python figures.py` to rebuild the three charts. See the [evidence guide](docs/evidence.md) for selection rules, timing definitions and limits.
