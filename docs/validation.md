# Validation record / 验证范围

[English](../README.md) · [中文](../README_CN.md) · [Evidence](evidence.md)

## What the checks cover

| Evidence | Inputs | What was checked |
|---|---|---|
| Offline replay | Committed CSV files | Ordered prefixes at 1%, 2%, 4% and retained parameter counts at 1–6% |
| Calibration | Raw VisDrone and original checkpoint | Two transforms on the same 256 primary images. All 36 ordered plans matched. Maximum absolute score difference was below 8.2 × 10⁻⁹ on the tested GPU |
| Pruning | Original checkpoint | Masked forward pass and reload for 36 combinations. Tensor comparisons for 18 plans against 13 archived models |
| Development AP | 801 images, CPU ONNX Runtime | Baseline, direct 4% global and direct 4% scale-max. All three prediction counts and twelve AP values matched the [reference](../data/dev_reference.json) within the [stated tolerance](study.md) |
| Device preparation | Original checkpoint, desktop CPU | Nine exported models checked with one seeded input each. No device measurements |
| Pilot | [18 timings](../data/pilot_timing.csv) | Six pairs of P50 and P95 matched the earlier three-cycle analysis |
| [Jetson rerun](jetson-rerun.md) | 198 windows, 45 model-cycle pairs | Verified 585 manifest entries and recomputed all tables and correlations from raw logs |
| Runner tests | Synthetic logs and simulated execution | Job order, paired statistics, telemetry parsing, rejection of incomplete results and changed files |

The model and dataset rows describe local checks performed during development. The [CI workflow](../.github/workflows/replay.yml) uses Python 3.12 and installs no model dependencies. It runs unittest discovery and the saved-score replay. A green check does not establish numerical parity on another GPU or certify the board runner.

本地使用原始数据和权重验证了两种校准变换、36 种选组方案和三个模型的开发集精度。三轮试验来自旧日志。新流程已完成五轮实板复测，已从原始日志复算四份报告并核对清单中的 585 个文件。GitHub Actions 使用标准库环境，缺少依赖的测试会跳过。

## What remains open

| Question | Current limit |
|---|---|
| Can I recreate the original checkpoint by training? | The training entry point exists. The full 100-epoch run has not been repeated. Scoring and pruning check the original file digest. |
| Can I recompute every paper table? | The six-cap AP scan, ten-draw confidence intervals, official validation and first-engine AP include reported results beyond the local rerun. |
| Can I recover Table VIII from the pilot? | No. The pilot has two models and three cycles. The paper used nine models and five cycles. The complete original logs and timing order were unavailable for this review. |
| Can I measure new device results? | Follow the [board guide](jetson.md). The new schedule rotates models deterministically. Keep new reports separate from the paper. |

目前无法仅靠仓库还原原始权重。未完整重跑训练、六档 AP 扫描、十次随机校准、官方评分和首轮引擎精度。历史三轮数据不能验证表 VIII。新的板端结果应独立保存。

## Working environments

- **Replay** · Python 3.12, standard library. Run from a clean checkout with no sibling experiment directories.
- **Desktop study** · Python 3.11 on Windows, PyTorch 2.5.0, torchvision 0.20.0, Ultralytics 8.3.163, ONNX 1.17.0, ONNX Runtime 1.20.1 and pycocotools 2.0.10. Calibration used an RTX 4060 Laptop GPU. ONNX AP used CPUExecutionProvider.
- **Jetson target** · Python 3.10 or later, Orin Nano, MAXN_SUPER mode 2 and TensorRT 10.7.0. Desktop dependencies do not need to be installed on the board for the timing scripts.

The requirements files specify selected direct dependencies. They do not freeze transitive dependencies or the CUDA build. For a new environment, record the Python version, package list and device used. Only load trusted local checkpoints. Keep data, weights, exports and logs outside version control.

依赖文件没有锁定所有间接依赖和 CUDA 构建。请记录实际环境，使用可信的本地权重，将数据、导出模型和设备日志保留在 Git 之外。
