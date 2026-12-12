# Structural pruning / 结构化剪枝

[English](../README.md) · [中文](../README_CN.md) · [Selection rules](evidence.md)

## 1. Set up the optional environment

Use a separate Python 3.11 environment. The local check used CPU inference with PyTorch 2.5.0, torchvision 0.20.0 and Ultralytics 8.3.163. The requirements pin these direct dependencies only. The original lightweight replay still runs without them.

建议使用独立的 Python 3.11 环境。下面两条命令安装剪枝依赖并运行测试。纯选组复算仍然只需标准库。

```sh
python -m pip install -r requirements-prune.txt
python -m unittest -v
```

## 2. Try the graph without weights

```sh
python prune.py --demo --output outputs/demo.pt
```

This builds a random ten-class YOLO11n from the bundled architecture, then applies the saved direct scale-max groups at 4%. Expect 2,490,270 parameters and `archive_verified: false`. The scores came from the study model. Random weights provide a structural test only.

演示模式使用随机初始化的十类模型和论文的固定分组。输出可用于检查结构和加载流程，不具备论文中的检测精度。

## 3. Rebuild a study checkpoint

```sh
python prune.py --weights path/to/best.pt --calibration direct --method scale_max --cap 4 --output outputs/direct4.pt
```

Replace the input path with the original trusted study checkpoint. The CLI checks SHA-256 before loading. The repository does not distribute this checkpoint. A generic COCO model or a newly trained checkpoint will fail the check.

仅接受原实验的十类 VisDrone 基线。未提供权重时请使用演示模式。输出路径必须为尚不存在的 .pt 文件。重新运行时请指定新文件名。

| Option | Choices | Default |
|---|---|---|
| `--calibration` | `direct`, `letterbox` | `direct` |
| `--method` | `global`, `mean`, `scale_max` | `scale_max` |
| `--cap` | 1, 2, 3, 4, 5, 6 (percent) | 4 |

Baseline SHA-256 is `4535f93be3d9153cedfc9e3405c14c825718507e8668f6c7293dcaf20d28f320`.

## 4. Read the verification report

Each group spans eight original channels. The script slices the producer convolution, its BatchNorm parameters and running statistics, and the input of the following C3k2 block in one pass per edge. It preserves the baseline. Load the resulting model directly with `YOLO("outputs/direct4.pt")` for inference. Rebuilding from the original YAML would restore the old widths.

- The CPU test uses one seeded random 640 × 640 input. Predictions must be finite with shape (1, 14, 8400) and agree with a masked baseline within rtol 0.0001 and atol 0.02. The saved model must reload with identical predictions and state fingerprint.
- For study weights at 1%, 2% and 4%, [states.json](../data/states.json) contains 18 entries derived from 13 archived joint.pt files in experiments 47, 73 and 82. Equivalent selections share a fingerprint. SHA-256 covers sorted tensor names, NumPy dtypes, shapes and contiguous CPU bytes. It excludes checkpoint metadata.
- For 3%, 5% and 6%, archived tensor checks are unavailable. A false archive flag is expected there and in demo mode. The pruning command stops at the checkpoint. See the [study guide](study.md) for scoring and ONNX evaluation.

逐边一次性切片，保留原始索引。程序检查参数量、与通道置零基线的预测差异、保存重载前后的预测和张量指纹。原权重下，1%、2%、4% 还会比对历史模型。其余三档没有历史张量校验。该流程不重新评分、训练或测量 AP。
