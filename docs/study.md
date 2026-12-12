# VisDrone development reproduction / 开发集复现

[English](../README.md) · [中文](../README_CN.md) · [Model constraints](pruning.md)

## 1. Prepare the manifest / 生成清单

Run from the repository root in a Python 3.11 environment. Replace RAW with the directory containing VisDrone2019-DET-train (images and annotations) and VisDrone2019-DET-val (images). BEST.pt means the trusted original ten-class study checkpoint. The repository includes neither dataset nor weights. Use new output filenames for each run.

在仓库根目录运行。将 RAW 换成两个数据集目录的父目录，将 BEST.pt 换成原实验权重路径。清单包含本地标注，请保存在 Git 忽略的 outputs 目录。每次运行使用新的输出文件名。

```sh
python -m pip install -r requirements-study.txt
python prepare.py --raw RAW --output outputs/split.json
```

The converter keeps scored classes 1–10, clips boxes and rounds normalized YOLO coordinates to eight decimals. Grouping by filename prefix leaves 5,670 training and 801 development images. Two disjoint training draws (256 each, seeds 42 and 43) prioritize coverage. Only the primary draw enters scoring. The 548 official validation images are inventoried separately. [Checksums](../data/splits.json) cover ordered filenames, dimensions and converted labels, excluding image bytes.

按文件名前缀划分训练集和开发集，分别为 5,670 和 801 张。两批各 256 张校准图只来自训练集。仅使用第一批重算分数。548 张官方验证图只核对文件名，不参与开发集评估。

Expected counts after preparation are 5,670 train, 801 dev, 548 official and 256 in each calibration draw. A mismatch stops processing. Check the directory layout before trying a new output filename.

```text
RAW/
  VisDrone2019-DET-train/
    images/
    annotations/
  VisDrone2019-DET-val/
    images/
```

## 2. Score and prune / 评分与剪枝

Use CUDA-enabled PyTorch for the recorded scoring path. CPU scoring is available via `--device cpu` but numerical results may differ. The study path checks the original weight digest. A new training run cannot substitute for that checkpoint.

```sh
python score.py --raw RAW --manifest outputs/split.json --weights BEST.pt --calibration direct --output outputs/scores-d.csv
python score.py --raw RAW --manifest outputs/split.json --weights BEST.pt --calibration letterbox --output outputs/scores-l.csv
python prune.py --weights BEST.pt --scores outputs/scores-d.csv --method global --cap 4 --output outputs/g4.pt
python prune.py --weights BEST.pt --scores outputs/scores-d.csv --method scale_max --cap 4 --output outputs/x4.pt
```

Each score averages absolute per-image derivatives of an eight-channel gate. Original box areas define bins at 1,024 and 9,216 square pixels. The global loss includes background classification. Per-scale losses share the image denominator. The first image checks the decomposition against the detector loss. The script reports the largest score difference and checks 18 ordered plans per transform.

每组八个通道，逐图计算门控变量的梯度绝对值再求平均。全局损失包含背景分类项。采用补边校准时，剪枝命令还需指定 `--calibration letterbox` 并使用 scores-l.csv。评分和评估可加 `--smoke` 试跑四张，试跑 CSV 不能用于剪枝。

## 3. Evaluate and compare / 评估并核对

```sh
python evaluate.py --raw RAW --manifest outputs/split.json --model BEST.pt --output outputs/baseline.json
python evaluate.py --raw RAW --manifest outputs/split.json --model outputs/g4.pt --output outputs/g4.json
python evaluate.py --raw RAW --manifest outputs/split.json --model outputs/x4.pt --output outputs/x4.json
python check_dev.py --baseline outputs/baseline.json --global outputs/g4.json --scale-max outputs/x4.json
```

Use trusted local models. A PT input is copied into a temporary folder and exported at ONNX opset 17. A compatible static FP32 ONNX model can also be supplied directly. CPU inference always uses 640 × 640 letterbox inputs. Keep the top class per anchor above 0.001, apply class-wise NMS at 0.7 IoU and retain up to 300 detections. COCOeval uses 47,377 deduplicated boxes and IoU 0.50–0.95.

| Model | Detections | Overall AP (%) | Small AP (%) |
|---|---:|---:|---:|
| Baseline | 217,244 | 15.835835 | 5.813860 |
| Direct 4% global | 220,455 | 15.492342 | 5.572724 |
| Direct 4% scale-max | 219,335 | 15.793286 | 5.751169 |

[Reference measurements](../data/dev_reference.json) come from experiments 19 and 49. The comparison requires exact prediction counts and a tolerance of 0.000001 percentage points on all four AP values. Different runtimes can change borderline detections. A discrepancy calls for investigation.

此处统一使用补边推理。开发集参与过选模，结果仅用于开发集复现。这里未实现官方 VisDrone 忽略区域评分。比较脚本检查三份报告的预测数量及总体、小、中、大目标 AP。一次固定抽样的差值不能代表随机校准的平均收益。

## 4. Optional baseline training / 可选基线训练

This is a separate experiment. Staging copies all 6,471 images to a fresh directory. The fit command starts up to 100 epochs on GPU 0 with batch size 8, seed 42 and patience 30. Use a local pretrained YOLO11n file. Evaluate a newly trained checkpoint with evaluate.py. The frozen scoring and pruning paths only accept the original BEST.pt.

下方是独立训练流程。第一条命令复制图片并生成 YOLO 标签和配置，第二条才会启动训练。新权重可单独评估，不能直接替代固定实验权重。发布前已用小样本测试数据准备，未重跑 100 轮训练。

```sh
python train.py stage --raw RAW --manifest outputs/split.json --output outputs/yolo
python train.py fit --data outputs/yolo/visdrone.yaml --pretrained PATH/yolo11n.pt --output outputs/baseline-run
```
