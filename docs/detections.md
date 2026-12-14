# Detection examples / 剪枝前后检测对比

[English](../README.md) · [中文版](../README_CN.md) · [Evaluation protocol](study.md)

For each of three density measures, sort all 801 development images by the count of unique converted annotations, then filename. Take entry 721 in ascending order (nearest-rank 90th percentile) before running any model. Small means area below 1,024 original pixels². The scene label explains selection. Counts below include all ten classes.

先按去重后的轿车数、行人数、面积小于 1,024 平方像素的目标数分别排序。同数时按文件名排序。每项取升序第 721 张，再运行推理。选图依据与下表的全类别统计范围不同。

| Scene | Selection count | All labels | Base | D4 G | D4 X |
|---|---:|---:|---:|---:|---:|
| Cars / 轿车 | 55 | 87 | 33 / 66 | 34 / 65 | 34 / 64 |
| Pedestrians / 行人 | 42 | 166 | 80 / 151 | 77 / 149 | 77 / 145 |
| Small objects / 小目标 | 87 | 102 | 27 / 35 | 26 / 36 | 27 / 37 |

Each cell reports matched labels / displayed predictions. Predictions come from the three ONNX exports in the [Jetson panel](jetson.md) via CPU ONNX Runtime. D4 X shares the D4 M export because both methods retained identical tensors. All three use the same 640 × 640 letterbox input and the [development decoder](../evaluate.py). After class-wise NMS at IoU 0.70 and the top-300 limit, display scores ≥ 0.25. In descending score order, match each prediction to the highest-IoU available label of the same class at IoU ≥ 0.50. Each label can be matched once.

表格每格为「匹配标注数 / 显示预测数」。D4 X 与 D4 M 张量相同，共用 d4m.onnx。三个模型均使用 CPU 推理、640 × 640 补边、分类别 NMS（IoU 0.70），最多保留 300 个预测。显示置信度至少为 0.25 的预测，按置信度降序匹配同类、尚未使用且 IoU 最高的标注，要求 IoU 至少 0.50。

The numbered tags identify labels whose match status varies. A box that fails the rule can reflect a class mismatch, localization error or low confidence. These three examples use the development annotations without official ignore-region handling. They cannot establish a change in AP or TensorRT accuracy.

编号只标出匹配状态有变化的标注。未匹配可能与分类、定位或置信度有关。开发集转换标注未应用官方忽略区域协议。三张图仅用于解释个例，不能据此推断总体 AP 或 TensorRT 精度。

## Rebuild / 本地重建

Use the [study environment](study.md), Pillow, your own VisDrone files and a verified [ONNX bundle](jetson.md). RAW contains VisDrone2019-DET-train. Substitute the path to the validated split manifest.

```sh
python detection_examples.py --raw RAW --manifest outputs/manifest.json --bundle outputs/jetson-v05 --output outputs/detection-examples.json
python animate_detections.py outputs/detection-examples.json --raw RAW --viewer outputs/detections.html
```

Open the local HTML offline. Pick a scene and click an object number to zoom. The GIFs contain box maps only. Keep the HTML and intermediate JSON local because the viewer embeds source images. Omit both optional arguments to the second command for GIFs alone.

打开 HTML，选择场景后点击编号放大，再切换模型或播放。页面内嵌原图，和中间 JSON 一同保留在本地。只生成框图时可省略第二条命令中的 --raw 和 --viewer。
