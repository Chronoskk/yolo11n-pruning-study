# Third-party software and research materials / 第三方软件与研究材料

This inventory covers software used in the study. Third-party works retain their own terms. Install dependencies separately and keep the notices supplied with each distribution.

本清单记录研究中使用的软件。第三方作品沿用各自的许可条款。依赖需单独安装，请保留各发行包随附的声明。

## Python dependencies / Python 依赖

The first six versions follow the two requirements files. The last three packages are imported directly without a version pin in those files. The table covers direct imports, excluding Python's standard library. Check the installed builds for bundled components and transitive dependencies.

前六项取自 requirements-prune.txt 和 requirements-study.txt。后三项由脚本直接导入，两个文件未直接固定版本。表中列出主要上游授权信息。实际安装包内的其他组件及间接依赖须另查随包声明。

| Package / 包 | Version / 版本 | Upstream notice / 上游许可信息 | Use / 用途 |
|---|---|---|---|
| [Ultralytics](https://pypi.org/project/ultralytics/8.3.163/) | 8.3.163 | AGPL-3.0, classifier AGPLv3+ | YOLO11n model, training, export / 模型、训练与导出 |
| [torch](https://github.com/pytorch/pytorch/blob/v2.5.0/LICENSE) | 2.5.0 | BSD 3-Clause, additional notices | PyTorch tensors and pruning / 张量与剪枝 |
| [Torchvision](https://github.com/pytorch/vision/blob/v0.20.0/LICENSE) | 0.20.0 | BSD 3-Clause | Non-maximum suppression / 非极大值抑制 |
| [ONNX](https://github.com/onnx/onnx/blob/v1.17.0/LICENSE) | 1.17.0 | Apache-2.0 | Model checks / 模型检查 |
| [onnxruntime](https://github.com/microsoft/onnxruntime/blob/v1.20.1/LICENSE) | 1.20.1 | MIT | CPU inference / CPU 推理 |
| [pycocotools](https://pypi.org/project/pycocotools/2.0.10/) | 2.0.10 | FreeBSD per package metadata | COCO evaluation / 指标评估 |
| [NumPy](https://numpy.org/doc/stable/license.html) | Unpinned / 未固定 | BSD 3-Clause, additional notices | Arrays / 数组 |
| [Pillow](https://pillow.readthedocs.io/en/stable/about.html#license) | Unpinned / 未固定 | Check installed PIL/Pillow license | Image processing and figures / 图像处理与绘图 |
| [PyYAML](https://github.com/yaml/pyyaml/blob/main/LICENSE) | Unpinned / 未固定 | MIT | Training configuration / 训练配置 |

The [Ultralytics release metadata](https://github.com/ultralytics/ultralytics/blob/v8.3.163/pyproject.toml) uses both the label AGPL-3.0 and a v3-or-later classifier. See the [distribution license](https://github.com/ultralytics/ultralytics/blob/v8.3.163/LICENSE) and [vendor licensing information](https://www.ultralytics.com/license). This inventory makes no assertion that a separate enterprise agreement exists.

Ultralytics 的版本元数据同时使用 AGPL-3.0 标记与 v3 或后续版本分类。请核对实际使用的发行包、模型来源和适用条款。此清单不代表项目取得了企业授权。

## Data, models and figures / 数据、模型与图表

- **[VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset)**. Obtain images and annotations from the dataset provider. Follow its terms and citation guidance. The detection GIFs map annotations and predictions for three development scenes. The optional local HTML viewer embeds original images. Keep that viewer, split manifests and per-scene JSON local.
- **VisDrone2019-DET**。请从数据提供方获取图像及标注，遵循获取时的条款和引用要求。检测动图展示三个开发集场景的标注框和预测框。离线查看器会嵌入原图，请将查看器、划分清单和逐场景 JSON 留在本地。
- **Model files**. Supply trusted checkpoints separately. The source release excludes weights, ONNX exports and TensorRT engines. Review the terms for the exact model before sharing any derived file.
- **模型文件**。请自行提供可信权重。源码版本不含权重、ONNX 导出文件和 TensorRT 引擎。分享衍生文件前请核实所用模型的具体条款。
- **Measurements and illustrations**. The study tables, Jetson rerun summaries and rendered charts have separate provenance. Consult docs/evidence.md, docs/jetson-rerun.md and docs/detections.md. A software license alone does not establish permission to redistribute all these materials.
- **测量与图表**。论文表格、Jetson 复测汇总与图表的来源分别见上述文档。各项材料的再分发范围需要单独确认。

## Device tools and fonts / 设备工具与字体

Jetson experiments invoke locally installed NVIDIA tools including TensorRT trtexec, tegrastats, nvpmodel and jetson_clocks. Refer to the terms supplied with the installed NVIDIA software. The rendering scripts use local fonts such as Segoe UI and Microsoft YaHei or user-selected substitutes. No NVIDIA binaries or font files are included.

实板实验调用本机安装的 NVIDIA 工具，请核对相应版本随附的条款。绘图脚本使用本机字体或用户指定的替代字体。项目不附带 NVIDIA 二进制工具或字体文件。
