# README animations / 首页动图

The accuracy animation starts at the 4% example, then cycles through all six [budget rows](../data/budget.csv). The dashed line marks the unpruned ONNX Small AP (5.814%). The gap in percentage points is scale-max minus global for direct resize on the fixed calibration subset.

精度图从 4% 示例开始，依次显示六档预算。虚线为未剪枝基线。右侧差值为直接缩放下最大秩减去全局排序的 Small AP，单位为百分点。

The timing animation reads [five cycles](../data/jetson-rerun/cycles.csv). Each row compares a candidate with its own cycle’s baseline. Green indicates a reduction of at least 1%. Pulse size only highlights a value. No intermediate observations are interpolated.

测速图按轮次播放，绿色表示比同轮基线至少快 1%。圆点大小变化只用于提示，不表示额外测量。可查看[精度静态图](../assets/budget.svg)与[耗时静态图](../assets/jetson-rerun.svg)。

## Channel pruning / 通道剪枝

The animation runs the [selection code](../replay.py) on [direct-resize scores](../data/direct.csv) and checks both ordered lists against the [archive](../data/expected.csv). At the 4% parameter cap, all selected groups are on layer 7. The diagram shows its 32 groups out of the 60 candidates across four layers. Selection is sequential. The [structural slice](pruning.md) removes the selected channels together.

The last frame uses the recorded development Small AP for each completed model. The 0.178 percentage point difference compares scale-max with global ranking on one fixed subset. Intermediate frames do not represent trained models.

动画从四层共 60 个候选组中聚焦第 7 层的 32 组。4% 是全模型参数预算，第 7 层实际移除 72 个通道。按评分逐组选中后，代码一次性裁剪卷积输出、批归一化参数和后续模块的对应输入。结尾展示固定校准子集下两个完整模型的开发集 Small AP。中间步骤没有单独测量精度。

## Board telemetry / 板端遥测

The GIF joins [window statistics](../data/jetson-rerun/windows.csv) and [mean GR3D load](../data/jetson-rerun/load.csv) by cycle, run and model. The highlighted P50 is a TensorRT summary. The other tracks average 64 or 65 samples in that window. VDD_IN uses the first power reading in mW, displayed in watts. The cursor pauses at cycle boundaries. Frame duration is unrelated to wall time.

GIF 使用仓库中的两个窗口级表格。各轮按实际执行次序排列。每个窗口标出 TensorRT 耗时中位数及四项硬件均值，窗口间没有插值。传感器采样包括启动和预热，因此不应按单次推理解释。图中各条纵轴范围固定且独立。

From the repository root, check a private copy of the original rerun archive. The first command only reads files. It checks the 198 sensor file hashes, sample counts, clocks, temperatures, power and mean GPU load against the manifest and reference tables. The optional second command writes a separate CSV and a private dashboard with per-sample data. Use new filenames in an existing directory.

在仓库根目录运行第一条命令，只读核对原始复测归档的 198 份采样文件摘要、采样数、频率、温度、功率和平均 GPU 负载。第二条命令可选，在已有目录中另存负载表和离线交互页。两个选项可以单独使用，请指定新文件名。页面嵌入逐条采样数据，请保留在本地。

```sh
python telemetry.py outputs/run-v05-formal
python telemetry.py outputs/run-v05-formal --output outputs/load.csv --dashboard outputs/jetson-telemetry.html
```

See [detection examples](detections.md) for the separate ONNX inference and box-map workflow. 检测框动画需单独运行推理，详见[示例说明](detections.md)。

## Cover and charts / 封面与静态图

The cover arranges the 32 eight-channel groups of layer 7 in four rows. Pale tiles mark the eight groups removed by both rules. The raised tiles show the global-only (7.32) and scale-max-only (7.136) removals at the 4% cap with direct calibration. The layout illustrates group membership, not spatial positions in a feature map.

封面把第 7 层的 32 个通道组分成四行。浅蓝色为共同移除的八组，橙色为全局排序独有的 7.32，青色为最大秩独有的 7.136。方块位置表示分组顺序，与特征图空间位置无关。

## Social preview / 分享预览图

[English PNG](../assets/social-preview.png) · [中文 PNG](../assets/social-preview-zh.png)

These 1280 × 640 cards use the same layer 7 group exchange as the README cover. The footer counts unique models, model–cycle pairs and timing windows in the independent Jetson rerun. The PNG files are separate from the repository’s social preview setting.

两张分享图沿用第 7 层的选组示意。底部数字取自独立实板复测，依次为模型数、引擎构建次数和测速窗口数。生成或提交图片不会自动修改 GitHub 分享预览设置。

## Rebuild / 重新生成

Run from the repository root. Viewing the GIFs requires no installation. The four static SVG figures need only the standard library. The covers and GIFs use Pillow.

```sh
python figures.py
python -m pip install "Pillow>=10"
python cover.py
python social_preview.py
python animate_results.py
python animate_pruning.py
python animate_telemetry.py
```

Windows defaults are Segoe UI and Microsoft YaHei. For other platforms set CHART_FONT, CHART_BOLD, CHART_ZH and CHART_ZH_BOLD to regular and bold font paths for English and Chinese. Fonts and Pillow versions can affect appearance.

默认使用 Windows 的 Segoe UI 和微软雅黑。其他平台可通过以上四个环境变量指定英文、中文的常规和粗体字体文件。字体和 Pillow 版本可能影响渲染。
