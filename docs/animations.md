# README animations / 首页动图

The accuracy animation starts at the 4% example, then cycles through all six [budget rows](../data/budget.csv). The dashed line marks the unpruned ONNX Small AP (5.814%). The gap in percentage points is scale-max minus global for direct resize on the fixed calibration subset.

精度图从 4% 示例开始，依次显示六档预算。虚线为未剪枝基线。右侧差值为直接缩放下最大秩减去全局排序的 Small AP，单位为百分点。

The timing animation reads [five cycles](../data/jetson-rerun/cycles.csv). Each row compares a candidate with its own cycle’s baseline. Green indicates a reduction of at least 1%. Pulse size only highlights a value. No intermediate observations are interpolated.

测速图按轮次播放，绿色表示比同轮基线至少快 1%。圆点大小变化只用于提示，不表示额外测量。可查看[精度静态图](../assets/budget.svg)与[耗时静态图](../assets/jetson-rerun.svg)。

## Channel pruning / 通道剪枝

The animation runs the [selection code](../replay.py) on [direct-resize scores](../data/direct.csv) and checks both ordered lists against the [archive](../data/expected.csv). At the 4% parameter cap, all selected groups are on layer 7. The diagram shows its 32 groups out of the 60 candidates across four layers. Selection is sequential. The [structural slice](pruning.md) removes the selected channels together.

The last frame uses the recorded development Small AP for each completed model. The 0.178 percentage point difference compares scale-max with global ranking on one fixed subset. Intermediate frames do not represent trained models.

动画从四层共 60 个候选组中聚焦第 7 层的 32 组。4% 是全模型参数预算，第 7 层实际移除 72 个通道。按评分逐组选中后，代码一次性裁剪卷积输出、批归一化参数和后续模块的对应输入。结尾展示固定校准子集下两个完整模型的开发集 Small AP。中间步骤没有单独测量精度。

## Rebuild / 重新生成

Run from the repository root. Viewing the GIFs requires no installation. Only the animation generator needs Pillow.

```sh
python -m pip install "Pillow>=10"
python animate_results.py
python animate_pruning.py
```

Windows defaults are Segoe UI and Microsoft YaHei. For other platforms set CHART_FONT, CHART_BOLD, CHART_ZH and CHART_ZH_BOLD to regular and bold font paths for English and Chinese. Fonts and Pillow versions can affect appearance.

默认使用 Windows 的 Segoe UI 和微软雅黑。其他平台可通过以上四个环境变量指定英文、中文的常规和粗体字体文件。字体和 Pillow 版本可能影响渲染。
