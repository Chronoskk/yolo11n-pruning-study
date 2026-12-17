# Changelog

## [v1.0.0](https://github.com/Chronoskk/yolo11n-pruning-study/compare/v0.7.0...v1.0.0)

- Released the Jetson archive checks, read-only telemetry verification and bilingual reproduction guide tested in rc.1.
- Licensed the original code under AGPL-3.0-or-later and documented third-party materials.
- Linked the poster to the original timing table and distinguished it from the later five-cycle rerun.

正式版包含候选版的实板归档校验、只读遥测核对和双语复现指南。原创代码采用 AGPL-3.0-or-later。首页分别列出海报所用的论文数据和后续实板复测结果。

## [v1.0.0-rc.1](https://github.com/Chronoskk/yolo11n-pruning-study/compare/v0.7.0...v1.0.0-rc.1)

- Full Jetson analysis now requires both board snapshots and all five cycle snapshots in the manifest. Missing or changed files stop analysis.
- `telemetry.py` checks the archived GPU loads by default. Use `--output` for a separate CSV. Both CSV and dashboard exports require new filenames.
- Added [monitored board commands](docs/jetson.md), regression tests and ignore rules for private viewer files. The reference tables and figures are unchanged.

实板分析新增七份状态记录的完整性检查。遥测脚本默认只读，另存 CSV 需指定 `--output`，导出文件不再覆盖旧文件。补充了采样权限说明、回归测试和私有文件忽略规则。实验表格与图表保持不变。

## [v0.7.0](https://github.com/Chronoskk/yolo11n-pruning-study/compare/v0.6.0...v0.7.0)

- Added English and Chinese social preview cards built from the layer 7 selection and Jetson measurements.
- Reorganized both READMEs with layer 7 covers, section navigation, on-demand animations and a side-by-side comparison of paper and device timings.
- Compared detections across three development scenes using box maps and an offline viewer for local images.
- Added a bilingual replay of all 198 timing windows and an optional offline viewer for private sensor samples.
- Animated the layer 7 channel selections and structural slice for global and scale-max ranking at the 4% cap.

## [v0.6.0](https://github.com/Chronoskk/yolo11n-pruning-study/compare/v0.5.0...v0.6.0)

- Verified 585 archive entries and documented seven timing warnings. The original device archive stays private.
- Added bilingual animations for the six pruning budgets and five Jetson cycles.

- Added the five-cycle Jetson rerun, window-level checks and a comparison with Table VIII.
- Added optional privileged monitoring, a telemetry probe and opt-in sudo refresh during long builds.
- Clarified offline checks, required inputs, historical results and board validation status.
- Added a verification record, contribution guidance and a smoke-test checklist.

## [v0.5.0](https://github.com/Chronoskk/yolo11n-pruning-study/compare/v0.4.0...v0.5.0)

- Exported nine distinct ONNX models and checked desktop inference.
- Added a Jetson timing runner, a one-engine smoke mode and paired five-cycle reports.
- Replayed 18 archived pilot measurements. New device measurements remain pending.

## [v0.4.0](https://github.com/Chronoskk/yolo11n-pruning-study/compare/v0.3.0...v0.4.0)

- Rebuilt train/dev and both calibration draws from raw VisDrone annotations.
- Recomputed both primary Taylor score panels and matched 36 ordered selections.
- Reproduced baseline and direct 4% global and scale-max development AP in ONNX Runtime.
- Added an optional baseline training entry point. Full retraining was not performed.

## [v0.3.0](https://github.com/Chronoskk/yolo11n-pruning-study/compare/v0.2.0...v0.3.0)

- Added optional CPU structural pruning with frozen rankings and a random-weight demo.
- Verified all 36 study combinations against masked forward passes and checkpoint reloads.
- Added tensor fingerprints for 18 plans at 1%, 2% and 4% from 13 archived checkpoints.
- Added plan validation and an optional model integration test. No weights are distributed.

## [v0.2.0](https://github.com/Chronoskk/yolo11n-pruning-study/compare/v0.1.0...v0.2.0)

- Added Chinese and English guides, provenance notes and offline chart generation.
- Illustrated the channel exchange, six-cap AP scan and five-build GPU timing summaries.
- Added automated checks for local links, SVG freshness and documented 4% selections.
- Kept all six CSV files and the selection algorithm unchanged.

## [v0.1.0](https://github.com/Chronoskk/yolo11n-pruning-study/tree/v0.1.0)

- Added offline selection replay, reference data, unit tests and GitHub Actions.
