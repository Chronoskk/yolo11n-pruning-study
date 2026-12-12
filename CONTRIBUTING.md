# Contributing

Start with the [offline checks](README.md) and describe which experiment or table your change affects. For a bug report, include the command with paths removed, the Python and package versions, and the smallest useful error excerpt.

- Run `python -m unittest -v` and `python replay.py` from the repository root. Mention skipped checks and any optional tests run separately.
- Regenerate charts with `python figures.py` when changing their inputs. Keep the [English](README.md) and [Chinese](README_CN.md) guides aligned.
- Save new results in a fresh local output directory. Preserve the original study references. State the split, calibration transform, ranking rule, cap and metric units for any new comparison.
- Keep checkpoints, ONNX exports, engines, datasets, full device logs, personal paths and credentials out of commits and issue attachments. Review `git diff --cached --stat` and `git diff --cached` before committing.

## 提交前检查

说明改动影响的实验和表格、运行环境、已执行和跳过的测试。更新图表时同步更新中英文说明。新增结果单独保存，注明数据划分、校准方式、排序规则、预算与指标单位。提交前核对暂存内容，避免上传权重、图片、设备日志、个人路径和凭据。
