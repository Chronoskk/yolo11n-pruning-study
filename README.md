# YOLO11n pruning on VisDrone

**Which channel groups change when object scale enters the ranking?**

This repository accompanies *Evaluating Scale-Conditioned Channel-Group Ranking for YOLO11n Pruning in Aerial Detection on Jetson Orin Nano*. It replays channel selection from saved calibration scores. Training, AP evaluation and device benchmarking are outside this release.

## Run offline

With Python 3.12 and no third-party packages, run the following from this directory.

```sh
python replay.py
```

The script checks 18 ordered selections against archived plans at 1%, 2% and 4%. It also checks parameter counts for all 36 combinations of two calibration transforms, three rules and six caps. Output tokens such as `7.32` identify layer 7 and starting channel 32, using zero-based offsets.

## A one-group exchange

At the 4% cap with direct resizing, global ranking removes channels 32–39 where both scale-based rules remove 136–143 instead. Eight other groups are shared. All three models retain 2,490,270 of 2,591,790 parameters.

| Seed 42, 4% cap | Global | Mean-rank | Scale-max |
|---|---:|---:|---:|
| Direct, development Small AP (%) | 5.573 | 5.751 | 5.751 |
| Letterbox, development Small AP (%) | 5.686 | 5.679 | 5.679 |
| Direct, official Overall AP (%) | 15.545 | 15.820 | 15.820 |
| Letterbox, official Overall AP (%) | 15.801 | 15.804 | 15.804 |

At this cap, mean-rank and scale-max select the same set within each transform. All four unique pruned models fall below the official baseline of 16.127%. Development uses 801 images and official validation uses 548.

This coverage-first calibration subset is separate from ten random draws. Across those draws the reported mean Small AP differences (scale-max minus global) were +0.0021 percentage points for direct resizing and +0.0099 for letterboxing. Both 95% intervals included zero. On Jetson Orin Nano, none of eight candidates reduced median TensorRT GPU compute time by at least 1% in all five build cycles.

## Evidence and limits

- [Direct](data/direct.csv) and [letterbox](data/letterbox.csv) contain seed-42 sensitivities and per-group parameter costs. Each row represents eight channels. Global uses the full loss score. Mean and max aggregate average-tie ranks across three object sizes.
- Groups are ordered by ascending score, layer and offset. Skip groups exceeding the 50% per-edge limit. Stop at the first eligible group exceeding the remaining budget. [Archived selections](data/expected.csv) preserve removal order.
- [Table IV](data/budget.csv) reports development Small AP in percent. D and L denote direct and letterbox calibration. G, M and X denote global, mean-rank and scale-max.
- [Table VI](data/official.csv) and [Table VIII](data/timing.csv) contain rounded paper summaries. Hits count successful build cycles. W and B denote within-build and between-build variation. The script checks summary outcomes only. It does not reconstruct predictions, random draws or individual timings.
