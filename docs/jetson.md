# Jetson Orin Nano · GPU compute time / 板端测速

[English](../README.md) · [中文](../README_CN.md) · [Paper summaries](../data/timing.csv)

## 1. Desktop / 电脑端

Replay [18 pilot runs](../data/pilot_timing.csv) without a GPU or model. The first command is sufficient for this check. The second command needs the [study environment](study.md) and the original trusted checkpoint. Use a fresh output folder.

```sh
python -m jetson.pilot
python -m jetson.package --weights BEST.pt --output outputs/jetson-v05
```

The pilot covers baseline and D1 M over three cycles (experiments 80–81). Negative change means faster. Only one of the three pilot cycles reached −1%. This cannot verify Table VIII. The five-cycle paper table remains a separate summary.

第一条命令仅复算旧实验的三轮数据。第二条命令打包九份静态 640×640、batch 1、FP32、opset 17 的 ONNX。每份先通过模型检查，再以一个固定随机输入对比 PyTorch 输出。导出文件含模型权重，请保留在本机和自己的板卡上。

| ID | Selection | Equivalent selections |
|---|---|---|
| base | Unpruned | |
| d1g | Direct 1% global | |
| d1m | Direct 1% mean | Letterbox 1% global |
| d1x | Direct 1% scale-max | |
| l1m | Letterbox 1% mean | Letterbox 1% scale-max |
| d4g | Direct 4% global | |
| d4m | Direct 4% mean | Direct 4% scale-max |
| l4g | Letterbox 4% global | |
| l4m | Letterbox 4% mean | Letterbox 4% scale-max |

## 2. Board / 板端

Copy the bundle contents into a writable directory on your own Jetson Orin Nano. Run the following commands inside it. Use Python 3.10+, TensorRT 10.7.0, trtexec, tegrastats, nvpmodel and jetson_clocks. Check that MAXN_SUPER mode 2 is already active. The scripts only query device settings. If needed, pass the installed executable path via `--trtexec`.

将包内文件复制到 Jetson 的独立目录，进入该目录，先校验文件，再试跑一次基线。试跑会真正构建一个引擎并测速一次。检查 smoke.json 中的 P50、P95、采样数、GPU 频率、温度和输入功率。如有错误，请保留日志，换新目录重试。

```sh
python3 run.py
python3 run.py --smoke --output ../trial-v05
```

### Restricted monitoring permissions / 采样权限

If ordinary users see only `GR3D_FREQ 0%` or cannot query clocks, use this alternative smoke command in the same terminal after verifying the bundle.

```sh
sudo -v && python3 run.py --smoke --sudo-monitor --output ../trial-v05-monitor
```

Only the fixed clock query and tegrastats commands use sudo. A four-second probe checks telemetry before the build. Python and TensorRT run as your user. Cached authorization can expire during a long run. Validate monitoring access for the entire session before starting five cycles.

若普通用户看不到 GPU 频率或无法查询时钟，校验包后在同一终端用上面的命令替代普通试跑。仅时钟查询和采样使用管理员权限。授权过期会中断实验，先验证基线，暂勿直接启动五轮任务。

Optional `--refresh-sudo` calls `sudo -n -v` before each job and every 60 seconds during engine construction. This extends the terminal's authorization during the experiment. Use it only in a trusted session. Run `sudo -k` afterwards to invalidate the cached timestamp. No system policy changes are required. Test with smoke first. The sampler has a 50-second limit per timing window. Startup and timing must fit inside it. Late samples after trtexec returns are discarded.

长时实验可显式加 `--refresh-sudo`，在每项任务前及构建期间每分钟刷新当前终端的授权。先用同样选项试跑，结束后可用 `sudo -k` 使缓存失效。采样上限为 50 秒，包含进程启动，超出上限会中断。等待监控退出时新增的采样会被截去。

### Smoke checkpoint / 试跑验收

The first command verifies file digests and the schedule only. The second should create `../trial-v05/smoke.json`. Before a full run, inspect the following.

- Confirm that the trial contains a nonempty `cycle1/base.engine` and a completed TensorRT log. Check that 0 < P50 ≤ P95 in milliseconds.
- Confirm that `samples` is positive and inspect `gpu_mhz`, `gpu_c` and `vdd_in_mw`. Inspect the raw .stats file if any value is missing or implausible.
- A smoke run intentionally has no `complete.json`. Do not pass it to the full analyzer. If a check fails, preserve the directory and retry in a new one.

仅校验包时不会检查设备环境。基线试跑成功后先看 smoke.json，确认 P50、P95、采样数、频率、温度和功率。若设备版本、功耗模式或采样格式不匹配，保留报错与原日志，先不要启动正式任务。

### Full run / 正式运行

Only start the full run when the board can be dedicated to the experiment. Allow six hours or more if builds take 210 seconds and measurements take 50 seconds including cleanup. Allow several GB of free storage for engines, timing caches and logs. Actual time and size vary. Each command requires a fresh result directory. A stopped run is incomplete.

试跑通过后再运行以下命令。默认不启动正式实验。运行期间避免其他 GPU 任务，保留整个结果目录。中断后不合并残缺的轮次。

```sh
python3 run.py --execute --output ../run-v05
python3 analyze.py ../run-v05 --output ../report-v05
```

If the board requires privileged monitoring, use the following alternative in a trusted terminal. Run the smoke test first and inspect its results as described above. Use a fresh directory for each attempt.

若采样需要管理员权限，在可信终端使用以下替代流程。先按上文检查试跑结果，每次使用新的输出目录。

```sh
sudo -v && python3 run.py --smoke --sudo-monitor --refresh-sudo --output ../trial-v05-refresh
sudo -k
```

After the smoke checks pass, keep the session connected until the full run finishes. Invalidate the cached authorization even if interrupted. Analyze only a completed run.

试跑通过后再执行正式任务，保持终端连接。即使中断也请执行 `sudo -k` 清除缓存授权。仅对完成的任务执行分析。

```sh
sudo -v && python3 -u run.py --execute --sudo-monitor --refresh-sudo --output ../run-v05-formal
sudo -k
```

```sh
python3 analyze.py ../run-v05-formal --output ../report-v05-formal
```

The analyzer requires manifest entries and matching hashes for `before.json`, `after.json` and a `state.json` in each of the five cycle directories. Keep these snapshots with the plan, events and measurements.

分析器会检查运行前后及五轮共七份设备状态文件是否列入清单、文件是否存在、摘要是否一致。请随计划、事件和测量文件一并保存。

## 3. Interpretation / 结果解读

- Five cycles each build nine engines with independent cache paths, FP32 and TF32 permitted. This is a new deterministic rotating order. The original full execution order was unavailable.
- The first build has ten runs per model. Later builds have three. Each trtexec measurement warms up for 3 seconds, times 30 seconds and excludes data transfers. All 198 windows include process startup and warm-up in their 500 ms telemetry sampling.
- `windows.csv` holds individual medians, P95, sample counts and mean telemetry. `cycles.csv` averages the first three P50 and P95 values per build. `summary.csv` weights the five builds equally. SD W uses ten first-build medians. SD B uses five build means. The mean percentage change uses paired cycles. Hits require P50 at most 99% of the same-cycle baseline. Only 5/5 qualifies.
- `correlations.json` centers each variable within model and build before pooling windows. A constant variable yields null. These correlations are descriptive. No causal attribution or end-to-end latency claim is supported.

九个模型共 45 次构建、198 个测速窗口。首轮第 4 至 10 次只进入波动与遥测分析。每轮按同轮基线判断，五轮都降低至少 1% 才达标。这里不评估 TensorRT 引擎 AP。现有 ONNX 精度不能代替板端精度。

## Validation boundary / 验证范围

Desktop checks cover model export, dry run, archived pilot log parsing and a simulated five-cycle integration test. The [board rerun](jetson-rerun.md) covers all five cycles on one Orin Nano. Keep results separate from the original paper summaries.

已完成桌面端导出、包校验、旧日志回放和模拟流程检查。已在一台 Orin Nano 上完成五轮实测。请勿将模拟结果或三轮试验填入论文五轮表。
