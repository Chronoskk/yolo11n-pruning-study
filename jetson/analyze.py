"""Validate TensorRT logs and summarize full five-cycle runs."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev, correlation, StatisticsError

if __package__:
    from .protocol import PANEL, TIMING, BUILD, digest, schedule, write
else:
    from protocol import PANEL, TIMING, BUILD, digest, schedule, write


def passed(log, flags):
    status = [line for line in log.splitlines() if "PASSED TensorRT.trtexec" in line]
    if (len(status) != 1 or "FAILED TensorRT.trtexec" in log
            or "TensorRT version: 10.7.0" not in log
            or not status[0].endswith(" ".join(flags))):
        raise ValueError("Invalid TensorRT version, flags or completion status")


def parse(log):
    passed(log, TIMING)
    matches = re.findall(r"GPU Compute Time: min = .*?median = ([\d.]+) ms,"
                         r".*?percentile\(95%\) = ([\d.]+) ms", log)
    if len(matches) != 1:
        raise ValueError("Expected exactly one GPU compute summary")
    p50, p95 = map(float, matches[0])
    if not (0 < p50 <= p95 and math.isfinite(p95)):
        raise ValueError("Invalid GPU compute times")
    return p50, p95


def sensors(log):
    pattern = (r"GR3D_FREQ [\d.]+%@\[?([\d.]+).*?gpu@([\d.]+)C"
               r".*?VDD_IN ([\d.]+)mW")
    samples = [tuple(map(float, row)) for row in re.findall(pattern, log)]
    if not samples:
        raise ValueError("Missing GPU frequency, temperature or VDD_IN telemetry")
    return dict(samples=len(samples), **dict(zip(
        ("gpu_mhz", "gpu_c", "vdd_in_mw"), map(mean, zip(*samples)))))


def summarize(rows):
    by_id = {(r["cycle"], r["run"], r["model"]): r for r in rows}
    expected = {job for job in schedule() if job[1]}
    if len(rows) != len(expected) or set(by_id) != expected:
        raise ValueError("Need exactly 198 distinct measurement windows")
    result, detail = [], []
    for name in PANEL:
        def series(cycle, metric, n=3):
            return [by_id[cycle, r, name][metric] for r in range(1, n+1)]

        times = [mean(series(c, "p50_ms")) for c in range(1, 6)]
        tails = [mean(series(c, "p95_ms")) for c in range(1, 6)]
        if name == "base":
            baseline = times
        changes = [100*(v/b-1) for v, b in zip(times, baseline)]
        hits = [v <= .99*b for v, b in zip(times, baseline)]
        for i in range(5):
            detail.append(dict(model=name, cycle=i+1, p50_ms=times[i], p95_ms=tails[i],
                               delta_pct=changes[i], hit=hits[i]))
        result.append(dict(model=name, p50_ms=mean(times), p95_ms=mean(tails),
                           sd_w=stdev(series(1, "p50_ms", 10)), sd_b=stdev(times),
                           delta_pct=mean(changes), hits=f"{sum(hits)}/5" if name != "base" else "--"))
    return result, detail


def centered_correlations(rows):
    """Remove each model/build mean before pooling all timing windows."""
    keys = ("p50_ms", "gpu_mhz", "gpu_c", "vdd_in_mw")
    residuals = {k: [] for k in keys}
    for c in range(1, 6):
        for m in PANEL:
            group = [r for r in rows if r["cycle"] == c and r["model"] == m]
            for key in keys:
                avg = mean(r[key] for r in group)
                residuals[key].extend(r[key]-avg for r in group)
    result = {}
    for key in keys[1:]:
        try:
            result[key] = correlation(residuals["p50_ms"], residuals[key])
        except StatisticsError:
            result[key] = None
    return result


def collect(folder):
    record = json.loads((folder/"complete.json").read_text(encoding="utf-8"))
    required = {"plan.json", "events.json", "before.json", "after.json"}
    required.update(f"cycle{c}/state.json" for c, _, _ in schedule())
    missing = required.difference(record["files"])
    if missing:
        raise ValueError("Missing manifest entries: " + ", ".join(sorted(missing)))
    root = folder.resolve()
    for rel, sha in record["files"].items():
        path = (root/rel).resolve()
        if not path.is_relative_to(root) or not path.is_file() or digest(path) != sha:
            raise ValueError(f"Missing or changed file {rel}")
    config = json.loads((folder/"plan.json").read_text(encoding="utf-8"))
    if (digest(folder/"plan.json") != record["plan_sha256"]
            or config["jobs"] != list(map(list, schedule())) or config["build"] != BUILD
            or config["timing"] != TIMING or set(config["sha256"]) != set(PANEL)):
        raise ValueError("Plan mismatch")
    events = json.loads((folder/"events.json").read_text(encoding="utf-8"))
    if [(e["cycle"], e["run"], e["model"]) for e in events] != list(schedule()):
        raise ValueError("Execution order does not match the plan")
    rows = []
    for c, r, m in schedule():
        stem = f"cycle{c}/{r}-{m}"
        log = stem+".log"
        required = [log, stem+".stats" if r else f"cycle{c}/{m}.engine"]
        if any(k not in record["files"] for k in required):
            raise ValueError(f"Incomplete record for {stem}")
        text = (folder/log).read_text(encoding="utf-8")
        if f"/cycle{c}/{m}.engine" not in text:
            raise ValueError(f"Unexpected engine for {stem}")
        if r:
            p50, p95 = parse(text)
            telemetry = sensors((folder/(stem+".stats")).read_text(encoding="utf-8"))
            rows.append(dict(cycle=c, run=r, model=m, p50_ms=p50, p95_ms=p95, **telemetry))
        else:
            passed(text, BUILD)
    return rows


def save_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = collect(args.folder)
    table, cycles = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, values in (("windows", rows), ("cycles", cycles), ("summary", table)):
        save_csv(args.output/(name+".csv"), values)
    write(args.output/"correlations.json", centered_correlations(rows))
    print("Candidates passing all cycles:", [r["model"] for r in table if r["hits"] == "5/5"])


if __name__ == "__main__":
    main()
