"""Validate private tegrastats logs and export only window-level GPU load."""
import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean

from replay import read
from jetson.protocol import digest, schedule

KEYS = ("cycle", "run", "model")
PATTERN = re.compile(r"GR3D_FREQ ([\d.]+)%@\[([\d.]+)\].*?gpu@([\d.]+)C.*?VDD_IN ([\d.]+)mW")


def records():
    rows = read("jetson-rerun/windows")
    expected = [(str(c), str(r), m) for c, r, m in schedule() if r]
    if [tuple(row[k] for k in KEYS) for row in rows] != expected:
        raise ValueError("Window order differs from the benchmark schedule")
    return rows


def extraction(folder):
    manifest = json.loads((folder/"complete.json").read_text())["files"]
    for row in records():
        rel = "cycle{cycle}/{run}-{model}.stats".format(**row)
        path = folder/rel
        if digest(path) != manifest[rel]:
            raise ValueError("Checksum mismatch in " + rel)
        samples = []
        for line in path.read_text(encoding="utf-8").splitlines():
            hit = PATTERN.search(line)
            if not hit:
                raise ValueError("Malformed sensor row in " + rel)
            samples.append(list(map(float, hit.groups())))
        if len(samples) != int(row["samples"]) or any(not 0 <= s[0] <= 100 for s in samples):
            raise ValueError("Invalid sample count or load in " + rel)
        load, *avgs = map(mean, zip(*samples))
        for key, value in zip(("gpu_mhz", "gpu_c", "vdd_in_mw"), avgs):
            if not math.isclose(float(row[key]), value, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"{key} mismatch in {rel}")
        yield dict(row, gpu_load=f"{load:.6f}"), samples


def joined():
    loads = read("jetson-rerun/load")
    result = []
    for row, load in zip(records(), loads, strict=True):
        if any(row[k] != load[k] for k in KEYS) or not 0 <= float(load["gpu_load"]) <= 100:
            raise ValueError("Misaligned GPU load data")
        result.append(dict(row, gpu_load=load["gpu_load"]))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, help="Export window loads to a new CSV file")
    parser.add_argument("--dashboard", type=Path, help="Optional private offline HTML output")
    args = parser.parse_args(argv)
    paths = [p.resolve() for p in (args.output, args.dashboard) if p]
    if len(set(paths)) != len(paths) or any(p.exists() or not p.parent.is_dir() for p in paths):
        parser.error("Choose distinct new files in existing directories")
    points = list(extraction(args.folder))
    for (row, _), expected in zip(points, joined(), strict=True):
        if row != expected:
            raise ValueError("GPU load mismatch at cycle {cycle}, run {run}, model {model}".format(**row))
    if args.output:
        with args.output.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=(*KEYS, "gpu_load"), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(r for r, _ in points)
    if args.dashboard:
        template = Path(__file__).with_name("telemetry.html.in").read_text(encoding="utf-8")
        html = template.replace("__WINDOWS__", json.dumps(points, separators=(",", ":")).replace("<", r"\u003c"))
        with args.dashboard.open("x", encoding="utf-8") as stream:
            stream.write(html)
    print("Verified", len(points), "windows,", sum(len(s) for _, s in points), "samples")


if __name__ == "__main__":
    main()
