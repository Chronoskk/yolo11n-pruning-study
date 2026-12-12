"""Replay the separate two-model pilot without requiring TensorRT."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .analyze import parse, passed, save_csv, sensors
from .protocol import BUILD, digest

MODELS = ("baseline", "budget1_mean")


def pilot(folder):
    record = json.loads((folder/"timing_complete.json").read_text(encoding="utf-8"))
    if (record["builds"], record["measurements"]) != (6, 18):
        raise ValueError("Expected the three-cycle pilot")

    def checked(rel):
        path = folder/rel
        if digest(path) != record["files"][rel]:
            raise ValueError(f"Checksum mismatch for {rel}")
        return path.read_text(encoding="utf-8")

    print("Whole-session telemetry (includes builds)", sensors(checked("tegrastats.log")))
    rows = []
    for cycle in range(1, 4):
        for model in MODELS:
            passed(checked(f"cycle{cycle}/build-{model}.log"), BUILD)
            for run in range(1, 4):
                p50, p95 = parse(checked(f"cycle{cycle}/{run}-{model}.log"))
                rows.append(dict(cycle=cycle, model=model, run=run, p50_ms=p50, p95_ms=p95))
    return rows


def summarize(rows):
    values = {(int(r["cycle"]), r["model"], int(r["run"])):
              (float(r["p50_ms"]), float(r["p95_ms"])) for r in rows}
    if len(values) != 18 or len(rows) != 18:
        raise ValueError("Incomplete pilot")
    for cycle in range(1, 4):
        for model in MODELS:
            p50, p95 = map(mean, zip(*(values[cycle, model, i] for i in range(1, 4))))
            if model == "baseline":
                baseline = p50
            yield cycle, model, p50, p95, 100*(p50/baseline-1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.archive:
        records = pilot(args.archive)
    else:
        path = Path(__file__).resolve().parents[1]/"data"/"pilot_timing.csv"
        with path.open(encoding="utf-8", newline="") as f:
            records = list(csv.DictReader(f))
    if args.output:
        save_csv(args.output, records)
    print("Pilot only | cycle model P50_ms P95_ms delta_pct")
    for row in summarize(records):
        print(*row)
