"""Replay seed-42 group selection using only the Python standard library."""
import csv
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
BASE = 2_591_790
PARAMS = [2_569_230, 2_546_670, 2_524_110, 2_490_270, 2_467_710, 2_445_150]


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def ranks(values):
    # Average of first and last one-based positions for tied scores.
    result = {}
    offset = 0
    for value, count in sorted(Counter(values).items()):
        result[value] = offset + (count + 1) / 2
        offset += count
    return [result[v] for v in values]


def scores(rows):
    bins = [ranks([float(row[k]) for row in rows]) for k in ("small", "medium", "large")]
    maximum = [max(t) / len(rows) for t in zip(*bins)]
    if len(rows) != 60 or maximum != [float(r["scale_max"]) for r in rows]:
        raise ValueError("Unexpected group count or scale-max ranks")
    return {"global": [float(r["global"]) for r in rows],
            "mean": [sum(t) / (3 * len(rows)) for t in zip(*bins)],
            "scale_max": maximum}


def select(rows, values, cap):
    counts = Counter()
    groups = []
    used = 0
    order = sorted(range(len(rows)), key=lambda i: (
        values[i], int(rows[i]["layer"]), int(rows[i]["start"])))
    for i in order:
        row = rows[i]
        layer = row["layer"]
        if (counts[layer] + 1) * 8 > int(row["width"]) // 2:
            continue
        cost = int(row["cost"])
        if used + cost > BASE * cap // 100:
            break
        used += cost
        counts[layer] += 1
        groups.append(layer + "." + row["start"])
    return groups, BASE - used


def main():
    expected = {(r["mode"], int(r["cap"]), r["rule"]): r["groups"].split()
                for r in read("expected")}
    if len(expected) != 18:
        raise ValueError("Expected 18 archived selections")
    for mode in ("direct", "letterbox"):
        rows = read(mode)
        methods = scores(rows)
        for cap, params in enumerate(PARAMS, 1):
            for rule, values in methods.items():
                groups, remaining = select(rows, values, cap)
                key = mode, cap, rule
                if remaining != params or (cap in (1, 2, 4) and groups != expected.pop(key)):
                    raise ValueError(f"Mismatch at {key}")
                if cap == 4:
                    print(mode, rule, *groups)
    print("Matched 18 ordered selections and 36 parameter counts.")
    official = read("official")
    timing = read("timing")[1:]
    below = sum(float(r["ap_pct"]) < float(official[0]["ap_pct"]) for r in official[1:])
    passed = sum(r["hits"] == "5/5" for r in timing)
    print(f"Reported results: {below}/4 below baseline AP, {passed}/8 passed all cycles.")
    if len(official) != 5 or len(timing) != 8 or below != 4 or passed:
        raise ValueError("Unexpected paper summaries")


if __name__ == "__main__":
    main()
