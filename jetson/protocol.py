"""Fixed study panel and reproducible new measurement order."""
import hashlib
import json

# Canonical names for unique weights. See docs/jetson.md for aliases.
PANEL = {
    "base": None,
    "d1g": ("direct", "global", 1),
    "d1m": ("direct", "mean", 1),
    "d1x": ("direct", "scale_max", 1),
    "l1m": ("letterbox", "mean", 1),
    "d4g": ("direct", "global", 4),
    "d4m": ("direct", "mean", 4),
    "l4g": ("letterbox", "global", 4),
    "l4m": ("letterbox", "mean", 4),
}
BUILD = ["--profilingVerbosity=detailed", "--skipInference"]
TIMING = ["--warmUp=3000", "--duration=30", "--noDataTransfers"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def schedule():
    names = list(PANEL)
    for cycle in range(1, 6):
        for run in range(0, 11 if cycle == 1 else 4):
            offset = (2*(cycle-1)+run) % len(names)
            order = names[offset:] + names[:offset]
            for model in order if (cycle+run) % 2 else reversed(order):
                yield cycle, run, model


def plan(folder):
    return dict(schema=1, sha256={m: digest(folder/(m+".onnx")) for m in PANEL},
                build=BUILD, timing=TIMING, jobs=list(map(list, schedule())))


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
