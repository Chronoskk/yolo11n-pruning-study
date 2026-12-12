"""Rebuild the study split and calibration draws without copying images."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

REFERENCE = Path(__file__).resolve().parent / "data" / "splits.json"


def convert(lines, width, height):
    boxes = []
    for line in lines:
        if not line.strip():
            continue
        x, y, w, h, score, cls, _, _ = map(float, line.strip().rstrip(",").split(","))
        if score != 1 or cls not in range(1, 11) or min(w, h) <= 0:
            continue
        l, t = max(0, x), max(0, y)
        r, b = min(width, x+w), min(height, y+h)
        if r > l and b > t:
            values = ((l+r)/2/width, (t+b)/2/height, (r-l)/width, (b-t)/height)
            boxes.append([int(cls)-1, *[float(f"{v:.8f}") for v in values]])
    return boxes


def prefix(name):
    return name.split("_")[0]


def split(names):
    counts = Counter(map(prefix, names))
    groups = list(counts)
    random.Random(42).shuffle(groups)
    held = set()
    total = 0
    for group in groups:
        if total >= round(len(names)*0.1):
            break
        held.add(group)
        total += counts[group]
    return ([n for n in names if prefix(n) not in held],
            [n for n in names if prefix(n) in held])


def features(record):
    w, h, boxes = record
    cells = Counter()
    for cls, _, _, bw, bh in boxes:
        area = (bw*w)*(bh*h)
        cells[cls, int(area >= 1024)+int(area >= 9216)] += 1
    return cells


def choose(train, cells, seed, size=256):
    candidates = list(train)
    if len(candidates) < size:
        raise ValueError("Insufficient calibration candidates")
    random.Random(seed).shuffle(candidates)
    available = Counter(k for n in candidates for k in cells[n])
    missing = {k: min(12, v) for k, v in available.items()}
    rarity = {n: sum(v/available[k] for k, v in cells[n].items()) for n in candidates}
    totals = {n: sum(cells[n].values()) for n in candidates}
    used = Counter()
    selected = []

    def priority(n):
        gain = sum(min(v, missing[k]) for k, v in cells[n].items()) if need else 0
        return gain, rarity[n], -used[prefix(n)], -totals[n]

    for _ in range(size):
        need = any(missing.values())
        winner = max(candidates, key=priority)
        candidates.remove(winner)
        selected.append(winner)
        used[prefix(winner)] += 1
        for k, v in cells[winner].items():
            missing[k] = max(0, missing[k]-v)
    return selected


def digest(names):
    return sha256(("\n".join(names)+"\n").encode()).hexdigest()


def records_digest(records):
    payload = json.dumps(records, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


def validate(data):
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if records_digest(data["records"]) != reference.pop("records"):
        raise ValueError("Image dimensions or normalized labels differ from the study")
    for key, checksum in reference.items():
        if digest(data[key]) != checksum:
            raise ValueError(f"Unexpected membership or order in {key}")
    if set(data["primary"]) & set(data["stability"]):
        raise ValueError("Overlapping calibration draws")


def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    validate(data)
    return data


def prepare(raw):
    from PIL import Image

    records = {}
    for part, count in (("train", 6471), ("val", 548)):
        folder = raw / ("VisDrone2019-DET-" + part)
        paths = sorted((folder / "images").glob("*.jpg"))
        if len(paths) != count:
            raise ValueError(f"Expected {count} {part} images in {folder}")
        if part == "val":
            official = [p.name for p in paths]
            continue
        for path in paths:
            with Image.open(path) as im:
                w, h = im.size
            label = folder / "annotations" / (path.stem+".txt")
            boxes = convert(label.read_text(encoding="utf-8-sig").splitlines(), w, h)
            records[path.name] = (w, h, boxes)
    train, dev = split(list(records))
    cells = {n: features(records[n]) for n in train}
    primary = choose(train, cells, 42)
    excluded = set(primary)
    stability = choose([n for n in train if n not in excluded], cells, 43)
    data = dict(train=train, dev=dev, official=official, primary=primary,
                stability=stability, records=records)
    validate(data)
    return data


def image_path(raw, name):
    return raw / "VisDrone2019-DET-train" / "images" / name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, separators=(",", ":"))
    print({k: len(v) for k, v in manifest.items()})
