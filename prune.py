"""Apply frozen seed-42 selections to the study's unfused YOLO11n."""
import argparse
import csv
import math
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from replay import BASE, PARAMS, read, scores, select

BASE_SHA256 = "4535f93be3d9153cedfc9e3405c14c825718507e8668f6c7293dcaf20d28f320"
WIDTHS = {1: 32, 3: 64, 5: 128, 7: 256}


def checked_scores(mode, path):
    template = read(mode)
    if path is None:
        return template
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(template):
        raise ValueError("Expected 60 score rows")
    for row, expected in zip(rows, template):
        if row.get("images") != "256" or row.get("calibration") != mode:
            raise ValueError("Use a full primary draw for the requested calibration")
        if any(row.get(k) != expected[k] for k in ("layer", "width", "start", "cost")):
            raise ValueError("Unexpected group layout")
        for key in ("global", "small", "medium", "large"):
            v = float(row[key])
            if not math.isfinite(v) or v < 0:
                raise ValueError("Invalid score")
    return rows


def plan(mode, method, cap, score_file=None):
    if mode not in ("direct", "letterbox") or cap not in range(1, 7):
        raise ValueError("Unsupported calibration mode or cap")
    rows = checked_scores(mode, score_file)
    ids, remaining = select(rows, scores(rows)[method], cap)
    if remaining != PARAMS[cap - 1]:
        raise ValueError("Parameter budget differs from Table III")
    if cap in (1, 2, 4):
        archived = [r["groups"].split() for r in read("expected")
                    if (r["mode"], r["rule"], r["cap"]) == (mode, method, str(cap))]
        if archived != [ids]:
            raise ValueError("Selection differs from the archived plan")
    return ids, remaining


def channels(groups):
    removed = {}
    for token in groups:
        layer, start = map(int, token.split("."))
        if layer not in WIDTHS or start % 8 or not 0 <= start < WIDTHS[layer]:
            raise ValueError(f"Invalid group {token}")
        ids = removed.setdefault(layer, [])
        if start in ids or len(ids) + 8 > WIDTHS[layer] // 2:
            raise ValueError(f"Duplicate or oversized selection at {token}")
        ids.extend(range(start, start + 8))
    if not removed:
        raise ValueError("Empty selection")
    return {i: sorted(ids) for i, ids in removed.items()}


def count(model):
    return sum(p.numel() for p in model.parameters())


def prune(base, removed):
    """Slice a CPU model once per edge, preserving the original channel indices."""
    import torch
    from torch import nn

    if count(base) != BASE or base.model[-1].nc != 10:
        raise ValueError("Expected the unfused ten-class YOLO11n baseline")
    model = deepcopy(base).eval()
    for i, dropped in removed.items():
        producer, consumer = model.model[i:i+2]
        if (type(producer).__name__ != "Conv" or type(consumer).__name__ != "C3k2"
                or consumer.f != -1 or i in model.save):
            raise ValueError(f"Unsupported graph at layer {i}")
        a, bn, b = producer.conv, producer.bn, consumer.cv1.conv
        if (a.groups != 1 or b.groups != 1 or a.bias is not None
                or not a.out_channels == bn.num_features == b.in_channels == WIDTHS[i]):
            raise ValueError(f"Unsupported convolution at layer {i}")
        keep = torch.tensor(sorted(set(range(WIDTHS[i])) - set(dropped)))
        # Preserve module settings and untouched buffers, including num_batches_tracked.
        for module, key, axis in [(a, "weight", 0), (bn, "weight", 0),
                                  (bn, "bias", 0), (b, "weight", 1)]:
            p = getattr(module, key)
            values = p.detach().index_select(axis, keep)
            setattr(module, key, nn.Parameter(values, requires_grad=p.requires_grad))
        bn.running_mean = bn.running_mean[keep]
        bn.running_var = bn.running_var[keep]
        a.out_channels = bn.num_features = b.in_channels = len(keep)
    return model


def verify(base, model, removed, expected):
    import torch

    if count(model) != expected:
        raise ValueError("Unexpected parameter count after slicing")
    sample = torch.rand((1, 3, 640, 640), generator=torch.Generator().manual_seed(42))

    def mask(indices):
        def hook(module, inputs, output):
            result = output.clone()
            result[:, indices] = 0
            return result
        return hook

    handles = []
    try:
        for i, indices in removed.items():
            handles.append(base.model[i].register_forward_hook(mask(indices)))
        with torch.no_grad():
            reference = base(sample)[0]
            actual = model(sample)[0]
            if tuple(actual.shape) != (1, 14, 8400) or not torch.isfinite(actual).all():
                raise ValueError("Invalid detector output")
            torch.testing.assert_close(actual, reference, rtol=1e-4, atol=0.02)
    finally:
        for handle in handles:
            handle.remove()
    return sample, actual, (actual - reference).abs().max().item()


def fingerprint(model):
    """Hash sorted tensor names, types, shapes and contiguous CPU bytes."""
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(f"{key}|{array.dtype}|{array.shape}\n".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def build(base, mode, method, cap, output, source, score_file=None):
    import torch
    from ultralytics import YOLO

    if output.suffix != ".pt" or output.exists():
        raise ValueError("Choose a new .pt output path")
    groups, expected = plan(mode, method, cap, score_file)
    removed = channels(groups)
    model = prune(base, removed)
    sample, actual, error = verify(base, model, removed, expected)
    state_sha = fingerprint(model)
    archived = False
    if source == BASE_SHA256 and cap in (1, 2, 4):
        manifest = Path(__file__).resolve().parent / "data" / "states.json"
        reference = json.loads(manifest.read_text(encoding="utf-8"))
        if state_sha != reference[f"{mode}/{cap}/{method}"]:
            raise ValueError("Model tensors differ from the archived checkpoint")
        archived = True
    report = dict(state_sha256=state_sha, archive_verified=archived, source=source, calibration=mode, method=method, cap_pct=cap,
                  groups=groups, parameters=expected, masked_max_abs=error)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        path = Path(folder) / "candidate.pt"
        torch.save(dict(model=model, epoch=-1, train_args={"task": "detect"},
                        pruning=report), path)
        loaded = YOLO(str(path)).model.cpu().float().eval()
        if fingerprint(loaded) != state_sha:
            raise ValueError("Model state changed during serialization")
        with torch.no_grad():
            torch.testing.assert_close(loaded(sample)[0], actual, rtol=0, atol=0)
        # Exclusive creation also prevents overwriting an existing run during a race.
        with output.open("xb") as f:
            f.write(path.read_bytes())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--weights", type=Path, help="Original study best.pt (SHA-256 checked)")
    inputs.add_argument("--demo", action="store_true", help="Random ten-class model, no AP claims")
    parser.add_argument("--calibration", choices=["direct", "letterbox"], default="direct")
    parser.add_argument("--method", choices=["global", "mean", "scale_max"], default="scale_max")
    parser.add_argument("--cap", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--scores", type=Path, help="Use a full CSV generated by score.py")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.weights and (not args.weights.is_file() or args.weights.suffix != ".pt"
                         or hashlib.sha256(args.weights.read_bytes()).hexdigest() != BASE_SHA256):
        parser.error("Expected the original VisDrone best.pt. Use --demo for a smoke test.")
    import torch
    import ultralytics
    from ultralytics.nn.tasks import DetectionModel

    if ultralytics.__version__ != "8.3.163":
        parser.error("Use ultralytics==8.3.163 for this graph")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    if args.demo:
        base = DetectionModel("yolo11n.yaml", nc=10, verbose=False)
        source = "random-demo"
    else:
        base = ultralytics.YOLO(str(args.weights.resolve())).model
        source = BASE_SHA256
    report = build(base.cpu().float().eval(), args.calibration, args.method,
                   args.cap, args.output, source, args.scores)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
