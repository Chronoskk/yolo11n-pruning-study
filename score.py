"""Compute per-image Taylor gate scores on the primary draw."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO, __version__
from ultralytics.cfg import get_cfg
from ultralytics.data.augment import LetterBox
from ultralytics.utils.loss import v8DetectionLoss, make_anchors

from prepare import image_path, load
from prune import BASE_SHA256, WIDTHS
from replay import ranks, read, scores, select

SIDE = 640
KEYS = ["global", "small", "medium", "large"]


def batch(path, record, mode, device):
    w, h, boxes = record
    with Image.open(path) as im:
        if im.size != (w, h):
            raise ValueError(f"Image dimensions changed for {path.name}")
        rgb = im.convert("RGB")
        if mode == "direct":
            pixels = np.array(rgb.resize((640, 640), Image.Resampling.BILINEAR))
        else:
            pixels = LetterBox((640, 640))(image=np.array(rgb))
    rows = np.unique(np.asarray(boxes, dtype=np.float64).reshape(-1, 5), axis=0)
    areas = rows[:, 3] * w * rows[:, 4] * h
    if mode == "letterbox":
        for i, dim in enumerate((w, h)):
            size = round(dim*(640/max(w, h)))
            rows[:, i+1] = (rows[:, i+1]*size+(640-size)//2)/640
            rows[:, i+3] *= size/640
    labels = torch.tensor(rows, device=device, dtype=torch.float32)
    data = dict(img=torch.tensor(pixels, device=device).permute(2, 0, 1)[None].float()/255,
                cls=labels[:, :1], bboxes=labels[:, 1:], batch_idx=labels.new_zeros(len(rows)))
    return data, torch.tensor(np.digitize(areas, [1024, 9216]), device=device)


def split_loss(c, features, data, scales):
    dist, logits = torch.cat([f.reshape(1, c.no, -1) for f in features], 2).transpose(1, 2).split([4*c.reg_max, c.nc], 2)
    anchors, stride = make_anchors(features, c.stride, 0.5)
    boxes = c.bbox_decode(anchors, dist)
    targets = torch.cat([data["batch_idx"][:, None], data["cls"], data["bboxes"]], 1)
    cls, gt = c.preprocess(targets, 1, boxes.new_full((4,), SIDE)).split([1, 4], 2)
    _, assigned, scores, fg, idx = c.assigner(logits.detach().sigmoid(), boxes.detach()*stride, anchors*stride,
                                                cls, gt, gt.sum(-1, keepdim=True)>0)
    denom = scores.sum().clamp_min(1)
    bce = c.bce(logits, scores).sum(-1)*c.hyp.cls/denom
    parts = []
    for k in range(3):
        mask = fg & (scales[idx.long()] == k) if len(scales) else fg
        term = bce[mask].sum()
        if mask.any():
            box, dfl = c.bbox_loss(dist, boxes, anchors, assigned/stride, scores, denom, mask)
            term = term + c.hyp.box*box + c.hyp.dfl*dfl
        parts.append(term)
    return [sum(parts) + bce[~fg].sum(), *parts]



def measure(model, manifest, raw, mode, limit, device):
    model.args = get_cfg(overrides=model.args)
    criterion = v8DetectionLoss(model)
    gates, handles = [], []
    total = np.zeros((4, 60))
    try:
        for i, width in WIDTHS.items():
            gate = torch.ones(width//8, device=device, requires_grad=True)
            gates.append(gate)
            handles.append(model.model[i].register_forward_hook(
                lambda m, x, y, g=gate: y*g.repeat_interleave(8)[None, :, None, None]))
        for pos, name in enumerate(manifest["primary"][:limit], 1):
            data, scales = batch(image_path(raw, name), manifest["records"][name], mode, device)
            features = model(data["img"])[1]
            terms = split_loss(criterion, features, data, scales)
            if pos == 1:
                torch.testing.assert_close(terms[0], criterion(features, data)[0].sum(),
                                           rtol=1e-5, atol=1e-5)
            for j, term in enumerate(terms):
                grad = torch.autograd.grad(term, gates, retain_graph=j < 3)
                total[j] += torch.cat(grad).detach().abs().cpu().numpy()
            if pos % 32 == 0:
                print(mode, pos, flush=True)
    finally:
        for handle in handles:
            handle.remove()
    if not np.isfinite(total).all():
        raise ValueError("Nonfinite gradients")
    return total / limit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "raw", "manifest", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--calibration", choices=["direct", "letterbox"], default="direct")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--smoke", action="store_true", help="Use only four images for debugging")
    args = p.parse_args()
    if args.output.exists() or args.output.resolve() == args.weights.resolve():
        p.error("Choose a fresh output path")
    if (__version__ != "8.3.163" or args.weights.suffix != ".pt" or
            hashlib.sha256(args.weights.read_bytes()).hexdigest() != BASE_SHA256):
        p.error("Expected the study checkpoint and ultralytics 8.3.163")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    manifest = load(args.manifest)
    mode = args.calibration
    model = YOLO(str(args.weights.resolve())).model.float().eval().to(args.device)
    n = 4 if args.smoke else 256
    values = measure(model, manifest, args.raw, mode, n, args.device)
    rows = read(mode)
    original = scores(rows)
    delta = np.abs(values - np.array([[float(r[k]) for r in rows] for k in KEYS]))
    for row, vector in zip(rows, values.T):
        row.update(zip(KEYS, map(float, vector)))
    bins = [ranks(list(v)) for v in values[1:]]
    for row, triple in zip(rows, zip(*bins)):
        row["scale_max"] = max(triple)/60
        row["images"] = n
        row["calibration"] = mode
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.smoke:
        print("Smoke only. No study comparison.")
        return
    fresh = scores(rows)
    matched = sum(select(rows, fresh[k], cap) == select(rows, original[k], cap)
                  for k in original for cap in range(1, 7))
    print(mode, "max absolute score delta", float(delta.max()), "matched plans", matched, "/18")
    if matched != 18:
        raise ValueError("Selections differ from the archived scores")


if __name__ == "__main__":
    main()
