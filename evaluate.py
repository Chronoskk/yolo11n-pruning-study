"""Development-only ONNX evaluation for the 801-image study split."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import numpy as np
import onnxruntime as ort
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

from prepare import image_path, load

NAMES = "pedestrian people bicycle car van truck tricycle awning-tricycle bus motor".split()


def ground_truth(manifest, names):
    gt = COCO()
    images, annotations = [], []
    for i, name in enumerate(names, 1):
        width, height, boxes = manifest["records"][name]
        images.append(dict(id=i, file_name=name, width=width, height=height))
        rows = np.unique(np.asarray(boxes, dtype=np.float32).reshape(-1, 5), axis=0)
        for cls, cx, cy, bw, bh in rows:
            w, h = float(bw)*width, float(bh)*height
            x, y = float(cx)*width-w/2, float(cy)*height-h/2
            annotations.append(dict(id=len(annotations)+1, image_id=i, category_id=int(cls)+1,
                                    bbox=[x, y, w, h], area=w*h, iscrowd=0))
    if len(names) == 801 and len(annotations) != 47377:
        raise ValueError("Expected 47,377 deduplicated development boxes")
    gt.dataset = dict(info={}, images=images, annotations=annotations,
                      categories=[dict(id=i, name=n) for i, n in enumerate(NAMES, 1)])
    gt.createIndex()
    return gt


def detections(raw,row):
    a = torch.from_numpy(raw.copy()).reshape(14,8400).T
    scores, labels = a[:,4:].max(1)
    mask = scores > 0.001
    xy,wh = a[mask,:2], a[mask,2:4]
    boxes = torch.cat((xy-wh/2,xy+wh/2),1)
    scores, labels = scores[mask],labels[mask]
    keep = batched_nms(boxes,scores,labels,0.7)[:300]
    boxes = boxes[keep]
    for axis,dim in enumerate(("width","height")):
        coords=boxes[:,axis::2]
        coords.sub_(row["pad"][axis]).div_(row["gain"][axis]).clamp_(0,row[dim])
    boxes[:,2:]-=boxes[:,:2]
    return [dict(image_id=row["id"],category_id=int(c)+1,bbox=box,score=s)
            for box,c,s in zip(boxes.tolist(),labels[keep].tolist(),scores[keep].tolist())]


def evaluate(model, raw, manifest, smoke):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    inp, = session.get_inputs()
    if inp.shape != [1, 3, 640, 640] or inp.type != "tensor(float)":
        raise ValueError("Expected static FP32 NCHW model at 640")
    names = manifest["dev"][:4] if smoke else manifest["dev"]
    gt = ground_truth(manifest, names)
    preds = []
    for i, name in enumerate(names, 1):
        row = gt.imgs[i]
        w, h = row["width"], row["height"]
        dw, dh = [round(d*(640/max(w, h))) for d in (w, h)]
        with Image.open(image_path(raw, name)) as im:
            if im.size != (w, h):
                raise ValueError(f"Image dimensions changed for {name}")
            rgb = LetterBox((640, 640))(image=np.array(im.convert("RGB")))
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)/np.float32(255)
        output, = session.run(None, {inp.name: x})
        if output.shape != (1, 14, 8400) or not np.isfinite(output).all():
            raise ValueError("Invalid pre-NMS output")
        preds.extend(detections(output, dict(row, gain=[dw/w, dh/h], pad=[(640-dw)//2, (640-dh)//2])))
        if i % 100 == 0:
            print(i, "/", len(names), flush=True)
    if not preds:
        raise ValueError("No detections above threshold")
    ev = COCOeval(gt, gt.loadRes(preds), "bbox")
    ev.params.maxDets = [1, 10, 300]
    ev.evaluate()
    ev.accumulate()
    result = {}
    for i, label in enumerate(ev.params.areaRngLbl):
        values = ev.eval["precision"][:, :, :, i, -1]
        valid = values[values > -1]
        result[label] = float(valid.mean()*100) if valid.size else None
    return dict(split="smoke" if smoke else "dev", images=len(names),
                prediction_count=len(preds), AP50_95_pct=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "manifest", "model", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.output.exists() or not args.model.is_file() or args.model.suffix not in (".pt", ".onnx"):
        p.error("Provide a local trusted .pt or .onnx and a new report path")
    manifest = load(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with TemporaryDirectory(dir=args.output.parent) as folder:
        model = args.model
        if model.suffix == ".pt":
            tmp = Path(folder).resolve() / "input.pt"
            shutil.copyfile(model, tmp)
            model = YOLO(str(tmp)).export(format="onnx", opset=17, imgsz=640, batch=1,
                                         device="cpu", half=False, dynamic=False, simplify=False, nms=False)
        result = evaluate(model, args.raw, manifest, args.smoke)
    result["model"] = args.model.name
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(result)


if __name__ == "__main__":
    main()
