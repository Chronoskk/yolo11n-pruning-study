"""Run three frozen ONNX exports on scenes selected by annotation density."""
import argparse
import json
from pathlib import Path
from jetson.protocol import digest
from prepare import image_path, load

MODELS = ("base", "d4g", "d4m")
SCENES = ("car", "pedestrian", "small")


def select_scenes(manifest):
    counts = {key: [] for key in SCENES}
    for name in manifest["dev"]:
        w, h, boxes = manifest["records"][name]
        unique = set(map(tuple, boxes))
        for key, cls in (("car", 3), ("pedestrian", 0)):
            counts[key].append((sum(row[0] == cls for row in unique), name))
        counts["small"].append((sum(w*h*r[3]*r[4] < 1024 for r in unique), name))
    return [sorted(counts[k])[720] for k in SCENES]


def iou(a, b):
    x, y, w, h = a
    u, v, p, q = b
    inter = max(0, min(x+w, u+p)-max(x, u))*max(0, min(y+h, v+q)-max(y, v))
    union = w*h + p*q - inter
    return inter / union if union else 0


def match(gt, predictions):
    free = set(range(len(gt)))
    results = []
    for pred in sorted(predictions, key=lambda r: -r["score"]):
        if pred["score"] < 0.25:
            continue
        best, idx = max(((iou(gt[i]["bbox"], pred["bbox"]), -i) for i in free
                         if gt[i]["category_id"] == pred["category_id"]), default=(0, 0))
        matched = -idx if best >= 0.5 else None
        if matched is not None:
            free.remove(matched)
        results.append(dict(pred, target=matched))
    return dict(predictions=results, missed=sorted(free))


def infer(raw, manifest, bundle):
    from evaluate import Image, LetterBox, detections, ground_truth, np, ort, torch
    torch.set_num_threads(4)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    refs = json.loads((bundle/"plan.json").read_text())["sha256"]
    chosen = select_scenes(manifest)
    truth = ground_truth(manifest, [n for _, n in chosen])
    results = []
    inputs = []
    for i, (key, (count, name)) in enumerate(zip(SCENES, chosen), 1):
        row = truth.imgs[i]
        w, h = row["width"], row["height"]
        dw, dh = [round(d*(640/max(w,h))) for d in (w,h)]
        with Image.open(image_path(raw, name)) as im:
            if im.size != (w, h):
                raise ValueError(name)
            rgb = LetterBox((640, 640))(image=np.array(im.convert("RGB")))
        x = np.ascontiguousarray(rgb.transpose(2,0,1)[None], dtype=np.float32)/np.float32(255)
        inputs.append((x, dict(row, gain=[dw/w,dh/h], pad=[(640-dw)//2,(640-dh)//2])))
        results.append(dict(row, scene=key, count=count, gt=truth.imgToAnns[i], models={}))
    for model in MODELS:
        path = bundle/(model+".onnx")
        if digest(path) != refs[model]:
            raise ValueError("Model checksum mismatch")
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        for scene, (x, row) in zip(results, inputs):
            raw_pred, = sess.run(None, {sess.get_inputs()[0].name:x})
            if raw_pred.shape != (1,14,8400) or not np.isfinite(raw_pred).all():
                raise ValueError("Unexpected model output")
            result = match(scene["gt"], detections(raw_pred, row))
            scene["models"][model] = result
            print(scene["scene"], model, "GT", len(scene["gt"]), "pred", len(result["predictions"]),
                  "matched", len(scene["gt"])-len(result["missed"]))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "manifest", "bundle", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    args = p.parse_args()
    records = infer(args.raw, load(args.manifest), args.bundle)
    args.output.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
