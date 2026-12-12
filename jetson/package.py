"""Build a standalone timing bundle on the desktop."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .protocol import PANEL, digest, plan, write
from prune import BASE_SHA256, build


def export(src, dst):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    file = YOLO(str(src)).export(format="onnx", opset=17, imgsz=640, batch=1,
                                 device="cpu", half=False, dynamic=False, simplify=False, nms=False)
    onnx.checker.check_model(str(file))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(file), options, providers=["CPUExecutionProvider"])
    inp, = sess.get_inputs()
    sample = torch.rand((1, 3, 640, 640), generator=torch.Generator().manual_seed(42))
    with torch.no_grad():
        reference = YOLO(str(src)).model.cpu().float().eval()(sample)[0].numpy()
    actual, = sess.run(None, {inp.name: sample.numpy()})
    if actual.shape != (1, 14, 8400) or not np.isfinite(actual).all():
        raise ValueError("Unexpected detector output")
    np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=0.02)
    shutil.move(str(file), dst)
    return float(np.abs(actual-reference).max())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if digest(args.weights) != BASE_SHA256:
        p.error("Expected the original study checkpoint")
    import torch
    from ultralytics import YOLO, __version__

    if __version__ != "8.3.163":
        p.error("Use ultralytics 8.3.163")
    torch.set_num_threads(4)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    checks = {}
    with TemporaryDirectory(dir=out) as tmp:
        src = Path(tmp)/"base.pt"
        shutil.copyfile(args.weights, src)
        base = YOLO(str(src)).model.cpu().float().eval()
        for name, spec in PANEL.items():
            pt = Path(tmp)/(name+".pt")
            if spec:
                build(base, *spec, pt, BASE_SHA256)
            checks[name] = export(pt, out/(name+".onnx"))
    config = plan(out)
    if len(set(config["sha256"].values())) != len(PANEL):
        raise ValueError("Duplicate exports")
    write(out/"export_errors.json", checks)
    for script in ("protocol.py", "run.py", "analyze.py"):
        shutil.copyfile(Path(__file__).with_name(script), out/script)
    write(out/"plan.json", config)
    print(out, checks)


if __name__ == "__main__":
    main()
