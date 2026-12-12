"""Stage YOLO data or explicitly launch a separate baseline training run."""
import argparse
from pathlib import Path
import shutil

from prepare import image_path, load

NAMES = "pedestrian people bicycle car van truck tricycle awning-tricycle bus motor".split()


def stage(data, raw, dest):
    import yaml

    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    for split in ("train", "dev"):
        images, labels = dest / "images" / split, dest / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        with (dest / (split+".txt")).open("x", encoding="utf-8") as listing:
            for name in data[split]:
                shutil.copyfile(image_path(raw, name), images / name)
                boxes = data["records"][name][2]
                lines = [str(cls)+" "+" ".join(f"{v:.8f}" for v in coords)
                         for cls, *coords in boxes]
                (labels / (Path(name).stem+".txt")).write_text(
                    "".join(line+"\n" for line in lines), encoding="utf-8")
                listing.write((images / name).as_posix()+"\n")
    spec = dict(path=dest.as_posix(), train="train.txt", val="dev.txt", names=NAMES)
    path = dest / "visdrone.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("stage")
    for name in ["raw", "manifest", "output"]:
        prepare.add_argument("--"+name, type=Path, required=True)
    run = commands.add_parser("fit")
    for name in ["data", "pretrained", "output"]:
        run.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "stage":
        print(stage(load(args.manifest), args.raw, args.output))
        return
    if not args.data.is_file() or not args.pretrained.is_file() or args.output.exists():
        parser.error("Supply a staged YAML, a trusted local YOLO11n checkpoint and a new output directory")
    import random
    import numpy as np
    import torch
    from ultralytics import YOLO
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    YOLO(str(args.pretrained.resolve())).train(
        data=str(args.data.resolve()), epochs=100, imgsz=640, batch=8, device=0,
        workers=2, seed=42, deterministic=True, amp=True, cache=False,
        pretrained=True, patience=30, project=str(args.output.resolve().parent),
        name=args.output.name, exist_ok=False, plots=True, save=True, save_period=10,
        val=True, verbose=True)


if __name__ == "__main__":
    main()
