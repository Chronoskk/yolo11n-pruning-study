"""Protocol tests, including fast offline guards and optional model checks."""
import csv
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from prepare import choose, convert, features, prefix, split
from prune import plan
from replay import read


class ProtocolTests(unittest.TestCase):
    def test_annotation_rules(self):
        lines = ["-10,0,30,20,1,10,0,0,", "0,0,8,8,0,1,0,0",
                 "0,0,9,9,1,11,0,0", "101,0,1,2,1,2,0,0", "0,0,0,1,1,1,0,0"]
        self.assertEqual(convert(lines, 100, 100), [[9, .1, .1, .2, .2]])

    def test_area_boundaries(self):
        boxes = [[3, 0, 0, x, x] for x in (.125, .25, .75)]
        self.assertEqual(features((128, 128, boxes)), {(3, 0): 1, (3, 1): 1, (3, 2): 1})

    def test_prefix_split_and_calibration(self):
        names = [f"{i}_{j}.jpg" for i in range(10) for j in range(3)]
        train, dev = split(names)
        self.assertEqual(len(dev), 3)
        self.assertTrue(set(map(prefix, train)).isdisjoint(map(prefix, dev)))
        cells = {n: {(0, 1): 2} for n in train}
        draw = choose(train, cells, 42, 5)
        self.assertEqual(draw, choose(train, cells, 42, 5))
        self.assertEqual(len(set(draw)), 5)
        self.assertTrue(set(draw).isdisjoint(dev))

    def test_imported_scores(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "scores.csv"
            for size in (4, 256):
                rows = [dict(r, calibration="direct", images=size) for r in read("direct")]
                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaises(ValueError):
                    plan("letterbox", "mean", 4, path)
                if size == 4:
                    with self.assertRaises(ValueError):
                        plan("direct", "mean", 4, path)
                else:
                    self.assertEqual(plan("direct", "mean", 4, path), plan("direct", "mean", 4))


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in
                         ("ultralytics", "onnxruntime", "pycocotools")), "optional study environment")
class StudyTests(unittest.TestCase):
    def test_stage_and_ground_truth(self):
        from evaluate import ground_truth
        from train import stage
        from PIL import Image
        with TemporaryDirectory() as folder:
            raw = Path(folder)
            images = raw / "VisDrone2019-DET-train/images"
            images.mkdir(parents=True)
            record = [100, 200, [[0, .5, .5, .5, .5]]*2]
            data = dict(train=["a.jpg"], dev=["b.jpg"], records={})
            for name in ("a.jpg", "b.jpg"):
                Image.new("RGB", (100, 200)).save(images / name)
                data["records"][name] = record
            spec = stage(data, raw, raw / "dest")
            self.assertIn("val: dev.txt", spec.read_text())
            self.assertEqual(len((spec.parent/"labels/train/a.txt").read_text().splitlines()), 2)
            gt = ground_truth(data, data["dev"])
            self.assertEqual(len(gt.anns), 1)
            self.assertEqual(gt.anns[1]["bbox"], [25, 50, 50, 100])

    def test_nms_and_padding(self):
        from evaluate import detections
        import numpy as np
        raw = np.zeros((1, 14, 8400), dtype=np.float32)
        raw[0, :4, :3] = [[320], [320], [320], [160]]
        raw[0, 4, :2] = [.9, .8]
        raw[0, 5, 2] = .7
        row = dict(id=1, width=1280, height=640, pad=[0, 160], gain=[.5, .5])
        predictions = detections(raw, row)
        self.assertEqual([r["category_id"] for r in predictions], [1, 2])
        self.assertEqual(predictions[0]["bbox"], [320, 160, 640, 320])
