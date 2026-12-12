"""Plan checks run offline. Install requirements-prune.txt for the model test."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from prune import build, channels, count, plan
from replay import BASE, DATA, PARAMS


class PlanTests(unittest.TestCase):
    def test_all_plans(self):
        states = json.loads((DATA / "states.json").read_text(encoding="utf-8"))
        by_set = {}
        for mode in ("direct", "letterbox"):
            for cap in range(1, 7):
                for method in ("global", "mean", "scale_max"):
                    ids, expected = plan(mode, method, cap)
                    self.assertEqual(expected, PARAMS[cap-1])
                    self.assertEqual(sum(map(len, channels(ids).values())), len(ids)*8)
                    key = f"{mode}/{cap}/{method}"
                    if cap in (1, 2, 4):
                        sha = states.pop(key)
                        self.assertRegex(sha, "^[a-f0-9]{64}$")
                        self.assertEqual(by_set.setdefault(frozenset(ids), sha), sha)
        self.assertFalse(states)

    def test_bounds(self):
        for invalid in [[], ["7.0", "7.0"], ["2.0"], ["7.1"], ["7.256"],
                        ["7.-8"], ["1.0", "1.8", "1.16"]]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                channels(invalid)
        for cap in (0, 7):
            with self.assertRaises(ValueError):
                plan("direct", "global", cap)


@unittest.skipUnless(importlib.util.find_spec("ultralytics"), "optional pruning environment")
class ModelTests(unittest.TestCase):
    def test_demo_round_trip(self):
        import torch
        from ultralytics.nn.tasks import DetectionModel
        torch.set_num_threads(4)
        torch.manual_seed(42)
        base = DetectionModel("yolo11n.yaml", nc=10, verbose=False).eval()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.pt"
            report = build(base, "direct", "scale_max", 4, path, "random-demo")
            self.assertEqual(report["parameters"], 2490270)
            self.assertFalse(report["archive_verified"])
            self.assertEqual(count(base), BASE)
            self.assertTrue(path.is_file())
            with self.assertRaises(ValueError):
                build(base, "direct", "scale_max", 4, path, "random-demo")
