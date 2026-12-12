"""Offline protocol tests. All five-cycle test timings are synthetic."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from jetson import analyze, pilot, protocol
from jetson.run import verify
from replay import DATA


class TimingTests(unittest.TestCase):
    def test_panel(self):
        states = json.loads((DATA/"states.json").read_text())
        expected = {v for k, v in states.items() if k.split("/")[1] in {"1", "4"}}
        selected = {states[f"{mode}/{cap}/{rule}"] for mode, rule, cap in
                    filter(None, protocol.PANEL.values())}
        self.assertEqual(expected, selected)
        self.assertEqual(len(selected), 8)

    def test_pilot(self):
        with (DATA/"pilot_timing.csv").open(newline="") as f:
            results = list(pilot.summarize(list(csv.DictReader(f))))
        # Original pilot analysis, separate from paper Table VIII.
        reference = [(6.9768866667, 6.9913733333), (7.0644533333, 7.07715),
                     (7.0823566667, 7.0957033333), (6.9417333333, 6.95508),
                     (7.06315, 7.0787766667), (7.0026, 7.0244133333)]
        self.assertEqual(len(results), 6)
        for row, pair in zip(results, reference):
            self.assertAlmostEqual(row[2], pair[0])
            self.assertAlmostEqual(row[3], pair[1])
        self.assertEqual(sum(r[4] <= -1 for r in results), 1)

    def test_logs(self):
        log = ("TensorRT version: 10.7.0\nGPU Compute Time: min = 6 ms, median = 7.01 ms, "
               "percentile(90%) = 7.02 ms, percentile(95%) = 7.03 ms\n"
               "&&&& PASSED TensorRT.trtexec " + " ".join(protocol.TIMING))
        self.assertEqual(analyze.parse(log), (7.01, 7.03))
        for invalid in (log+log, log.replace("PASSED", "FAILED"), log.replace("7.03", "6.1"),
                        log.replace("3000", "2000"), log.replace("10.7.0", "10.6.0")):
            with self.assertRaises(ValueError):
                analyze.parse(invalid)
        sample = "GR3D_FREQ 4%@[305] gpu@46.625C VDD_IN 5982mW/5982mW"
        self.assertEqual(analyze.sensors(sample)["gpu_mhz"], 305)
        with self.assertRaises(ValueError):
            analyze.sensors("missing")

    def test_paired_aggregation(self):
        jobs = list(protocol.schedule())
        self.assertEqual(len(jobs), 243)
        rows = []
        for c, r, m in jobs:
            if not r:
                continue
            t = 100 if m == "base" else 99
            if r > 3:
                t += 20
            if m == "d1m" and c == 5:
                t += 1
            rows.append(dict(cycle=c, run=r, model=m, p50_ms=t, p95_ms=t+1,
                             gpu_mhz=500, gpu_c=t, vdd_in_mw=1000))
        self.assertEqual(len(rows), 198)
        summary, details = analyze.summarize(rows)
        self.assertEqual(len(details), 45)
        self.assertEqual(summary[1]["hits"], "5/5")
        self.assertEqual(summary[2]["hits"], "4/5")
        self.assertEqual(summary[1]["p95_ms"], 100)
        self.assertGreater(summary[1]["sd_w"], 0)
        self.assertEqual(summary[1]["sd_b"], 0)
        self.assertAlmostEqual(summary[2]["delta_pct"], -.8)
        corr = analyze.centered_correlations(rows)
        self.assertAlmostEqual(corr["gpu_c"], 1)
        self.assertIsNone(corr["gpu_mhz"])
        for bad in (rows[1:], rows+[rows[0]]):
            with self.assertRaises(ValueError):
                analyze.summarize(bad)

    def test_tampered_bundle(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            for m in protocol.PANEL:
                (root/(m+".onnx")).write_bytes(m.encode())
            protocol.write(root/"plan.json", protocol.plan(root))
            verify(root)
            (root/"base.onnx").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify(root)

    def test_simulated_end_to_end(self):
        """Exercise the runner and analysis together without claiming device results."""
        from unittest.mock import patch
        from jetson import run

        def simulate(cmd, log, stats):
            text = "TensorRT version: 10.7.0\n"
            if stats is None:
                Path(cmd[2].split("=", 1)[1]).write_bytes(b"mock engine")
            else:
                stats.write_text("GR3D_FREQ 4%@[305] gpu@46.625C VDD_IN 5982mW/5982mW")
                text += "GPU Compute Time: min = 6 ms, median = 7 ms, percentile(95%) = 8 ms\n"
            log.write_text(text + "&&&& PASSED TensorRT.trtexec " + " ".join(cmd).replace(chr(92), "/"))

        with TemporaryDirectory() as d:
            bundle = Path(d)
            folder = bundle/"new"
            for name in protocol.PANEL:
                (bundle/(name+".onnx")).write_bytes(name.encode())
            protocol.write(bundle/"plan.json", protocol.plan(bundle))
            with patch.object(run, "preflight", return_value="Orin Nano"), \
                    patch.object(run, "capture", side_effect=simulate), \
                    patch.object(run, "snapshot", return_value={}), patch("builtins.print"):
                run.execute(bundle, bundle/"trial", Path("trtexec"), smoke=True)
                self.assertTrue((bundle/"trial/smoke.json").is_file())
                self.assertFalse((bundle/"trial/complete.json").exists())
                run.execute(bundle, folder, Path("trtexec"))
            rows = analyze.collect(folder)
            self.assertEqual(len(rows), 198)
            self.assertTrue(all(r["hits"] == "0/5" for r in analyze.summarize(rows)[0][1:]))
            (folder/"cycle1/1-base.log").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                analyze.collect(folder)
