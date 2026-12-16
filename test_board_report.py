"""Recalculate the downloaded Jetson tables directly from the window records."""
import csv
import json
import math
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "data/jetson-rerun"
IDS = "base d1g d1m d1x l1m d4g d4m l4g l4m".split()


def read(name):
    with (REPORT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class JetsonReport(unittest.TestCase):
    def test_telemetry_exports(self):
        import telemetry
        points = [(row, []) for row in telemetry.joined()]
        with TemporaryDirectory() as tmp, patch.object(telemetry, "extraction", return_value=points), \
                patch("builtins.print"):
            csv_path = Path(tmp)/"load.csv"
            dashboard = Path(tmp)/"dashboard.html"
            with patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened:
                telemetry.main([tmp])
                for call in opened.call_args_list:
                    mode = call.args[1] if len(call.args) > 1 else call.kwargs.get("mode", "r")
                    self.assertEqual(mode, "r")
            options = [tmp, "--output", str(csv_path), "--dashboard", str(dashboard)]
            telemetry.main(options)
            self.assertEqual(csv_path.read_text(), (REPORT/"load.csv").read_text())
            self.assertNotIn("__WINDOWS__", dashboard.read_text(encoding="utf-8"))
            for flag, path in [("--output", csv_path), ("--dashboard", dashboard)]:
                path.write_bytes(b"preserve")
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    telemetry.main([tmp, flag, str(path)])
                self.assertEqual(path.read_bytes(), b"preserve")

    def test_mismatched_load_blocks_export(self):
        import telemetry
        points = [(row, []) for row in telemetry.joined()]
        points[0][0]["gpu_load"] = "0.000000"
        with TemporaryDirectory() as tmp, patch.object(telemetry, "extraction", return_value=points):
            out = Path(tmp)/"new.csv"
            with self.assertRaisesRegex(ValueError, "GPU load mismatch"):
                telemetry.main([tmp, "--output", str(out)])
            self.assertFalse(out.exists())

    def test_telemetry_order(self):
        from telemetry import joined
        rows = joined()
        self.assertEqual(len(rows), 198)
        self.assertEqual(sum(int(r["samples"]) for r in rows), 12721)
        loads = [float(r["gpu_load"]) for r in rows]
        self.assertEqual((round(min(loads), 2), round(max(loads), 2)), (95.51, 97.83))
        for name in ("telemetry.gif", "telemetry-zh.gif"):
            with (ROOT / "assets" / name).open("rb") as stream:
                self.assertEqual(stream.read(6), b"GIF89a")

    def test_recalculate(self):
        rows = read("windows.csv")
        windows = {(r["model"], int(r["cycle"]), int(r["run"])): r for r in rows}
        self.assertEqual(len(rows), len(windows))
        self.assertEqual(set(windows), {(m, c, i) for m in IDS for c in range(1, 6)
                                        for i in range(1, 11 if c == 1 else 4)})
        for row in rows:
            self.assertTrue(0 < float(row["p50_ms"]) <= float(row["p95_ms"]))
            self.assertGreater(int(row["samples"]), 0)
            for k in ("gpu_mhz", "gpu_c", "vdd_in_mw"):
                self.assertTrue(0 < float(row[k]) < math.inf)
        residuals = {key: [] for key in ("p50_ms", "gpu_mhz", "gpu_c", "vdd_in_mw")}
        table = {r["model"]: r for r in read("summary.csv")}
        paired = {(r["model"], int(r["cycle"])): r for r in read("cycles.csv")}
        self.assertEqual(len(read("cycles.csv")), 45)
        self.assertEqual(len(read("summary.csv")), 9)
        base = []
        for m in IDS:
            times, tails, changes = [], [], []
            for c in range(1, 6):
                group = [windows[m, c, i] for i in range(1, 11 if c == 1 else 4)]
                for k in residuals:
                    values = [float(r[k]) for r in group]
                    avg = fmean(values)
                    residuals[k].extend(x - avg for x in values)
                if c == 1:
                    within = stdev(float(r["p50_ms"]) for r in group)
                times.append(fmean(float(r["p50_ms"]) for r in group[:3]))
                tails.append(fmean(float(r["p95_ms"]) for r in group[:3]))
                if m == "base":
                    base.append(times[-1])
                changes.append(100 * (times[-1] - base[c-1]) / base[c-1])
                row = paired[m, c]
                for k, x in zip(("p50_ms", "p95_ms", "delta_pct"), (times[-1], tails[-1], changes[-1])):
                    self.assertAlmostEqual(float(row[k]), x, places=10)
                self.assertEqual(row["hit"], str(changes[-1] <= -1))
            expected = dict(p50_ms=fmean(times), p95_ms=fmean(tails), sd_w=within,
                            sd_b=stdev(times), delta_pct=fmean(changes))
            for k, x in expected.items():
                self.assertAlmostEqual(float(table[m][k]), x, places=10)
            hits = sum(x <= -1 for x in changes)
            self.assertEqual(table[m]["hits"], "--" if m == "base" else f"{hits}/5")
        corr = json.loads((REPORT / "correlations.json").read_text())
        p = residuals.pop("p50_ms")
        for k, v in residuals.items():
            r = sum(a*b for a, b in zip(p, v)) / math.sqrt(sum(a*a for a in p)*sum(b*b for b in v))
            self.assertAlmostEqual(corr[k], r, places=10)
