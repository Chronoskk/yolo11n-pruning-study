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
    def test_late_samples_excluded(self):
        from jetson import run
        from unittest.mock import patch
        import subprocess
        with TemporaryDirectory() as tmp, patch.object(run.subprocess, "Popen") as launch, \
                patch.object(run.subprocess, "run"), patch.object(run, "parse"):
            stats = Path(tmp)/"window.stats"
            row = b"GR3D_FREQ 0%@[305] gpu@46C VDD_IN 6071mW\n"
            def monitor_start(command, stdout, stderr):
                self.assertIn("50", command)
                stdout.buffer.write(row)
                stdout.flush()
                child = launch.return_value
                child.poll.return_value = None
                def finish(timeout):
                    if timeout == 5:
                        raise subprocess.TimeoutExpired("sudo", 5)
                    stdout.buffer.write(row)
                    stdout.flush()
                child.wait.side_effect = finish
                return child
            launch.side_effect = monitor_start
            run.capture(["trtexec"], Path(tmp)/"log", stats, run.monitor_commands(True)[1])
            self.assertEqual(stats.read_bytes(), row)

    def test_build_refresh(self):
        from jetson import run
        from unittest.mock import patch
        import subprocess
        with patch.object(run.subprocess, "Popen") as launch, patch.object(run, "refresh") as renew:
            job = launch.return_value.__enter__.return_value
            job.wait.side_effect = [subprocess.TimeoutExpired("trtexec", 60), 0]
            run.build_engine(["trtexec"], None, True)
            renew.assert_called_once_with()
            job.kill.assert_not_called()
            job.wait.side_effect = [subprocess.TimeoutExpired("trtexec", 60)]
            renew.side_effect = subprocess.CalledProcessError(1, "sudo")
            with self.assertRaises(subprocess.CalledProcessError):
                run.build_engine(["trtexec"], None, True)
            job.kill.assert_called_once_with()

    def test_board_monitor(self):
        from jetson import run
        from unittest.mock import patch
        from subprocess import CompletedProcess
        clock, monitor = run.monitor_commands(True)
        self.assertEqual(clock, ["/usr/bin/sudo", "-n", "/usr/bin/jetson_clocks", "--show"])
        self.assertEqual(monitor, ["/usr/bin/sudo", "-n", "/usr/bin/tegrastats", "--interval", "500"])
        text = "GR3D_FREQ 0%@[305] NVDEC off gpu@45.937C tj@46.906C VDD_IN 6071mW/6071mW"
        self.assertEqual(analyze.sensors(text), dict(samples=1, gpu_mhz=305, gpu_c=45.937, vdd_in_mw=6071))
        with patch.object(run.subprocess, "run") as call, patch("builtins.print"):
            call.return_value = CompletedProcess([], 124, text, "")
            run.probe(monitor)
            self.assertEqual(call.call_args.args[0], [
                "/usr/bin/sudo", "-n", "/usr/bin/timeout", "-k", "2", "4",
                "/usr/bin/tegrastats", "--interval", "500"])
            self.assertEqual(run.bounded_monitor(["tegrastats"], 90),
                             ["/usr/bin/timeout", "-k", "2", "90", "tegrastats"])
            call.return_value = CompletedProcess([], 124, text.replace("@[305]", ""), "")
            with self.assertRaises(ValueError):
                run.probe(monitor)
            call.return_value = CompletedProcess([], 1, "", "sudo denied")
            with self.assertRaises(RuntimeError):
                run.probe(monitor)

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

        def simulate(cmd, log, stats, monitor_cmd, renew):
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
            manifest = folder/"complete.json"
            original = manifest.read_bytes()
            for name in ["before.json", "after.json", *(f"cycle{i}/state.json" for i in range(1, 6))]:
                with self.subTest(omitted=name):
                    record = json.loads(original)
                    del record["files"][name]
                    manifest.write_text(json.dumps(record), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, name):
                        analyze.collect(folder)
            manifest.write_bytes(original)
            state = folder/"cycle1/state.json"
            saved = state.read_bytes()
            state.unlink()
            with self.assertRaisesRegex(ValueError, "cycle1/state.json"):
                analyze.collect(folder)
            state.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "cycle1/state.json"):
                analyze.collect(folder)
            state.write_bytes(saved)
            (folder/"cycle1/1-base.log").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                analyze.collect(folder)
