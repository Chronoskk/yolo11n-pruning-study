"""Validate a timing bundle. Only --execute starts builds on a Jetson."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time

if __package__:
    from .analyze import parse, passed, sensors
    from .protocol import BUILD, TIMING, digest, plan, schedule, write
else:
    from analyze import parse, passed, sensors
    from protocol import BUILD, TIMING, digest, plan, schedule, write


def verify(folder):
    if json.loads((folder/"plan.json").read_text(encoding="utf-8")) != plan(folder):
        raise ValueError("Model checksum or benchmark plan mismatch")


def snapshot():
    power = subprocess.check_output(["nvpmodel", "-q"], text=True, timeout=20)
    if "MAXN_SUPER" not in power or "2" not in power.split():
        raise RuntimeError("Expected MAXN_SUPER. No device settings were changed.")
    clocks = subprocess.check_output(["jetson_clocks", "--show"], text=True, timeout=20)
    return dict(power=power, clocks=clocks)


def capture(cmd, log, stats=None):
    with log.open("x", encoding="utf-8") as out:
        if stats is None:
            subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True)
        else:
            with stats.open("x", encoding="utf-8") as f:
                monitor = subprocess.Popen(["tegrastats", "--interval", "500"],
                                           stdout=f, stderr=subprocess.STDOUT)
                try:
                    subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True)
                    if monitor.poll() is not None:
                        raise RuntimeError("Telemetry ended before trtexec")
                finally:
                    if monitor.poll() is None:
                        monitor.terminate()
                    try:
                        monitor.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        monitor.kill()
                        monitor.wait()
            sensors(stats.read_text(encoding="utf-8"))
    text = log.read_text(encoding="utf-8")
    if stats is None:
        passed(text, BUILD)
    else:
        parse(text)


def preflight(trt):
    if platform.machine() != "aarch64" or not trt.is_file() or not shutil.which("tegrastats"):
        raise RuntimeError("Run on Jetson with trtexec and tegrastats installed")
    board = Path("/proc/device-tree/model").read_text().strip("\x00")
    if "Orin Nano" not in board:
        raise RuntimeError(f"Unexpected hardware: {board}")
    return board


def execute(bundle, out, trt, smoke=False):
    board = preflight(trt)
    before = snapshot()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(bundle/"plan.json", out/"plan.json")
    write(out/"before.json", dict(board=board, **before))
    events = []
    jobs = [(1, 0, "base"), (1, 1, "base")] if smoke else schedule()
    for c, r, m in jobs:
        folder = out/f"cycle{c}"
        folder.mkdir(exist_ok=True)
        engine = folder/(m+".engine")
        stem = folder/f"{r}-{m}"
        if not r:
            flags = ["--onnx="+str(bundle/(m+".onnx")), "--saveEngine="+str(engine),
                     "--timingCacheFile="+str(folder/(m+".cache")), *BUILD]
        else:
            flags = ["--loadEngine="+str(engine), *TIMING]
        print(c, r, m, flush=True)
        event = dict(cycle=c, run=r, model=m, started=datetime.now(timezone.utc).isoformat())
        start = time.monotonic()
        capture([str(trt), *flags], stem.with_suffix(".log"),
                stem.with_suffix(".stats") if r else None)
        if not engine.stat().st_size:
            raise RuntimeError("Missing engine")
        event["elapsed_s"] = time.monotonic()-start
        events.append(event)
        if m == "base" and r == 3:
            write(folder/"state.json", snapshot())
    write(out/"after.json", snapshot())
    write(out/"events.json", events)
    verify(bundle)
    if smoke:
        report = dict(zip(("p50_ms", "p95_ms"), parse((out/"cycle1/1-base.log").read_text())))
        report.update(sensors((out/"cycle1/1-base.stats").read_text()))
        write(out/"smoke.json", report)
        print("Smoke only", report)
        return
    files = {p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*") if p.is_file()}
    write(out/"complete.json", dict(plan_sha256=files["plan.json"], files=files))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--trtexec", type=Path, default=Path("/usr/src/tensorrt/bin/trtexec"))
    args = p.parse_args()
    folder = Path(__file__).resolve().parent
    verify(folder)
    if not (args.execute or args.smoke):
        print("Verified 9 exports. Planned 45 builds and 198 measurements. No jobs started.")
        return
    if args.output is None or args.output.exists():
        p.error("Choose a new output directory with --output")
    execute(folder, args.output.resolve(), args.trtexec.resolve(), smoke=args.smoke)


if __name__ == "__main__":
    main()
