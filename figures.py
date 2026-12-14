"""Build the README figures with the standard library. Run from any directory."""
from html import escape
from pathlib import Path

from replay import read

OUT = Path(__file__).resolve().parent / "assets"
INK, DIM, LINE = "#102c43", "#456178", "#dce6ee"
BLUE, ORANGE, GREEN = "#2c58be", "#bf5216", "#00796d"


class Chart:
    def __init__(self, title, height):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" '
            f'viewBox="0 0 960 {height}" role="img">',
            f'<title>{escape(title)}</title>',
            '<rect width="100%" height="100%" fill="#f8fafc" rx="14"/>']
        self.text(32, 39, title, 23, bold=True)

    def text(self, x, y, value, size=16, color=INK, anchor="start", bold=False):
        self.parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" '
            f'font-size="{size}" font-weight="{700 if bold else 400}" '
            f'text-anchor="{anchor}" fill="{color}">{escape(str(value))}</text>')

    def line(self, x, y, x2, y2, color=LINE, width=1, dash="none"):
        self.parts.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" '
                          f'stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def marker(self, x, y, i, color):
        shape = [f'circle cx="{x}" cy="{y}" r="7"',
                 f'rect x="{x-5}" y="{y-5}" width="10" height="10"',
                 f'path d="M{x} {y-4} l4 4 -4 4 -4 -4 Z"'][i]
        self.parts.append(f'<{shape} fill="{color}"/>')

    def svg(self):
        return "\n".join(self.parts + ["</svg>", ""])


def workflow():
    c = Chart("From saved scores to a pruning decision", 316)
    for j, (title, first, second) in enumerate([
        ("01   Calibration", "256 images, seed 42", "Direct resize or letterbox"),
        ("02   Ranking", "60 groups of 8 channels", "Global, mean or max"),
        ("03   Selection", "Stop at the parameter cap", "Compare ordered groups")]):
        x = 32 + 310 * j
        c.text(x, 81, title, 19, GREEN, bold=True)
        c.text(x, 108, first, 17)
        c.text(x, 132, second, 17)
        if j < 2:
            c.line(x+244, 103, x+283, 103, DIM, 2)
            c.parts.append(f'<path d="M{x+283} 103 l-9 -6 v12 Z" fill="{DIM}"/>')
    c.line(32, 154, 928, 154)
    c.text(32, 182, "Direct resize   /   4% cap   /   Layer 7", 18, bold=True)
    c.text(926, 182, "Filled cells = removed groups", 15, DIM, "end")
    plans = {r["rule"]: set(r["groups"].split()) for r in read("expected")
             if r["mode"] == "direct" and r["cap"] == "4"}
    if plans["mean"] != plans["scale_max"]:
        raise ValueError("Mean and scale-max sets differ")
    for j, (rule, label) in enumerate([("global", "Global"), ("mean", "Mean / Max")]):
        y = 200 + 31*j
        c.text(32, y+17, label)
        for k in range(32):
            group = f"7.{k*8}"
            fill = LINE
            if group in plans[rule]:
                fill = INK if group in plans["global"] & plans["mean"] else [BLUE, GREEN][j]
            c.parts.append(f'<rect x="{150+24*k}" y="{y}" width="21" height="22" '
                           f'rx="3" fill="{fill}"/>')
    c.text(32, 285, "Start channel", 15, DIM)
    for k in (0, 4, 8, 12, 17, 21, 25, 31):
        c.text(160+24*k, 285, k*8, 15, DIM, "middle")
    return c.svg()


def budget():
    c = Chart("Small AP on 801 development images", 406)
    rows = read("budget")
    series = [("G", "Global", BLUE), ("M", "Mean-rank", ORANGE), ("X", "Scale-max", GREEN)]
    for j, (_, label, color) in enumerate(series):
        c.marker(42+150*j, 72, j, color)
        c.text(56+150*j, 78, label)
    c.line(530, 72, 570, 72, DIM, 2, "6 4")
    c.text(582, 78, "Unpruned ONNX baseline (5.814%)")

    def ypos(ap):
        return round(344 - (ap-5.1)*238, 2)

    for panel, (mode, title) in enumerate([("D", "Direct resize"), ("L", "Letterbox")]):
        x0 = 81 + panel*462
        c.text(x0, 117, title, 18, bold=True)
        for tick in (5.2, 5.4, 5.6, 5.8, 6.0):
            y = ypos(tick)
            c.line(x0, y, x0+360, y)
            c.text(x0-12, y+5, f"{tick:.1f}%", 14, DIM, "end")
        c.line(x0, ypos(5.814), x0+360, ypos(5.814), DIM, 1.5, "6 4")
        for r in rows:
            c.text(x0+72*(int(r["cap_pct"])-1), 361, r["cap_pct"]+"%", 15, DIM, "middle")
        for j, (key, _, color) in enumerate(series):
            pts = [(x0+72*(int(r["cap_pct"])-1), ypos(float(r[mode+"_"+key]))) for r in rows]
            for a, b in zip(pts, pts[1:]):
                c.line(*a, *b, color, 3, ["none", "9 4", "3 3"][j])
            for x, y in pts:
                c.marker(x, y, j, color)
    c.text(480, 392, "Nominal parameter removal cap", 16, DIM, "middle")
    return c.svg()


def timing():
    c = Chart("Jetson Orin Nano   /   TensorRT GPU compute time", 434)
    c.text(32, 72, "Mean paired P50 change across five builds. Negative values indicate faster inference.", 17, DIM)
    c.text(32, 112, "Candidate", bold=True)
    c.text(818, 112, "Change", anchor="end", bold=True)
    c.text(924, 112, "Hits", anchor="end", bold=True)
    for tick in (-1, -0.5, 0, 0.5):
        x = 490+280*tick
        color = ORANGE if tick == -1 else DIM
        c.text(x, 112, f"{tick:g}%", 15, color, "middle")
        c.line(x, 125, x, 380, color if tick in (-1, 0) else LINE, 1.5,
               "6 4" if tick == -1 else "none")
    for i, r in enumerate(read("timing")[1:]):
        delta = float(r["delta_pct"])
        x, y = round(490+280*delta, 2), 140+i*33
        color = GREEN if delta < 0 else BLUE
        c.text(32, y+5, r["model"])
        c.line(490, y, x, y, color, 4)
        c.marker(x, y, 0, color)
        c.text(818, y+5, f"{delta:+.3f}%", 16, color, "end", True)
        c.text(924, y+5, r["hits"], anchor="end")
    c.text(32, 412, "Each hit requires at least 1% lower P50 than the baseline in the same cycle.", 16, DIM)
    return c.svg()


def rerun():
    c = Chart("Jetson rerun   /   No candidate met the 1% target in all five cycles", 530)
    c.text(32, 69, "Paired P50 change (%)   ·   Lower is faster   ·   Dark green marks a reduction of at least 1%", 16, DIM)
    rows = read("jetson-rerun/summary")
    cycles = {(r["model"], int(r["cycle"])): r for r in read("jetson-rerun/cycles")}
    c.text(32, 109, "Candidate", bold=True)
    for i, label in enumerate(["Cycle 1", "Cycle 2", "Cycle 3", "Cycle 4", "Cycle 5", "Mean", "Hits"]):
        c.text(216+i*109, 109, label, 16, INK, "middle", True)
    for j, row in enumerate(rows[1:]):
        m, y = row["model"], 141+37*j
        c.text(32, y+5, m.upper(), bold=True)
        for i in range(5):
            x = 216+i*109
            r = cycles[m, i+1]
            val = float(r["delta_pct"])
            hit = r["hit"] == "True"
            bg = GREEN if hit else ("#d7eee9" if val < 0 else "#f9e6d8")
            c.parts.append(f'<rect x="{x-51}" y="{y-16}" width="102" height="32" rx="5" fill="{bg}"/>')
            c.text(x, y+5, f"{val:+.2f}", 16, "white" if hit else INK, "middle", hit)
        c.text(761, y+5, f"{float(row['delta_pct']):+.3f}", 16, INK, "middle", True)
        c.text(870, y+5, row["hits"], 16, INK, "middle")
    c.line(32, 429, 924, 429)
    c.text(32, 458, "Base P50 (ms)", 15, DIM)
    for i in range(5):
        c.text(216+109*i, 458, f"{float(cycles['base', i+1]['p50_ms']):.3f}", 16, DIM, "middle", i == 1)
    c.text(32, 500, "Cycle 2 had the slowest baseline and accounted for 7 of the 10 hits.", 17, INK, bold=True)
    return c.svg()


def figures():
    return {"workflow.svg": workflow(), "budget.svg": budget(), "timing.svg": timing(),
            "jetson-rerun.svg": rerun()}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, content in figures().items():
        (OUT / name).write_text(content, encoding="utf-8", newline="\n")
