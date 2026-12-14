"""Render a bilingual, window-by-window replay with fixed sensor axes."""
from PIL import Image, ImageChops
from animate_results import Frame, OUT, MUTED, AQUA, TEXT, GOLD, GRID
from telemetry import joined

# Label, source, units, limits, digits, stroke
TRACKS = [
    ("GPU time P50", "GPU 耗时 P50", "p50_ms", "ms", 6.88, 7.22, 3, AQUA),
    ("GPU load", "GPU 负载", "gpu_load", "%", 95, 98, 2, "#a9b5ff"),
    ("GPU clock", "GPU 频率", "gpu_mhz", "MHz", 998, 1010, 1, "#70c7ff"),
    ("GPU temperature", "GPU 温度", "gpu_c", "°C", 52, 60, 2, GOLD),
    ("Board input", "整板输入功率", "vdd_in_mw", "W", 17.5, 18.3, 2, "#ff95ab"),
]


def render(cn):
    rows = joined()
    boundaries = [i for i, row in enumerate(rows) if i == 0 or row["cycle"] != rows[i-1]["cycle"]]
    boundaries.append(len(rows))
    base = Frame(556)
    t = base.label
    t(32, 28, "JETSON ORIN NANO   /   MAXN_SUPER   /   12,721 SAMPLES", 15, AQUA, True)
    t(32, 66, "五轮实板遥测回放" if cn else "Five-cycle telemetry replay", 27, TEXT, True)
    t(966, 28, "窗口均值   /   P50 为中位数" if cn else "Sensor means   /   Median GPU time", 16, MUTED, False, "rm")
    x = lambda i: 264 + round(702*i/(len(rows)-1))
    t(32, 110, "构建轮次" if cn else "Build cycle", 16, MUTED)
    for j, (a, b) in enumerate(zip(boundaries, boundaries[1:])):
        base.box(x(a)-1, 96, x(b-1), 123, "#203852", 4)
        t((x(a)+x(b-1))//2, 109, str(j+1), 16, TEXT, True, "mm")
    for i in boundaries[1:-1]:
        base.line([(x(i)-2, 127), (x(i)-2, 498)], "#38536f")
    series = []
    for k, (en, zh, key, unit, low, high, digits, color) in enumerate(TRACKS):
        y = 137+76*k
        t(32, y+10, zh if cn else en, 16, MUTED)
        for pos, val in [(y, high), (y+55, low)]:
            t(250, pos+1, f"{val:g}", 13, MUTED, False, "rm")
            base.line([(264, pos), (966,pos)], GRID)
        values = [float(r[key])/(1000 if unit=="W" else 1) for r in rows]
        if not all(low <= v <= high for v in values):
            raise ValueError(key + " exceeds the fixed axis")
        pts = [(x(i), y+55-55*(v-low)/(high-low)) for i,v in enumerate(values)]
        for a,b in zip(boundaries, boundaries[1:]):
            base.line(pts[a:b], color, 2)
        series.append((values, pts))
    t(32, 529, "按窗口顺序排列，省略构建与等待时间" if cn else
      "Window order excludes builds and idle time", 16, MUTED)
    t(965, 529, "198 个窗口   /   采样间隔 500 ms" if cn else
      "198 windows   /   500 ms sampling", 16, MUTED, False, "rm")
    # Reuse one palette to keep stationary lines stable across GIF frames.
    palette = base.image()
    frames, delays = [], []
    for i, row in enumerate(rows):
        f = Frame(556)
        f.im.paste(base.im)
        mark = x(i)
        f.line([(mark, 127), (mark, 502)], "#dce9fe")
        f.box(mark-2, 96, mark+2, 123, AQUA, 2)
        cycle, run, model = row["cycle"], row["run"], row["model"].upper()
        title = (f"第 {cycle} 轮    {model}    第 {run} 次    |    窗口 {i+1:03d} / 198" if cn else
                 f"Cycle {cycle}    {model}    Run {run}    |    Window {i+1:03d} / 198")
        f.label(966, 66, title, 19, TEXT, True, "rm")
        for k, (_, _, _, unit, _, _, digits, color) in enumerate(TRACKS):
            values, pts = series[k]
            a, b = pts[i]
            f.box(a-5,b-5,a+5,b+5,TEXT,5)
            f.box(a-3,b-3,a+3,b+3,color,3)
            f.label(32, 177+76*k, f"{values[i]:.{digits}f} {unit}", 23, color, True)
        rgb = f.im.resize((1000, 556), Image.Resampling.LANCZOS)
        frames.append(rgb.quantize(palette=palette, dither=Image.Dither.NONE))
        delays.append(1050 if i in boundaries or i==len(rows)-1 else 180)
    path = OUT/("telemetry-zh.gif" if cn else "telemetry.gif")
    # Keep static chart pixels from the previous frame.
    deltas = []
    for prev, curr in zip(frames, frames[1:]):
        diff = ImageChops.difference(prev.convert("RGB"), curr.convert("RGB"))
        red, green, blue = diff.split()
        mask = ImageChops.lighter(red, ImageChops.lighter(green, blue)).point([255]+[0]*255)
        delta = curr.copy()
        delta.paste(255, mask=mask)
        deltas.append(delta)
    frames[0].save(path, save_all=True, append_images=deltas, duration=delays,
                   loop=0, optimize=False, disposal=1, transparency=255)
    with Image.open(path) as check:
        assert check.n_frames == len(rows)
        for i, frame in enumerate(frames):
            check.seek(i)
            if ImageChops.difference(frame.convert("RGB"), check.convert("RGB")).getbbox():
                raise ValueError(f"Unexpected change at frame {i}")
    print(path.name, path.stat().st_size)


if __name__ == "__main__":
    for chinese in (True, False):
        render(chinese)
