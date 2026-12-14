"""Generate bilingual README animations from the paper and Jetson tables (Pillow >= 10)."""
import os
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from replay import read

OUT = Path(__file__).resolve().parent / "assets"
NAVY, TEXT, MUTED = "#0d1d34", "#f6fbff", "#b1c6de"
AQUA, GOLD, GRID = "#53e5ca", "#ffbb70", "#2a4059"
S = 2


@lru_cache(None)
def font(size, bold, cn):
    if cn:
        path = os.getenv("CHART_ZH_BOLD" if bold else "CHART_ZH",
                         "msyhbd.ttc" if bold else "msyh.ttc")
    else:
        path = os.getenv("CHART_BOLD" if bold else "CHART_FONT",
                         "segoeuib.ttf" if bold else "segoeui.ttf")
    return ImageFont.truetype(path, size*S)


class Frame:
    def __init__(self, h):
        self.im = Image.new("RGB", (1000*S, h*S), NAVY)
        self.d = ImageDraw.Draw(self.im)

    def label(self, x, y, s, size=18, color=TEXT, bold=False, anchor="lm"):
        f = font(size, bold, any(ord(ch) > 255 for ch in s))
        box = self.d.textbbox((x*S, y*S), s, font=f, anchor=anchor)
        assert box[0] >= 0 and box[2] <= self.im.width, s
        self.d.text((x*S, y*S), s, font=f, fill=color, anchor=anchor)

    def line(self, xy, color=GRID, w=1):
        self.d.line([(x*S, y*S) for x,y in xy], fill=color, width=S*w)

    def box(self, x, y, a, b, color, r=5):
        self.d.rounded_rectangle((x*S,y*S,a*S,b*S), r*S, fill=color)

    def image(self):
        return self.im.resize((1000, self.im.height//S), Image.Resampling.LANCZOS).quantize(192)


def accuracy(cn, i, pulse):
    rows = read("budget")
    f = Frame(360)
    t = f.label
    t(34, 32, "VISDRONE    /    YOLO11n     +     DIRECT RESIZE", 15, AQUA, True)
    t(34, 73, "剪枝预算与小目标检测精度" if cn else "Small-object AP across pruning budgets", 28, TEXT, True)
    t(964, 38, "固定校准集   /   种子 42" if cn else "Fixed calibration set   /   Seed 42", 16, MUTED, False, "rm")
    x = lambda k: 94 + 108*k
    y = lambda v: round(296 - 222*(float(v)-5.2))
    f.box(x(i)-23, 114, x(i)+23, 314, "#213954", 10)
    for v in (5.2,5.4,5.6,5.8,6.0):
        t(70, y(v), f"{v:.1f}%", 16, MUTED, False, "rm")
        f.line([(80,y(v)),(660,y(v))])
    for a in range(80,655,12):
        f.line([(a,y(5.814)),(a+6,y(5.814))], "#829ab4")
    for j in range(6):
        t(x(j), 332, f"{j+1}%", 18, TEXT if j==i else MUTED, True, "mm")
    for key,col in [("D_G",GOLD),("D_X",AQUA)]:
        pts = [(x(j),y(r[key])) for j,r in enumerate(rows)]
        f.line(pts,col,3)
        for j,(a,b) in enumerate(pts):
            r = 5 if j!=i else 8+pulse
            f.box(a-r,b-r,a+r,b+r,col, r if key=="D_X" else 2)
            if j==i:
                f.box(a-3,b-3,a+3,b+3,NAVY,3)
    f.line([(687,90),(687,326)])
    t(718, 99, "参数预算" if cn else "Parameter cap", 19, MUTED)
    t(963, 97, f"{i+1}%", 32, TEXT, True, "rm")
    for j,(name,key,c) in enumerate([("最大秩" if cn else "Scale-max","D_X",AQUA),
                                      ("全局排序" if cn else "Global","D_G",GOLD),
                                      ("未剪枝" if cn else "Unpruned",None,MUTED)]):
        b = 157+42*j
        t(718,b,name,19,c,True)
        t(963,b,(rows[i][key] if key else "5.814")+"%",21,c,True,"rm")
    f.line([(718,272),(963,272)])
    delta=float(rows[i]["D_X"])-float(rows[i]["D_G"])
    t(718,307,"差值" if cn else "AP gap",17,MUTED)
    t(963,306,f"{delta:+.3f} pp",23,TEXT,True,"rm")
    return f.image()


def timing(cn, i, pulse):
    rows = [r for r in read("jetson-rerun/cycles") if int(r["cycle"])==i+1]
    f = Frame(430)
    t = f.label
    t(34,30,"JETSON ORIN NANO    /    TENSORRT 10.7",15,AQUA,True)
    t(34,69,"同轮基线对比 · GPU 计算耗时" if cn else "GPU time vs. the same-cycle baseline",27,TEXT,True)
    for j in range(5):
        x=695+j*55
        f.box(x,25,x+46,66,AQUA if i==j else GRID,8)
        t(x+23,44,str(j+1),20,NAVY if i==j else TEXT,True,"mm")
    t(960,94,("构建轮次" if cn else "Build cycle")+f"   {i+1} / 5",16,MUTED,False,"rm")
    t(34,111,("基线" if cn else "Base")+f"   {float(rows[0]['p50_ms']):.3f} ms",18,MUTED)
    x0=540
    for tick in [-3,-2,-1,0,1,2]:
        x=x0+tick*109
        f.line([(x,137),(x,377)],AQUA if tick==-1 else MUTED if tick==0 else GRID)
        t(x,113,f"{tick}%",16,AQUA if tick==-1 else MUTED,False,"mm")
    for j,row in enumerate(rows[1:]):
        b=151+30*j
        val=float(row["delta_pct"])
        col=AQUA if row["hit"]=="True" else "#88b8ef" if val<0 else GOLD
        t(34,b,row["model"].upper(),18,TEXT,True)
        x=round(x0+109*val)
        f.line([(x0,b),(x,b)],col,7)
        r=5+(pulse if row["hit"]=="True" else 0)
        f.box(x-r,b-r,x+r,b+r,col,r)
        t(955,b,f"{val:+.3f}%",18,col,True,"rm")
    hits=sum(r["hit"]=="True" for r in rows)
    t(34,400,"达标条件：P50 比同轮基线至少低 1%" if cn else "Target   /   P50 at least 1% below baseline",17,MUTED)
    t(955,400,("本轮达标" if cn else "Hits this cycle")+f"    {hits} / 8",19,AQUA,True,"rm")
    return f.image()


if __name__=="__main__":
    for cn in [False,True]:
        for name,draw,steps in [("ap-sweep",accuracy,[3,4,5,0,1,2]),("cycle-sweep",timing,range(5))]:
            frames=[]
            durations=[]
            for step in steps:
                for pulse,ms in [(0,150),(3,180),(1,2000)]:
                    frames.append(draw(cn,step,pulse))
                    durations.append(ms)
            file=OUT/(name+("-zh" if cn else "")+".gif")
            frames[0].save(file,save_all=True,append_images=frames[1:],duration=durations,loop=0,optimize=True)
            print(file.name,file.stat().st_size)
