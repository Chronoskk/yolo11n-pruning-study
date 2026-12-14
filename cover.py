"""Draw the two README covers from the layer 7 selections at the 4% cap."""
from PIL import Image, ImageDraw
from animate_results import font, AQUA, GOLD, TEXT, MUTED, OUT
from replay import read

S = 2


def cover(zh):
    plans = {r["rule"]: set(r["groups"].split()) for r in read("expected")
             if r["mode"] == "direct" and r["cap"] == "4"}
    shared = plans["global"] & plans["scale_max"]
    highlights = {"7.32": GOLD, "7.136": AQUA}
    if shared != plans["global"] - {"7.32"} or shared != plans["scale_max"] - {"7.136"}:
        raise ValueError("Review the highlighted group labels")
    im = Image.new("RGB", (1200*S, 350*S), "#0a182c")
    d = ImageDraw.Draw(im)
    def points(coords):
        return [(x*S, y*S) for x,y in coords]

    def line(coords, color, w=1):
        d.line(points(coords), fill=color, width=w*S)

    def label(x, y, value, size, color=TEXT, bold=True, anchor="lm"):
        face = font(size, bold, any(ord(c)>255 for c in value))
        d.text((x*S, y*S), value, fill=color, font=face, anchor=anchor)

    for y in range(16, 350, 19):
        for x in range(560, 1200, 19):
            d.ellipse((x*S-1, y*S-1, x*S+1, y*S+1), fill="#223853")
    for x,y,v,h in [(47,44,1,1),(72,44,1,-1),(47,69,-1,1),(72,69,-1,-1)]:
        line([(x,y+v*8),(x,y),(x+h*8,y)], AQUA, 3)
    d.ellipse((55*S,52*S,64*S,61*S), fill=AQUA)
    label(90, 55, "VISDRONE     /     AERIAL DETECTION", 19, AQUA)
    label(42, 130, "YOLO11n", 83)
    label(46, 216, "通道组剪枝" if zh else "Channel pruning", 51 if zh else 53)
    line([(49, 295), (89, 295)], AQUA, 3)
    label(107, 293, "Jetson Orin Nano    /    TensorRT 10.7", 23, MUTED, False)

    def tile(x,y,colors,height):
        a,b,c,e = (x,y-16),(x+38,y),(x,y+16),(x-38,y)
        lower = lambda p: (p[0],p[1]+height)
        for vertices,color in [([e,c,lower(c),lower(e)], colors[1]),
                               ([c,b,lower(b),lower(c)], colors[2]),
                               ([a,b,c,e], colors[0])]:
            d.polygon(points(vertices), fill=color)
        line([e,c,b],colors[3])

    normal = ("#294967","#19334e","#122b44","#426785")
    common = ("#8eaecf","#597da2","#355878","#acc9e7")
    for row in range(4):
        for col in range(8):
            key = f"7.{8*(row*8+col)}"
            x, y = 860+(col-row-2)*43, 91+(col+row)*18
            if key in highlights:
                tile(x,y,("#152941","#19334e","#122b44","#4e7699"),15)
                continue
            tile(x,y,common if key in shared else normal,15)
    for key, color in highlights.items():
        row,col=divmod(int(key.split(".")[1])//8,8)
        x, y = 860+(col-row-2)*43, 91+(col+row)*18
        for dx in (-35,35):
            for k in range(20,62,8):
                line([(x+dx,y-k),(x+dx,y-k-3)],color)
        gold = color==GOLD
        tile(x,y-67,(color,"#d88846","#995631","#ffe0ad") if gold else
             (color,"#20aa9c","#10766e","#aefff2"),16)
        sign = 1 if gold else -1
        line([(x,y-67),(x+sign*47,y-109),(x+sign*96,y-109)],color,2)
        label(x+sign*107,y-110,key,21,color,True,"lm" if gold else "rm")
    label(860,312,"第 7 层    /    32 组 × 8 通道    /    4% 预算" if zh else
          "LAYER 7     /     32 × 8 CHANNELS     /     4% CAP",18,MUTED,True,"mm")
    im.save(OUT / ("cover-zh.png" if zh else "cover.png"), optimize=True)
    return im


if __name__ == "__main__":
    for chinese in (True, False):
        cover(chinese)
