"""Generate 2:1 repository cards from the 4% group exchange and the Jetson rerun."""
from PIL import Image, ImageDraw
from animate_results import font, AQUA, GOLD, TEXT, MUTED, OUT
from replay import read


def metrics():
    groups = {r["rule"]: set(r["groups"].split()) for r in read("expected")
              if r["mode"] == "direct" and r["cap"] == "4"}
    common = groups["global"] & groups["scale_max"]
    if (groups["global"] - common != {"7.32"} or
            groups["scale_max"] - common != {"7.136"} or len(common) != 8):
        raise ValueError("Layer 7 selection changed")
    cycles = read("jetson-rerun/cycles")
    windows = read("jetson-rerun/windows")
    labels = {(r["cycle"], r["model"]) for r in cycles}
    if len(labels) != len(cycles) or labels != {(r["cycle"],r["model"]) for r in windows}:
        raise ValueError("Inconsistent Jetson tables")
    return common, (len({r["model"] for r in cycles}), len(cycles), len(windows))


def render(zh):
    common, counts = metrics()
    canvas = Image.new("RGB", (2560, 1280), "#09172b")
    d = ImageDraw.Draw(canvas)
    def pts(seq):
        return [(2*x,2*y) for x,y in seq]

    def line(seq, color, width=1):
        d.line(pts(seq), fill=color, width=2*width)

    def text(x, y, value, size, color=TEXT, bold=True, anchor="lm"):
        face = font(size, bold, any(ord(ch)>255 for ch in value))
        box = d.textbbox((2*x,2*y),value,font=face,anchor=anchor)
        if not (box[0] >= 80 and box[2] <= 2480 and box[1] >= 80 and box[3] <= 1200):
            raise ValueError(value)
        d.text((2*x,2*y), value, fill=color, font=face, anchor=anchor)

    for radius in range(510,0,-2):
        a = (1-radius/510)**2
        fill = tuple(int(c+k*a) for c,k in [(9,12),(23,47),(43,69)])
        d.ellipse(pts([(923-radius,245-radius),(923+radius,245+radius)]),fill=fill)
    for x in range(580,1280,21):
        for y in range(8,453,21):
            d.ellipse(pts([(x-1,y-1),(x+1,y+1)]),fill="#26435d")
    for x,y,h,v in [(67,69,1,1),(100,69,-1,1),(67,102,1,-1),(100,102,-1,-1)]:
        line([(x+11*h,y),(x,y),(x,y+11*v)], AQUA, 3)
    d.ellipse(pts([(78,80),(89,91)]),fill=AQUA)
    text(122,84,"VISDRONE    /    AERIAL DETECTION",23,AQUA)
    text(56,194,"YOLO11n",110)
    text(62,304,"通道组剪枝" if zh else "Channel pruning",65 if zh else 61)
    text(66,397,"Jetson Orin Nano   /   TensorRT 10.7",28,MUTED,False)

    def tile(x,y,colors):
        top,left,right,edge = colors
        a,b,c,e = (x,y-21),(x+46,y),(x,y+21),(x-46,y)
        d.polygon(pts([e,c,(x,y+43),(x-46,y+22)]), fill=left)
        d.polygon(pts([c,b,(x+46,y+22),(x,y+43)]), fill=right)
        d.polygon(pts([a,b,c,e]),fill=top)
        line([e,c,b],edge)
        line([e,a,b],edge)

    def pos(k):
        r,c = divmod(k,8)
        return 918+51*(c-r-2), 165+23*(r+c)

    colors = {"7.136": (AQUA,"#12ac96","#067975","#a9fff3"),
              "7.32": (GOLD,"#db8438","#ad542a","#ffe4c4")}
    for k in range(32):
        key = f"7.{k*8}"
        palette = ("#2b5077","#1b3759","#102945","#477498")
        if key in common:
            palette = ("#9abbdb","#648cba","#365b82","#c0dcf5")
        if key in colors:
            palette = ("#0e233b","#162f48","#102942","#5582a5")
        tile(*pos(k),palette)
    for key,palette in colors.items():
        x,y=pos(int(key.split(".")[1])//8)
        for dx in (-43,43):
            for dy in range(10,72,10):
                line([(x+dx,y-dy),(x+dx,y-dy-4)],palette[0])
        tile(x,y-103,palette)
        sign = 1 if key=="7.32" else -1
        line([(x,y-103),(x+sign*57,y-157),(x+sign*110,y-157)],palette[0],2)
        text(x+sign*119,y-158,key,25,palette[0],True,"lm" if sign==1 else "rm")

    line([(66,466),(1214,466)],"#354f6b",2)
    line([(66,466),(158,466)],AQUA,3)
    names = ["实测模型", "引擎构建", "测速窗口"] if zh else ["Models", "Engine builds", "Timing windows"]
    for x,value,label in zip((66,404,808),counts,names):
        text(x,542,str(value),56,AQUA)
        text(x+len(str(value))*33+17,548,label,28,TEXT,False)
    for x in (338,738):
        line([(x,518),(x,570)],"#354f6b",2)
    path = OUT / ("social-preview-zh.png" if zh else "social-preview.png")
    canvas.resize((1280,640), Image.Resampling.LANCZOS).save(path, optimize=True)
    if path.stat().st_size >= 1000000:
        raise ValueError("Preview file too large")
    print(path.name,path.stat().st_size)


if __name__ == "__main__":
    for chinese in (False,True):
        render(chinese)
