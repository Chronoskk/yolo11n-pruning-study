"""Bilingual box maps plus an optional offline viewer with local VisDrone images."""
import argparse
import base64
import json
from pathlib import Path
from animate_results import Frame, AQUA, GOLD, TEXT, NAVY, MUTED, GRID, OUT, S
from detection_examples import MODELS, SCENES
from prepare import image_path

PINK = "#ff8ba2"
NAMES = ["Base", "D4 G", "D4 X"]
TITLES = [["Car-dense scene", "Pedestrian-dense scene", "Small-object scene"],
          ["轿车密集场景", "行人密集场景", "小目标密集场景"]]


def differing(scene):
    sets = [set(scene["models"][k]["missed"]) for k in MODELS]
    return sorted(set.union(*sets) - set.intersection(*sets))


def draw(scene, j, cn):
    f = Frame(556)
    t = f.label
    idx = SCENES.index(scene["scene"])
    m = scene["models"][MODELS[j]]
    changes = differing(scene)
    total = len(scene["gt"])
    matched = total-len(m["missed"])
    t(32, 30, f"VISDRONE    /    DEV    /    0{idx+1} OF 03", 16, AQUA, True)
    t(32, 71, TITLES[cn][idx], 28, TEXT, True)
    t(968, 29, "检测框示意    /    全类别" if cn else "Box map    /    All classes", 16, MUTED, False, "rm")
    t(968, 70, "Score ≥ 0.25     ·     IoU ≥ 0.50", 17, TEXT, True, "rm")
    f.box(30, 112, 670, 472, "#081328", 0)
    for x in range(110,670,80):
        f.line([(x,112),(x,472)],"#162a40")
    for y in range(172,472,60):
        f.line([(30,y),(670,y)],"#162a40")

    def rect(box, color, stroke=1):
        x,y,w,h = box
        a,b = 30+x*640/scene["width"],112+y*360/scene["height"]
        f.d.rectangle([v*S for v in (a,b,a+w*640/scene["width"],b+h*360/scene["height"])],
                      outline=color,width=stroke*S)
        return a+w*320/scene["width"], b+h*180/scene["height"]

    for g in m["missed"]:
        rect(scene["gt"][g]["bbox"], "#a66b86")
    for p in m["predictions"]:
        rect(p["bbox"], AQUA if p["target"] is not None else GOLD)
    centers = []
    for n, g in enumerate(changes):
        ok = g not in m["missed"]
        x,y = rect(scene["gt"][g]["bbox"], TEXT, 2)
        # Stagger ID tags above and below crowded boxes.
        a = max(48,min(650,x))
        b = y + (44 if n%2 else -44)
        if b < 128 or b > 456:
            b = y - (b-y)
        offsets = [0, 35, -35, 70, -70, 105, -105, 140, -140]
        a = next(a+d for d in offsets if 46 <= a+d <= 654 and
                 all(abs(a+d-px)>=34 or abs(b-py)>=31 for px,py in centers))
        centers.append((a,b))
        f.line([(x,y),(a,b)], TEXT)
        f.box(a-12,b-12,a+12,b+12,AQUA if ok else PINK,12)
        t(a,b,str(n+1),15,NAVY,True,"mm")

    for k,name in enumerate(NAMES):
        a = 695+94*k
        f.box(a,112,a+87,149,AQUA if k==j else GRID)
        t(a+44,129,name,17,NAVY if k==j else TEXT,True,"mm")
    for k,(label,num,color) in enumerate([
        ("匹配标注" if cn else "Matched",f"{matched} / {total}",AQUA),
        ("未匹配预测" if cn else "Unmatched predictions",str(len(m["predictions"])-matched),GOLD),
        ("未匹配标注" if cn else "Unmatched labels",str(total-matched),PINK)]):
        t(698,178+k*33,label,17,MUTED)
        t(963,178+k*33,num,19,color,True,"rm")
    f.line([(697,269),(966,269)])
    t(698,293,"有差异的标注" if cn else "Labels that changed",17,TEXT,True)
    for k,name in enumerate(NAMES):
        t(774+k*76,326,name,15,AQUA if k==j else MUTED,True,"mm")
    for n,g in enumerate(changes):
        y=354+n*27
        t(707,y,str(n+1),16,TEXT,True)
        for k,model in enumerate(MODELS):
            a=774+k*76
            ok = g not in scene["models"][model]["missed"]
            f.box(a-24,y-10,a+24,y+10,"#174c50" if ok else "#4a293e")
            t(a,y,("中" if cn else "Yes") if ok else ("漏" if cn else "No"),14,
              AQUA if ok else PINK,True,"mm")
    for x,c,label in zip((32,323,666),(AQUA,GOLD,PINK),
                           ["匹配预测","未匹配预测","未匹配标注"] if cn else
                           ["Matched prediction","Unmatched prediction","Unmatched label"]):
        f.box(x,493,x+13,506,c,3)
        t(x+24,499,label,16,TEXT)
    t(32,532,"编号标出三个模型匹配结果不完全相同的标注。每个场景独立编号。" if cn else
      "Numbers mark ground-truth objects whose match differs across models. IDs reset for each scene.",16,MUTED)
    return f.image()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--viewer", type=Path)
    args = parser.parse_args()
    data = json.loads(args.records.read_text(encoding="utf-8"))
    for cn in (True, False):
        frames = [draw(scene, j, cn) for scene in data for j in range(3)]
        path = OUT/("detections-zh.gif" if cn else "detections.gif")
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=2900, loop=0)
    if args.viewer:
        if not args.raw:
            parser.error("--viewer needs --raw")
        for scene in data:
            jpg = image_path(args.raw, scene["file_name"]).read_bytes()
            scene["image"] = "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")
            scene["changes"] = differing(scene)
        template = Path(__file__).with_name("detections.html.in").read_text(encoding="utf-8")
        args.viewer.write_text(template.replace("__SCENES__", json.dumps(data).replace("<", r"\u003c")),
                               encoding="utf-8")


if __name__ == "__main__":
    main()
