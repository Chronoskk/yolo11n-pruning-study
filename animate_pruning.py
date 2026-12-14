"""Replay one direct-resize selection and animate the layer-7 slice."""
from animate_results import AQUA, GOLD, GRID, MUTED, NAVY, OUT, TEXT, Frame
from replay import BASE, read, scores, select

RULES = ("global", "scale_max")


def experiment():
    rows = read("direct")
    ranks = scores(rows)
    archived = {row["rule"]: row["groups"].split() for row in read("expected")
                if row["mode"] == "direct" and row["cap"] == "4"}
    orders = []
    for rule in RULES:
        names, remaining = select(rows, ranks[rule], 4)
        if names != archived[rule] or any(not n.startswith("7.") for n in names):
            raise ValueError(f"Unexpected 4% plan for {rule}")
        orders.append([int(name.split(".")[1]) for name in names])
    width = next(int(row["width"]) for row in rows if row["layer"] == "7")
    shared = set(orders[0]) & set(orders[1])
    if width != 256 or len(shared) != 8 or any(len(order) != 9 for order in orders):
        raise ValueError("The layer layout changed")
    budget = next(row for row in read("budget") if row["cap_pct"] == "4")
    return orders, shared, width, remaining, [budget["D_G"], budget["D_X"]]


def draw(data, cn, count, shrink=0, slide=0):
    orders, shared, width, remaining, ap = data
    finished = slide == 1
    compare = count == 9 and not shrink
    stage = 3 if finished else 2 if count == 9 else 1
    f = Frame(448)
    t = f.label
    t(34, 32, "YOLO11n    /    LAYER 07    /    DIRECT RESIZE    /    4% CAP", 16, AQUA, True)
    titles = (["按分数依次选出待剪通道组", "共同选中八组，只有一组不同", "保留通道数相同，位置不同"] if cn else
              ["Select groups in ranked order", "Eight shared groups, one different choice",
               "Same width, different channels"])
    t(34, 77, titles[stage-1], 28, TEXT, True)
    for i in range(3):
        f.box(788+i*61, 29, 841+i*61, 35, AQUA if i < stage else GRID, 3)
    t(960, 78, f"0{stage} / 03", 19, MUTED, True, "rm")
    f.line([(34, 112), (965, 112)])
    if slide:
        t(34, 139, "彩色格表示仅该方法保留的通道组，顺序按原始索引排列。" if cn else
          "Colored blocks survive in only one model. The original channel order is preserved.", 17, MUTED)
    else:
        t(34, 139, "原通道起点" if cn else "Original start", 16, MUTED)
        for k in (0, 4, 8, 12, 17, 21, 25, 31):
            t(176+k*23, 139, str(k*8), 16, TEXT if k in (4,17) else MUTED, False, "mm")
    for j, order in enumerate(orders):
        y = 187 + j*94
        col = (GOLD, AQUA)[j]
        label = (["全局排序", "最大秩"] if cn else ["Global", "Scale-max"])[j]
        t(34, y, label, 20, col, True)
        skipped = 0
        different = next(k for k in order if k not in shared)
        for k in range(width//8):
            start = k*8
            chosen = start in order[:count]
            x = 176 + k*23 - round(23*slide*skipped)
            if chosen:
                skipped += 1
                if shrink == 1:
                    continue
            h = round(21*(1-shrink)) if chosen else 21
            fill = "#415e7e"
            if chosen:
                fill = "#aac2df" if start in shared else col
            elif finished and start in orders[1-j]:
                fill = col
            f.box(x-10, y-h, x+10, y+h, fill, min(4, h))
            if chosen and not shrink:
                t(x, y, str(order.index(start)+1), 15, NAVY, True, "mm")
            if compare and start == different:
                f.line([(x, y+21), (x, y+29)], col, 2)
                t(x, y+41, f"{start}–{start+7}", 16, col, True, "mm")
            if finished and start in orders[1-j]:
                t(x, y+39, f"{start}–{start+7}", 16, col, True, "mm")
        if finished:
            t(957, y, f"Small AP   {ap[j]}%", 20, col, True, "rm")
        elif not shrink:
            t(961, y, f"{count}/9", 16, MUTED, False, "rm")
    f.box(28, 345, 972, 427, "#152c46", 12)
    if finished:
        delta = float(ap[1])-float(ap[0])
        for x, name, value in [(50, "第 7 层通道" if cn else "Layer 7 channels", f"{width} → {width-8*count}"),
                               (303, "模型参数量" if cn else "Model parameters", f"{BASE:,} → {remaining:,}"),
                               (765, "开发集精度差" if cn else "Dev Small AP gap", f"{delta:+.3f} pp")]:
            t(x, 367, name, 15, MUTED)
            t(x, 401, value, 23, AQUA if x==765 else TEXT, True)
    else:
        key = (["未选中", "共同移除", "仅全局移除", "仅最大秩移除"] if cn else
               ["Unselected", "Both remove", "Global only", "Scale-max only"])
        for x, text, color in zip((50, 249, 483, 730), key, ("#415e7e", "#aac2df", GOLD, AQUA)):
            f.box(x, 360, x+16, 376, color, 3)
            t(x+26, 368, text, 17, TEXT, True)
        t(50, 402, "每格 8 个通道。格内数字是选中次序。两种方法各选 9 组，再一次性剪除。" if cn else
          "Each block holds 8 channels. Numbers show selection order. All 9 groups are sliced in one pass.", 17, MUTED)
    return f.image()


def build(cn):
    data = experiment()
    steps = [(0, 0, 0, 950)] + [(k, 0, 0, 600) for k in range(1, 9)] + [(9, 0, 0, 2850)]
    steps += [(9, k/8, 0, 80) for k in range(1, 9)]
    steps += [(9, 1, k/12, 80) for k in range(1, 12)] + [(9, 1, 1, 3450)]
    frames = [draw(data, cn, n, a, b) for n, a, b, _ in steps]
    path = OUT / ("pruning-zh.gif" if cn else "pruning.gif")
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0,
                   duration=[s[-1] for s in steps], optimize=True)
    print(path.name, path.stat().st_size)


if __name__ == "__main__":
    for chinese in (False, True):
        build(chinese)
