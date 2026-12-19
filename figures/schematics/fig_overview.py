import sys
from svgkit import *

IMG = sys.argv[1]
OUT = sys.argv[2]
B, N = "bold", "normal"

f = Fig(1740, 904)

# pipeline
f.panel(10, 34, 1720, 410, BLUE, None, "STUDY PIPELINE")
cw, gap, top, chh = 318, 30, 76, 344
xs = [24 + i * (cw + gap) for i in range(5)]
icon_y = top + 66


def card_body(x, col, title, items, solid=False):
    if solid:
        f.shadow(x, top, cw, chh, 18)
        f.rect(x, top, cw, chh, fill=f.grad(col, darken(col, 0.15)), stroke=darken(col, 0.2), sw=2.5, rx=18)
        f.text(x + cw / 2, top + 44, title, TITLE, B, fill="#FFFFFF", maxw=cw - 20)
        f.lines(x + cw / 2, top + 270, items, maxw=cw - 24, color="#FFFFFF")
    else:
        f.header_card(x, top, cw, chh, col, title, None, head_h=52)
        f.lines(x + cw / 2, top + 270, items, maxw=cw - 24)


# 1 data
card_body(xs[0], BLUE, "Development set", [("3 hospitals", N, BODY), ("201 patients", N, BODY), ("3,364 CT slices", B, BODY)])
f.image(xs[0] + cw / 2 - 72, icon_y - 4, 144, 144, f"{IMG}/ct_stack.png")
# 2 audit
card_body(xs[1], TEAL, "Leakage audit", [("MD5 + pHash/SSIM", N, BODY), ("172 clusters", B, BODY),
                                         ("200 patients kept", N, BODY)])
f.image(xs[1] + 52, icon_y + 6, 96, 96, f"{IMG}/dup0_0.png", rx=10, stroke=STONE, sw=3)
f.image(xs[1] + cw - 52 - 96, icon_y + 6, 96, 96, f"{IMG}/dup0_1.png", rx=10, stroke=BLUE, sw=3)
f.text(xs[1] + cw / 2, icon_y + 66, "=", 40, B, fill=TEAL)
# 3 CV grid
card_body(xs[2], BLUE, "Cluster-disjoint CV", [("5 folds × 3 seeds", B, BODY), ("a cluster never", N, BODY),
                                               ("spans two folds", N, BODY)])
gx0, gy0, cs = xs[2] + cw / 2 - 5 * 24 / 2 - 50, icon_y, 24
for i in range(5):
    for j in range(5):
        col = STONE if i == j else mix(BLUE, 0.6)
        f.rect(xs[2] + cw / 2 - 72 + j * 30, gy0 + i * 22, 26, 18, fill=col, rx=4)
# 4 model
card_body(xs[3], STONE, "KS-PAF-Net", [("slice classifier", N, BODY), ("1.83 M parameters", B, BODY),
                                       ("trained from scratch", N, BODY)], solid=True)
cx = xs[3] + 44
for k, (h, w) in enumerate(((92, 10), (74, 12), (58, 15), (46, 19), (46, 24))):
    d = h * 0.36
    f.cuboid(cx, icon_y + 60 - (h - d * 0.75) / 2, w, h, d, mix("#FFFFFF", 0.0) if False else mix(STONE, 0.55))
    cx += w + d + 8
# 5 decision
card_body(xs[4], STONE, "Patient decision", [("mean of slice p(stone)", N, BODY), ("threshold from", N, BODY),
                                              ("validation folds", N, BODY)])
heights = [20, 46, 66, 56, 28, 12, 38]
for i, hh in enumerate(heights):
    f.rect(xs[4] + 66 + i * 28, icon_y + 108 - hh, 18, hh, fill=mix(STONE, 0.1 + 0.1 * (i % 3)), rx=3)
f.path(f"M{xs[4] + 56},{icon_y + 109} H{xs[4] + cw - 56}", stroke=MUTED, sw=2)
f.path(f"M{xs[4] + 56},{icon_y + 70} H{xs[4] + cw - 56}", stroke=GOLD, sw=3, extra='stroke-dasharray="8 6"')
for i in range(4):
    f.arrow(f"M{xs[i] + cw + 4},{top + chh / 2} L{xs[i + 1] - 6},{top + chh / 2}", INK, 4.5)

# measured
f.panel(10, 494, 1720, 400, PURPLE, None, "WHAT IS MEASURED")
bw, bg, bt, bh = 404, 28, 560, 318
bx = [24 + i * (bw + bg) for i in range(4)]
items = [
    (BLUE, "Comparisons", "scale", [("6 baselines, 3 ablations", N, BODY), ("on the same folds", N, BODY)]),
    (TEAL, "Robustness", "shield", [("leave-one-hospital-out", N, BODY), ("slice budget per patient", N, BODY)]),
    (STONE, "Explainability", "img", [("Grad-CAM++ vs annotated", N, BODY), ("stone boxes; attention", N, BODY),
                                       ("reported as descriptive", N, BODY)]),
    (PURPLE, "External test", "globe", [("Islam et al. (2022)", N, BODY), ("group-aware, frozen models", N, BODY)]),
]
for x, (col, t, ic, it) in zip(bx, items):
    f.header_card(x, bt, bw, bh, col, t, None, head_h=52)
    iy = bt + 70
    if ic == "scale":
        f.icon_scale(x + bw / 2 - 60, iy, 120, col)
    elif ic == "shield":
        f.icon_shield(x + bw / 2 - 60, iy, 120, col)
    elif ic == "globe":
        f.icon_globe(x + bw / 2 - 60, iy, 120, col)
    else:
        f.image(x + bw / 2 - 62, iy - 10, 124, 124, f"{IMG}/ct_gradcam_0.png", rx=10, stroke=col, sw=3)
    f.lines(x + bw / 2, bt + 252, it, maxw=bw - 24)
# bus from pipeline to measured
by = 528
f.path(f"M{xs[4] + cw / 2},{top + chh + 4} V{by} H{bx[0] + bw / 2}", stroke=INK, sw=4.5)
for x in bx:
    f.arrow(f"M{x + bw / 2},{by} V{bt - 8}", INK, 4.5)

f.save(f"{OUT}/Fig_schematic_overview")
