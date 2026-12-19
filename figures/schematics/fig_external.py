import sys
from svgkit import *

IMG = sys.argv[1]
OUT = sys.argv[2]
B, N = "bold", "normal"

f = Fig(1740, 800)

# (a) internal models
f.panel(10, 34, 440, 750, BLUE, "a", "INTERNAL MODELS")
mx, my, mw, mh = 36, 92, 388, 400
f.header_card(mx, my, mw, mh, BLUE, "Frozen models", None, head_h=52)
f.icon_lock(mx + mw / 2 - 50, my + 72, 100, BLUE)
f.lines(mx + mw / 2, my + 290, [("15 fold models", B, TITLE), ("3 seeds × 5 folds", N, BODY),
                                ("from the 200-patient", N, BODY), ("development cohort", N, BODY)], maxw=mw - 24)
f.header_card(mx, my + 432, mw, 230, GREY, "Thresholds", [("set on internal", N, BODY), ("validation folds", N, BODY),
                                                          ("no re-tuning", B, BODY)], head_h=52, tint=0.92)

# (b) external test
f.panel(480, 34, 1250, 750, PURPLE, "b", "EXTERNAL TEST SET")
cw, gap, cy0, chh = 368, 48, 92, 400
xs = [508 + i * (cw + gap) for i in range(3)]
# card 1: data
f.header_card(xs[0], cy0, cw, chh, BLUE, "Islam et al. (2022)", None, head_h=52)
f.image(xs[0] + cw / 2 - 85, cy0 + 70, 170, 170, f"{IMG}/ext0_1.png", rx=12, stroke=BLUE, sw=3)
f.lines(xs[0] + cw / 2, cy0 + 318, [("4,130 axial CT slices", B, BODY), ("856 stone · 3,274 normal", N, BODY)],
        maxw=cw - 24)
# card 2: grouping
f.header_card(xs[1], cy0, cw, chh, TEAL, "Scan-run grouping", None, head_h=52)
# little stacks of slices = acquisitions
for k, col in enumerate((STONE, STONE, BLUE)):
    bx = xs[1] + 52 + k * 85
    for j in range(3):
        f.rect(bx + 8 * j, cy0 + 90 + 8 * (2 - j), 56, 56, fill=mix(col, 0.25 + 0.2 * (2 - j)), stroke="#FFFFFF", sw=2,
               rx=6)
f.text(xs[1] + cw - 34, cy0 + 150, "…", 40, B, fill=MUTED)
f.lines(xs[1] + cw / 2, cy0 + 282, [("dHash rule", N, BODY), ("63 acquisitions", B, BODY),
                                    ("38 stone · 25 normal", N, BODY), ("checked against Uçar et al.", N, SMALL, MUTED)],
        maxw=cw - 24)
# card 3: audit
f.header_card(xs[2], cy0, cw, chh, TEAL, "Leakage audit", None, head_h=52)
im = 120
for k, fn in enumerate(("ext0_0.png", "ext0_1.png")):
    f.image(xs[2] + 40 + k * (im + 32), cy0 + 68, im, im, f"{IMG}/{fn}", rx=10, stroke=TEAL, sw=2.5)
f.text(xs[2] + 40 + im + 16, cy0 + 68 + im / 2 + 14, "≈", 40, B, fill=TEAL)
f.lines(xs[2] + cw / 2, cy0 + 294, [("pHash + SSIM, all pairs", N, BODY), ("107 duplicates", B, BODY),
                                    ("across acquisitions", N, BODY), ("58 clusters", N, BODY), ("0 label conflicts", N, BODY)],
        maxw=cw - 20)
for i in range(2):
    f.arrow(f"M{xs[i] + cw + 6},{cy0 + chh / 2} L{xs[i + 1] - 8},{cy0 + chh / 2}", INK, 4.5)

# evaluation
ey, eh = 560, 150
ex0, ex1 = 508, 1702
f.arrow(f"M{xs[2] + cw / 2},{cy0 + chh + 6} L{xs[2] + cw / 2},{ey - 8}", INK, 4.5)
f.shadow(ex0, ey, ex1 - ex0, eh, 18)
f.rect(ex0, ey, ex1 - ex0, eh, fill=f.grad(PURPLE, darken(PURPLE, 0.15)), stroke=darken(PURPLE, 0.2), sw=2.5, rx=18)
f.icon_magnifier(ex0 + 30, ey + 30, 90, "#FFFFFF")
f.lines((ex0 + ex1) / 2 + 40, ey + eh / 2,
        [("Group-aware evaluation", B, 33, "#FFFFFF"),
         ("slice level and acquisition level (mean rule)", N, BODY, "#FFFFFF"),
         ("95% CI resampled over the 58 audit-merged clusters", N, BODY, "#FFFFFF")], maxw=1000)
# frozen models cross into evaluation
f.arrow(f"M{mx + mw / 2},{my + mh + 4} L{mx + mw / 2},{my + 432 - 6}", INK, 4.5)
f.arrow(f"M{mx + mw + 6},{ey + eh / 2} L{ex0 - 8},{ey + eh / 2}", BLUE, 5)
# rule chip
s = "No external image is used for training, tuning or thresholds"
w = text_width(s, BODY, B) + 44
f.rect((ex0 + ex1) / 2 - w / 2, 730, w, 46, fill="#FFFFFF", stroke=PURPLE, sw=2.5, rx=23)
f.text((ex0 + ex1) / 2, 762, s, BODY, B, fill=PURPLE)

f.save(f"{OUT}/Fig_schematic_external")
