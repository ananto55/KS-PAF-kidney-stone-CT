import sys
from svgkit import *

IMG = sys.argv[1]
OUT = sys.argv[2]

f = Fig(1740, 1172)

# (a) leakage audit
f.panel(10, 34, 1720, 618, TEAL, "a", "LEAKAGE AUDIT")
cw, ch, gap, top = 258, 238, 28, 82
xs = [26 + i * (cw + gap) for i in range(6)]
B, N = "bold", "normal"
cards = [
    (BLUE, "Development set", [("3 hospitals", N, BODY), ("201 patients", N, BODY), ("3,364 CT slices", B, BODY)]),
    (TEAL, "Exact duplicates", [("MD5 hash", N, BODY), ("154 pairs", B, BODY), ("across patients", N, BODY)]),
    (TEAL, "Near duplicates", [("pHash dist. ≤ 6", N, BODY), ("and SSIM ≥ 0.95", N, BODY), ("191 more pairs", B, BODY)]),
    (TEAL, "Patient clusters", [("172 clusters", B, BODY), ("19 multi-patient", N, BODY), ("(47 patients)", N, BODY)]),
    (GOLD, "Label conflicts", [("110 conflicting", N, BODY), ("pairs", N, BODY), ("97 images", B, BODY), ("removed", B, BODY)]),
]
for x, (col, t, it) in zip(xs, cards):
    f.header_card(x, top, cw, ch, col, t, it, head_h=50, title_size=29.5)
# cohort (solid)
x = xs[5]
f.shadow(x, top, cw, ch, 16)
f.rect(x, top, cw, ch, fill=f.grad(STONE, darken(STONE, 0.15)), stroke=darken(STONE, 0.2), sw=2.5, rx=16)
f.lines(x + cw / 2, top + ch / 2, [("Analysis cohort", B, 29.5, "#FFFFFF"), ("", N, 12),
                                   ("200 patients", B, 36, "#FFFFFF"), ("3,267 slices", N, BODY, "#FFFFFF")], maxw=cw - 20)
for i in range(5):
    a = xs[i] + cw + 5
    f.arrow(f"M{a},{top + ch / 2} L{xs[i + 1] - 7},{top + ch / 2}", INK, 4.5)

# example row
ey = 372
f.rect(26, ey, 1040, 262, fill="#FFFFFF", stroke=mix(TEAL, 0.4), sw=2, rx=16)
img = 222
ix = 46
for k, (fn, lab, col) in enumerate((("dup0_0.png", "P087 · stone", STONE), ("dup0_1.png", "P070 · no stone", BLUE))):
    xx = ix + k * (img + 74)
    f.image(xx, ey + 20, img, img, f"{IMG}/{fn}", rx=10)
    f.rect(xx, ey + 20 + img - 40, img, 40, fill=col, opacity=0.92, rx=0)
    f.text(xx + img / 2, ey + 20 + img - 11, lab, 28.5, B, fill="#FFFFFF", maxw=img - 8)
    f.rect(xx, ey + 20, img, img, stroke=col, sw=3, rx=10)
f.text(ix + img + 37, ey + 20 + img / 2 + 16, "=", 48, B, fill=INK)
tx = ix + 2 * img + 74 + 34
f.text(tx, ey + 78, "Example caught by the audit", TITLE, B, "start", INK)
f.text(tx, ey + 128, "byte-identical slice (same MD5)", BODY, N, "start", INK)
f.text(tx, ey + 170, "filed under two patients", BODY, N, "start", INK)
f.text(tx, ey + 212, "with opposite labels", BODY, B, "start", STONE)

# sensitivity check
sx = 1090
f.header_card(sx, ey, 1714 - sx, 262, MUTED, "Sensitivity check",
              [("Hamming 0–10 × SSIM 0.90 / 0.95 / 0.98", N, BODY),
               ("pairs inside one patient are expected,", N, BODY), ("not counted as leakage", N, BODY)],
              head_h=50, tint=0.93)

# (b) cluster-disjoint CV
f.panel(10, 710, 1720, 450, BLUE, "b", "CLUSTER-DISJOINT 5-FOLD CROSS-VALIDATION")
gx, gw = 196, 960
seg = gw / 5
hy = 754
for j in range(5):
    f.rect(gx + j * seg + 4, hy, seg - 8, 40, fill=mix(BLUE, 0.85), rx=20)
    f.text(gx + j * seg + seg / 2, hy + 29, f"group {j + 1}", SMALL, N, fill=BLUE, maxw=seg - 16)
ry, rh, rg = 814, 56, 12
for i in range(5):
    y = ry + i * (rh + rg)
    f.rect(40, y, 140, rh, fill=BLUE, rx=rh / 2)
    f.text(110, y + rh / 2 + 10, f"Fold {i + 1}", BODY, B, fill="#FFFFFF")
    # training region = all non-test segments; last 15 % of it is validation
    train_segs = [j for j in range(5) if j != i]
    val_w = 0.15 * 4 * seg
    for j in range(5):
        x = gx + j * seg + 4
        if j == i:
            f.rect(x, y, seg - 8, rh, fill=f.grad(STONE, darken(STONE, 0.12)), rx=10)
            f.text(x + (seg - 8) / 2, y + rh / 2 + 10, "test", BODY, B, fill="#FFFFFF")
        else:
            f.rect(x, y, seg - 8, rh, fill=mix(BLUE, 0.72), rx=10)
    # validation slice inside the last training segment
    lj = train_segs[-1]
    vx = gx + lj * seg + 4 + (seg - 8) - val_w
    f.rect(vx, y, val_w, rh, fill=f.grad(TEAL, darken(TEAL, 0.1)), rx=10)
    f.text(vx + val_w / 2, y + rh / 2 + 10, "val", BODY, B, fill="#FFFFFF")
# legend + notes card
lx, ly, lw, lh = 1180, 754, 532, 384
f.shadow(lx, ly, lw, lh, 16)
f.rect(lx, ly, lw, lh, fill="#FFFFFF", stroke=mix(BLUE, 0.4), sw=2, rx=16)
for k, (col, lab) in enumerate(((STONE, "test fold"), (mix(BLUE, 0.72), "training"), (TEAL, "validation"))):
    yy = ly + 28 + k * 50
    f.rect(lx + 28, yy, 54, 34, fill=col, rx=8)
    f.text(lx + 100, yy + 27, lab, BODY, N, "start")
f.path(f"M{lx + 24},{ly + 186} H{lx + lw - 24}", stroke=mix(BLUE, 0.6), sw=2)
notes = ["folds are built from whole clusters", "validation: 15% of training clusters",
         "seeds 0, 1, 2: every patient is", "tested exactly once per seed"]
for k, s in enumerate(notes):
    yy = ly + 230 + k * 42
    if k != 3:
        f.circle(lx + 40, yy - 9, 7, fill=BLUE)
    f.text(lx + 60, yy, s, BODY, N, "start", maxw=lw - 80)

f.save(f"{OUT}/Fig_schematic_audit_cv")
