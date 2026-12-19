import sys
from svgkit import *

IMG = sys.argv[1]
OUT = sys.argv[2]

f = Fig(1740, 1300)

# (a) backbone
f.panel(10, 34, 1720, 540, BLUE, "a", "KS-PAF-NET BACKBONE")
cy = 245
rows = (cy + 148, cy + 182, cy + 216)  # label rows (centre y)


def label(cx, a, b, c, w=150):
    f.text(cx, rows[0] + 10, a, BODY, "bold", maxw=w)
    f.text(cx, rows[1] + 10, b, SMALL, "normal", fill=MUTED, maxw=w)
    if c:
        f.text(cx, rows[2] + 10, c, SMALL, "normal", fill=MUTED, maxw=w)


# input slice
f.shadow(48, cy - 100, 200, 200, 14)
f.image(48, cy - 100, 200, 200, f"{IMG}/ct_stone_1.png", rx=14, stroke=BLUE, sw=3)
label(148, "Input", "1 ch", "384×384", 200)

blocks = [  # name, channels, spatial, colour
    ("Stem", 24, 192, "#4F7FA8"),
    ("Stage 1", 24, 96, BLUE),
    ("Stage 2", 32, 48, "#167A8C"),
    ("Stage 3", 64, 24, TEAL),
    ("Stage 4", 128, 24, "#6C77A8"),
    ("Stage 5", 192, 24, PURPLE),
    ("Head", 256, 24, STONE),
]
hmap = {192: 200, 96: 156, 48: 118, 24: 90}
wmap = {24: 22, 32: 28, 64: 40, 128: 56, 192: 70, 256: 84}
slot, x0 = 150, 290
prev_right = 252
centres = []
for i, (nm, ch, sp, col) in enumerate(blocks):
    h, w = hmap[sp], wmap[ch]
    d = h * 0.36
    sc = x0 + slot * i + slot / 2
    vis_w = w + d
    bx = sc - vis_w / 2
    by = cy - (h - d * 0.75) / 2
    f.arrow(f"M{prev_right + 8},{cy} L{bx - 10},{cy}", INK, 4)
    f.cuboid(bx, by, w, h, d, col)
    prev_right = bx + w + d
    centres.append((sc, by - d * 0.75))
    if nm == "Head":
        label(sc, nm, "1×1 conv", "256 ch", slot - 6)
    else:
        label(sc, nm, f"{ch} ch", f"{sp}×{sp}", slot - 6)
# GAP / FC / output
gx = 1368
f.arrow(f"M{prev_right + 8},{cy} L{gx - 10},{cy}", INK, 4)
f.cuboid(gx, cy - 26, 30, 30, 14, STONE)
label(gx + 22, "GAP", "256", "", 90)
fcx = 1500
for dy in (-34, 34):
    f.path(f"M{gx + 46},{cy - 8} L{fcx - 22},{cy + dy}", stroke=MUTED, sw=2.5)
    f.circle(fcx, cy + dy, 22, fill=mix(STONE, 0.15), stroke=darken(STONE, 0.25), sw=2.5)
label(fcx, "FC", "2", "", 90)
f.arrow(f"M{fcx + 30},{cy} L{1572},{cy}", INK, 4)
f.rect(1584, cy - 34, 132, 68, fill=f.grad(STONE, darken(STONE, 0.15)), rx=34)
f.text(1650, cy + 10, "p(stone)", BODY, "bold", fill="#FFFFFF", maxw=120)
label(1650, "Output", "slice", "probability", 140)

# Grad-CAM++ taps
for idx, txt in ((2, "Grad-CAM++ shallow"), (6, "Grad-CAM++ deep")):
    sc, top = centres[idx]
    w = f.chip(0, -100, txt, STONE, size=SMALL)  # measure only (drawn off-canvas)
    f.body.pop(); f.body.pop()
    f.path(f"M{sc},{94} L{sc},{top - 6}", stroke=STONE, sw=3, extra='stroke-dasharray="6 6"')
    f.chip(sc - w / 2, 56, txt, STONE)

# footer chips
fy = 506
chips = ("1,828,714 parameters", "total stride 16", "trained from scratch")
tot = sum(text_width(c, SMALL, "bold") + 32 for c in chips) + 2 * 20
xs = 870 - tot / 2
for s in chips:
    xs += f.chip(xs, fy, s, BLUE, solid=False) + 20

# (b) RDS block
f.panel(10, 624, 1720, 300, TEAL, "b", "RDS BLOCK")
cb = 752
f.circle(90, cb, 36, fill=mix(BLUE, 0.85), stroke=BLUE, sw=3)
f.text(90, cb + 11, "x", 34, "bold", fill=BLUE)
cards = [
    (170, BLUE, "Expand", [("1×1 conv, ×4", "normal", BODY), ("BN · ReLU", "normal", BODY)]),
    (450, TEAL, "Depthwise", [("3×3, stride s", "normal", BODY), ("BN · ReLU", "normal", BODY)]),
    (730, PURPLE, "SE gate", [("squeeze-excite", "normal", BODY), ("r = 4", "normal", BODY)]),
    (1010, BLUE, "Project", [("1×1 conv", "normal", BODY), ("BN", "normal", BODY)]),
]
prev = 90 + 36
for x, col, t, it in cards:
    f.arrow(f"M{prev + 6},{cb} L{x - 8},{cb}", INK, 4)
    f.header_card(x, cb - 76, 230, 152, col, t, it, head_h=48)
    prev = x + 230
f.arrow(f"M{prev + 6},{cb} L{1325 - 32 - 6},{cb}", INK, 4)
f.circle(1325, cb, 32, fill="#FFFFFF", stroke=INK, sw=3)
f.path(f"M{1325 - 15},{cb} H{1325 + 15} M1325,{cb - 15} V{cb + 15}", stroke=INK, sw=4)
f.arrow(f"M{1357 + 6},{cb} L{1408},{cb}", INK, 4)
f.card(1416, cb - 38, 150, 76, TEAL, [("ReLU", "bold", BODY)], solid=True)
f.arrow(f"M{1566 + 6},{cb} L{1614},{cb}", INK, 4)
f.circle(1652, cb, 36, fill=mix(BLUE, 0.85), stroke=BLUE, sw=3)
f.text(1652, cb + 11, "y", 34, "bold", fill=BLUE)
# shortcut
sy = cb + 124
f.path(f"M90,{cb + 36} V{sy} H1325", stroke=MUTED, sw=4)
f.arrow(f"M1325,{sy} V{cb + 32 + 4}", MUTED, 4)
s = "Shortcut: identity, or 1×1 conv + BN when the shape changes"
w = text_width(s, SMALL) + 40
f.rect(707 - w / 2, sy - 23, w, 46, fill="#FFFFFF", stroke=MUTED, sw=2.5, rx=23)
f.text(707, sy + 10, s, SMALL, "normal", fill=INK)

# (c) patient decision
f.panel(10, 974, 1720, 316, STONE, "c", "PATIENT-LEVEL DECISION")
cc = 1128
f.image(40, cc - 125, 250, 250, f"{IMG}/ct_stack.png")
f.arrow(f"M300,{cc} L340,{cc}", INK, 4)
f.card(350, cc - 66, 280, 132, STONE, [("KS-PAF-Net", "bold", TITLE), ("every slice", "normal", SMALL),
                                        ("shared weights", "normal", SMALL)], solid=True)
f.arrow(f"M636,{cc} L676,{cc}", INK, 4)
# per-slice probability card with mini bars
bxx, bw = 686, 250
f.shadow(bxx, cc - 62, bw, 124, 16)
f.rect(bxx, cc - 62, bw, 124, fill=f.grad("#FFFFFF", mix(STONE, 0.88)), stroke=STONE, sw=2.5, rx=16)
heights = [22, 48, 66, 58, 30, 14, 40]
for i, hh in enumerate(heights):
    bx_ = bxx + 40 + i * 25
    f.rect(bx_, cc + 4 - hh, 16, hh, fill=mix(STONE, 0.1 + 0.08 * (i % 3)), rx=3)
f.path(f"M{bxx + 30},{cc + 5} H{bxx + bw - 30}", stroke=MUTED, sw=2)
f.text(bxx + bw / 2, cc + 42, "p(stone) per slice", SMALL, "normal", maxw=bw - 20)
f.arrow(f"M{bxx + bw + 6},{cc} L{bxx + bw + 46},{cc}", INK, 4)
f.card(988, cc - 62, 262, 124, STONE, [("Mean rule", "bold", TITLE), ("average over slices", "normal", SMALL)])
f.arrow(f"M1256,{cc} L1292,{cc}", INK, 4)
# decision diamond
dx, dw, dh = 1302, 180, 140
f.path(f"M{dx},{cc} L{dx + dw / 2},{cc - dh / 2} L{dx + dw},{cc} L{dx + dw / 2},{cc + dh / 2} Z",
       fill=f.grad(mix(GOLD, 0.55), mix(GOLD, 0.8)), stroke=darken(GOLD, 0.15), sw=2.5)
f.lines(dx + dw / 2, cc, [("mean ≥ t ?", "bold", BODY)], maxw=150)
tchip = "t: set on validation folds"
w = text_width(tchip, SMALL) + 32
f.rect(dx + dw / 2 - 70 - w / 2, cc + dh / 2 + 14, w, 42, fill="#FFFFFF", stroke=darken(GOLD, 0.15), sw=2, rx=21)
f.text(dx + dw / 2 - 70, cc + dh / 2 + 45, tchip, SMALL, "normal")
# outcomes
f.arrow(f"M{dx + dw / 2 + 40},{cc - 50} Q{dx + dw + 30},{cc - 80} {1508},{cc - 74}", STONE, 4)
f.arrow(f"M{dx + dw / 2 + 40},{cc + 50} Q{dx + dw + 30},{cc + 80} {1508},{cc + 74}", BLUE, 4)
f.card(1518, cc - 110, 200, 72, STONE, [("yes: stone", "bold", BODY)], solid=True)
f.card(1518, cc + 38, 200, 72, BLUE, [("no: no stone", "bold", BODY)], solid=True)

f.save(f"{OUT}/Fig_schematic_architecture")
