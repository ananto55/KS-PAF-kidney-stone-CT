"""Small SVG drawing kit for the KS-PAF journal schematics."""
import base64
import io
from xml.sax.saxutils import escape

from PIL import Image, ImageFont

FONT = "Liberation Sans"
FONT_FILES = {
    "normal": "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "bold": "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
}
INK = "#1F2A36"
MUTED = "#5B6573"
BLUE = "#0F5F8C"
TEAL = "#2A9D8F"
PURPLE = "#8E6BB0"
STONE = "#C8553D"
GREY = "#6B6B6B"
GOLD = "#D99A2B"

BODY = 29
TITLE = 31
SMALL = 28.5  # never below 8 pt (28.2)


def mix(c, a):
    """Blend hex colour c with white; a=0 gives c, a=1 gives white."""
    c = c.lstrip("#")
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    f = lambda v: round(v + (255 - v) * a)
    return "#%02X%02X%02X" % (f(r), f(g), f(b))


def darken(c, a):
    c = c.lstrip("#")
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    f = lambda v: round(v * (1 - a))
    return "#%02X%02X%02X" % (f(r), f(g), f(b))


_fonts = {}


def text_width(s, size, weight="normal"):
    key = (weight, round(size * 10))
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(FONT_FILES[weight], int(size * 10))
    return _fonts[key].getlength(s) / 10.0


class Fig:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.defs = []
        self.body = []
        self.warnings = []
        self._ids = 0
        self._markers = {}

    def uid(self, p="id"):
        self._ids += 1
        return f"{p}{self._ids}"

    # primitives
    def add(self, s):
        self.body.append(s)

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=0, rx=0, opacity=1, dash=None, extra=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"{d} {extra}/>')

    def grad(self, c1, c2, vertical=True):
        gid = self.uid("g")
        x2, y2 = ("0", "1") if vertical else ("1", "0")
        self.defs.append(f'<linearGradient id="{gid}" x1="0" y1="0" x2="{x2}" y2="{y2}">'
                         f'<stop offset="0" stop-color="{c1}"/><stop offset="1" stop-color="{c2}"/></linearGradient>')
        return f"url(#{gid})"

    def path(self, d, fill="none", stroke=INK, sw=3, extra=""):
        self.add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
                 f'stroke-linejoin="round" stroke-linecap="round" {extra}/>')

    def circle(self, cx, cy, r, fill="none", stroke="none", sw=0):
        self.add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def text(self, x, y, s, size=BODY, weight="normal", anchor="middle", fill=INK, spacing=0, maxw=None):
        if maxw is not None and text_width(s, size, weight) + spacing * len(s) > maxw:
            self.warnings.append(f"text too wide ({text_width(s, size, weight):.0f} > {maxw:.0f}): {s!r}")
        ls = f' letter-spacing="{spacing}"' if spacing else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
                 f'font-weight="{weight}" text-anchor="{anchor}" fill="{fill}"{ls}>{escape(s)}</text>')

    def lines(self, cx, cy, items, maxw, lh=1.3, color=INK):
        """Centred block of lines."""
        hs = [it[2] * lh for it in items]
        top = cy - sum(hs) / 2
        y = top
        for it, h in zip(items, hs):
            s, wt, sz = it[0], it[1], it[2]
            col = it[3] if len(it) > 3 else color
            self.text(cx, y + h * 0.5 + sz * 0.35, s, sz, wt, "middle", col, maxw=maxw)
            y += h

    def image(self, x, y, w, h, png_path, rx=0, stroke=None, sw=0):
        im = Image.open(png_path)
        buf = io.BytesIO()
        im.save(buf, "PNG")
        data = base64.b64encode(buf.getvalue()).decode()
        clip = ""
        if rx:
            cid = self.uid("c")
            self.defs.append(f'<clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}"/></clipPath>')
            clip = f' clip-path="url(#{cid})"'
        self.add(f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice"'
                 f' xlink:href="data:image/png;base64,{data}"{clip}/>')
        if stroke:
            self.rect(x, y, w, h, stroke=stroke, sw=sw, rx=rx)

    def marker(self, color):
        if color not in self._markers:
            mid = self.uid("m")
            self.defs.append(
                f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="4.2" markerHeight="4.2" '
                f'orient="auto" markerUnits="strokeWidth"><path d="M0,0.6 L10,5 L0,9.4 L2.6,5 Z" fill="{color}"/></marker>')
            self._markers[color] = mid
        return self._markers[color]

    def arrow(self, d, color=INK, sw=4.5, dash=None):
        m = self.marker(color)
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round" '
                 f'stroke-linejoin="round" marker-end="url(#{m})"{ds}/>')

    # composites
    def shadow(self, x, y, w, h, rx):
        self.rect(x + 3, y + 5, w, h, fill="#1F2A36", rx=rx, opacity=0.10)

    def card(self, x, y, w, h, color, items, rx=16, tint=0.88, shadow=True, stroke_w=2.5, solid=False):
        """Rounded card with a soft vertical gradient. items as in lines()."""
        if shadow:
            self.shadow(x, y, w, h, rx)
        if solid:
            fill = self.grad(mix(color, 0.0), darken(color, 0.12))
            stroke = darken(color, 0.2)
        else:
            fill = self.grad(mix(color, tint + (1 - tint) * 0.55), mix(color, tint))
            stroke = color
        self.rect(x, y, w, h, fill=fill, stroke=stroke, sw=stroke_w, rx=rx)
        col = "#FFFFFF" if solid else INK
        self.lines(x + w / 2, y + h / 2, items, maxw=w - 24, color=col)

    def header_card(self, x, y, w, h, color, title, items, rx=16, head_h=50, tint=0.9, title_size=TITLE):
        """Card with a coloured title band and light body."""
        self.shadow(x, y, w, h, rx)
        self.rect(x, y, w, h, fill=mix(color, tint), stroke=color, sw=2.5, rx=rx)
        # title band: rounded top only
        hp = (f"M{x},{y + head_h} L{x},{y + rx} Q{x},{y} {x + rx},{y} L{x + w - rx},{y} "
              f"Q{x + w},{y} {x + w},{y + rx} L{x + w},{y + head_h} Z")
        self.path(hp, fill=self.grad(color, darken(color, 0.12)), stroke=color, sw=2.5)
        self.text(x + w / 2, y + head_h / 2 + title_size * 0.35, title, title_size, "bold", fill="#FFFFFF", maxw=w - 20)
        if items:
            self.lines(x + w / 2, y + head_h + (h - head_h) / 2, items, maxw=w - 24)

    def panel(self, x, y, w, h, color, letter, label, tint=0.955):
        """Large panel: light tint, thin border, tab with panel letter and section label."""
        self.rect(x, y, w, h, fill=mix(color, tint), stroke=mix(color, 0.45), sw=2, rx=22)
        tw = text_width(label, SMALL, "bold") + 1.6 * len(label) + 96
        if letter:
            self.rect(x + 18, y - 24, tw, 48, fill=color, rx=24)
            self.circle(x + 18 + 26, y, 17, fill="#FFFFFF")
            self.text(x + 18 + 26, y + 10, letter, 29, "bold", fill=color)
            self.text(x + 18 + 54, y + 10, label, SMALL, "bold", "start", "#FFFFFF", spacing=1.6)
        else:
            self.rect(x + 18, y - 24, tw - 46, 48, fill=color, rx=24)
            self.text(x + 18 + 22, y + 10, label, SMALL, "bold", "start", "#FFFFFF", spacing=1.6)

    def chip(self, x, y, s, color, size=SMALL, weight="bold", pad=16, h=44, solid=True):
        w = text_width(s, size, weight) + 2 * pad
        if solid:
            self.rect(x, y, w, h, fill=color, rx=h / 2)
            self.text(x + w / 2, y + h / 2 + size * 0.35, s, size, weight, fill="#FFFFFF")
        else:
            self.rect(x, y, w, h, fill="#FFFFFF", stroke=color, sw=2.5, rx=h / 2)
            self.text(x + w / 2, y + h / 2 + size * 0.35, s, size, weight, fill=color)
        return w

    def cuboid(self, x, y, w, h, d, color):
        """Pseudo-3D block. (x,y) = top-left of front face; d = depth offset (up-right)."""
        front = self.grad(mix(color, 0.15), darken(color, 0.05))
        top = mix(color, 0.45)
        side = darken(color, 0.22)
        sc = darken(color, 0.35)
        self.path(f"M{x},{y} L{x + d},{y - d * 0.75} L{x + w + d},{y - d * 0.75} L{x + w},{y} Z", fill=top, stroke=sc, sw=1.6)
        self.path(f"M{x + w},{y} L{x + w + d},{y - d * 0.75} L{x + w + d},{y + h - d * 0.75} L{x + w},{y + h} Z",
                  fill=side, stroke=sc, sw=1.6)
        self.rect(x, y, w, h, fill=front, stroke=sc, sw=1.6)

    # icons (drawn in a 100x100 box at x,y scaled by s)
    def icon_hospital(self, x, y, s, color):
        k = s / 100
        self.rect(x + 10 * k, y + 25 * k, 80 * k, 70 * k, fill="#FFFFFF", stroke=color, sw=4, rx=6 * k)
        self.rect(x + 40 * k, y + 5 * k, 20 * k, 50 * k, fill=color, rx=3 * k)
        self.rect(x + 25 * k, y + 20 * k, 50 * k, 20 * k, fill=color, rx=3 * k)
        self.rect(x + 40 * k, y + 68 * k, 20 * k, 27 * k, fill=color)

    def icon_db(self, x, y, s, color):
        k = s / 100
        for i, yy in enumerate((70, 45, 20)):
            self.path(f"M{x + 15 * k},{y + yy * k} v{18 * k} a{35 * k},{10 * k} 0 0 0 {70 * k},0 v{-18 * k}",
                      fill=mix(color, 0.3 + 0.15 * i), stroke=color, sw=3)
            self.add(f'<ellipse cx="{x + 50 * k}" cy="{y + yy * k}" rx="{35 * k}" ry="{10 * k}" fill="{mix(color, 0.7)}" '
                     f'stroke="{color}" stroke-width="3"/>')

    def icon_magnifier(self, x, y, s, color):
        k = s / 100
        self.circle(x + 42 * k, y + 42 * k, 28 * k, fill="#FFFFFF", stroke=color, sw=7)
        self.path(f"M{x + 62 * k},{y + 62 * k} L{x + 90 * k},{y + 90 * k}", stroke=color, sw=11)

    def icon_lock(self, x, y, s, color):
        k = s / 100
        self.path(f"M{x + 30 * k},{y + 45 * k} v{-15 * k} a{20 * k},{20 * k} 0 0 1 {40 * k},0 v{15 * k}",
                  stroke=color, sw=8)
        self.rect(x + 18 * k, y + 45 * k, 64 * k, 48 * k, fill=color, rx=8 * k)
        self.circle(x + 50 * k, y + 66 * k, 7 * k, fill="#FFFFFF")

    def icon_scale(self, x, y, s, color):  # comparison
        k = s / 100
        self.path(f"M{x + 50 * k},{y + 12 * k} V{y + 88 * k} M{x + 30 * k},{y + 88 * k} H{x + 70 * k} "
                  f"M{x + 15 * k},{y + 25 * k} H{x + 85 * k}", stroke=color, sw=6)
        for cx in (15, 85):
            self.path(f"M{x + (cx - 13) * k},{y + 55 * k} L{x + cx * k},{y + 25 * k} L{x + (cx + 13) * k},{y + 55 * k} "
                      f"a{13 * k},{6 * k} 0 0 1 {-26 * k},0", fill=mix(color, 0.6), stroke=color, sw=4)

    def icon_shield(self, x, y, s, color):  # robustness
        k = s / 100
        self.path(f"M{x + 50 * k},{y + 8 * k} L{x + 85 * k},{y + 22 * k} V{y + 50 * k} "
                  f"Q{x + 85 * k},{y + 80 * k} {x + 50 * k},{y + 94 * k} Q{x + 15 * k},{y + 80 * k} {x + 15 * k},{y + 50 * k} "
                  f"V{y + 22 * k} Z", fill=mix(color, 0.55), stroke=color, sw=5)
        self.path(f"M{x + 33 * k},{y + 52 * k} L{x + 46 * k},{y + 65 * k} L{x + 69 * k},{y + 38 * k}", stroke=color, sw=8)

    def icon_eye(self, x, y, s, color):
        k = s / 100
        self.path(f"M{x + 6 * k},{y + 50 * k} Q{x + 50 * k},{y + 5 * k} {x + 94 * k},{y + 50 * k} "
                  f"Q{x + 50 * k},{y + 95 * k} {x + 6 * k},{y + 50 * k} Z", fill="#FFFFFF", stroke=color, sw=5)
        self.circle(x + 50 * k, y + 50 * k, 17 * k, fill=color)
        self.circle(x + 56 * k, y + 44 * k, 5 * k, fill="#FFFFFF")

    def icon_globe(self, x, y, s, color):  # external
        k = s / 100
        self.circle(x + 50 * k, y + 50 * k, 40 * k, fill=mix(color, 0.75), stroke=color, sw=5)
        self.add(f'<ellipse cx="{x + 50 * k}" cy="{y + 50 * k}" rx="{17 * k}" ry="{40 * k}" fill="none" '
                 f'stroke="{color}" stroke-width="4"/>')
        self.path(f"M{x + 10 * k},{y + 50 * k} H{x + 90 * k} M{x + 18 * k},{y + 30 * k} H{x + 82 * k} "
                  f"M{x + 18 * k},{y + 70 * k} H{x + 82 * k}", stroke=color, sw=4)

    # output
    def svg(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'width="{self.w / 10}mm" height="{self.h / 10}mm" viewBox="0 0 {self.w} {self.h}">'
                f'<defs>{"".join(self.defs)}</defs><rect width="{self.w}" height="{self.h}" fill="#FFFFFF"/>'
                f'{"".join(self.body)}</svg>')

    def save(self, stem):
        import cairosvg
        s = self.svg()
        open(stem + ".svg", "w").write(s)
        cairosvg.svg2pdf(bytestring=s.encode(), write_to=stem + ".pdf")
        # 600 dpi at print size
        cairosvg.svg2png(bytestring=s.encode(), write_to=stem + ".png", output_width=round(self.w / 254 * 600))
        for wmsg in self.warnings:
            print("WARN", stem, wmsg)
