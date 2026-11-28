"""Writes the app's icon and its menu bar glyph. The icon, app/icon/eremite.svg,
is a lantern in a fine line on a white tile with smooth corners. Each corner is
a quarter of a superellipse whose curvature eases to zero where it meets the
straight edge, as in macOS icons. The glyph, app/icon/menu-bar.svg, is the same
lantern alone, in black, which macOS tints as the menu bar's text, with a line
thick enough for the menu bar. Usage: make_icon.py ICON.svg GLYPH.svg"""

import math
import sys

# How far a smooth corner reaches along each edge, per unit of the circular
# radius that it replaces (Apple's continuous corners reach this far).
CORNER_REACH = 1.52866483
# The cubic curves drawn for each corner.
CORNER_STEPS = 12


def find_exponent(radius, reach):
    """Returns the superellipse exponent whose corner, reaching `reach`,
    passes its 45-degree point where a circle of `radius` would."""
    offset = radius * (1 - 1 / math.sqrt(2))
    return -1 / math.log2(1 - offset / reach)


def list_corner_points(center, signs, reach, exponent, angles):
    """Returns the points of one corner, from its first angle to its last."""
    (cx, cy), (sx, sy), (start, end) = center, signs, angles
    points = []
    for step in range(CORNER_STEPS + 1):
        angle = start + (end - start) * step / CORNER_STEPS
        c, s = math.cos(angle), math.sin(angle)
        scale = (abs(c) ** exponent + abs(s) ** exponent) ** (-1 / exponent)
        points.append((cx + sx * reach * scale * c, cy + sy * reach * scale * s))
    return points


def write_corner(points, entering, leaving):
    """Returns the cubic curves through `points`, tangent to the straight
    edge `entering` at the first point and to `leaving` at the last."""
    last = len(points) - 1

    def tangent(i):
        if i == 0:
            length = math.dist(points[1], points[0])
            return (entering[0] * length, entering[1] * length)
        if i == last:
            length = math.dist(points[last], points[last - 1])
            return (leaving[0] * length, leaving[1] * length)
        return (
            (points[i + 1][0] - points[i - 1][0]) / 2,
            (points[i + 1][1] - points[i - 1][1]) / 2,
        )

    curves = []
    for i in range(last):
        (x0, y0), (x1, y1) = points[i], points[i + 1]
        (t0x, t0y), (t1x, t1y) = tangent(i), tangent(i + 1)
        curves.append(
            f"C{x0 + t0x / 3:.2f} {y0 + t0y / 3:.2f} "
            f"{x1 - t1x / 3:.2f} {y1 - t1y / 3:.2f} {x1:.2f} {y1:.2f}"
        )
    return " ".join(curves)


def write_smooth_square(x, y, side, radius):
    """Returns the path of a square at (x, y) whose corners look as round as
    circles of `radius`, but smooth."""
    reach = min(CORNER_REACH * radius, side / 2)
    exponent = find_exponent(radius, reach)
    far = x + side, y + side
    right, down, left, up = (1, 0), (0, 1), (-1, 0), (0, -1)
    quarter = math.pi / 2
    corners = [
        ((far[0] - reach, y + reach), (1, -1), (quarter, 0), right, down),
        ((far[0] - reach, far[1] - reach), (1, 1), (0, quarter), down, left),
        ((x + reach, far[1] - reach), (-1, 1), (quarter, 0), left, up),
        ((x + reach, y + reach), (-1, -1), (0, quarter), up, right),
    ]
    parts = [f"M{x + reach:.2f} {y:.2f}"]
    for center, signs, angles, entering, leaving in corners:
        points = list_corner_points(center, signs, reach, exponent, angles)
        parts.append(f"L{points[0][0]:.2f} {points[0][1]:.2f}")
        parts.append(write_corner(points, entering, leaving))
    parts.append("Z")
    return " ".join(parts)


def write_number(value):
    """Returns `value` for a path, to two decimals and without trailing
    zeros."""
    return f"{round(value, 2):g}"


def write_drop(drop, place):
    """Returns the path of a drop: `drop` gives its tip, the two control
    points and the end of the curve down its right side, and the radius of
    its round bottom, on the icon's canvas, as offsets from the lantern's
    middle; its left side mirrors the right. `place` maps a point of the
    canvas to the drawing's."""
    tip, first, second, end, radius = drop
    points = [
        place(0, tip),
        place(first[0], first[1]),
        place(second[0], second[1]),
        place(end[0], end[1]),
        place(-end[0], end[1]),
        place(-second[0], second[1]),
        place(-first[0], first[1]),
    ]
    scale = place(1, 0)[0] - place(0, 0)[0]
    (tx, ty), (ax, ay), (bx, by), (ex, ey), (lx, ly), (cx, cy), (dx, dy) = [
        (write_number(x), write_number(y)) for x, y in points
    ]
    r = write_number(radius * scale)
    return (
        f"M{tx} {ty} C{ax} {ay} {bx} {by} {ex} {ey} A{r} {r} 0 0 1 {lx} {ly} "
        f"C{cx} {cy} {dx} {dy} {tx} {ty} Z"
    )


# The icon's canvas, 1024 pixels square, and the lantern's middle across it.
CANVAS = 1024
MIDDLE = CANVAS / 2
# The lantern on the canvas: its line, the ring on top, its glass (a square
# with corners as round as circles of GLASS_RADIUS) and its foot.
LINE = 22
RING_Y = 346
RING_RADIUS = 26
GLASS_LEFT, GLASS_TOP, GLASS_SIDE, GLASS_RADIUS = 372, 384, 280, 60
FOOT_Y, FOOT_HALF = 704, 172
# The flame in the middle of the glass, and its white core: each a drop.
FLAME = (450, (29, 493), (47, 522), (47, 551), 47)
CORE = (504, (13, 523), (22, 536), (22, 554), 22)

# The tile: macOS's icon grid puts an 824-pixel square in the middle of the
# 1024-pixel canvas, with corners as round as circles of 185 pixels.
TILE = write_smooth_square(100, 100, 824, 185)
GLASS = write_smooth_square(GLASS_LEFT, GLASS_TOP, GLASS_SIDE, GLASS_RADIUS)


def place_on_canvas(x, y):
    """Returns the canvas point of an offset `x` from the lantern's middle
    and a height `y`."""
    return (MIDDLE + x, y)


# The icon: the tile, then the lantern's ring, glass and foot in the accent,
# then its flame in gold with a white core.
ICON = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
  <!-- The tile: a macOS icon's 824-pixel square with smooth corners, white, with a faint edge. -->
  <path d="{TILE}" fill="#FFFFFF" stroke="#000000" stroke-opacity="0.08" stroke-width="3"/>
  <!-- The lantern in a fine line: its ring, its glass as a square with smooth corners, a line for its foot. -->
  <g fill="none" stroke="#1C3F94" stroke-width="{LINE}" stroke-linecap="round" stroke-linejoin="round">
    <circle cx="{MIDDLE:g}" cy="{RING_Y}" r="{RING_RADIUS}"/>
    <path d="{GLASS}"/>
    <path d="M{MIDDLE - FOOT_HALF:g} {FOOT_Y} H{MIDDLE + FOOT_HALF:g}"/>
  </g>
  <!-- The flame, in the middle of the glass. -->
  <path d="{write_drop(FLAME, place_on_canvas)}" fill="#E9A23B"/>
  <!-- The flame's white core. -->
  <path d="{write_drop(CORE, place_on_canvas)}" fill="#FFFFFF"/>
</svg>
"""

# The glyph's square, in points: the size of a glyph in macOS's menu bar.
GLYPH_SIDE = 18
# The glyph's line, in points: as thick as the design canvas's glyph, so
# that it shows at the menu bar's size, where the icon's line would not.
GLYPH_LINE = 1.4
# The ring's radius, in points: wider than the icon's in proportion, so that
# its hole shows.
GLYPH_RING_RADIUS = 1.5
# The room above the ring and below the foot, in points.
GLYPH_MARGIN = 0.6
# How far the icon's ring reaches into its glass's line, and the gap between
# the glass and the foot, each in lines: the glyph keeps both in its line.
RING_OVERLAP = (GLASS_TOP - RING_Y - RING_RADIUS) / LINE
FOOT_GAP = (FOOT_Y - GLASS_TOP - GLASS_SIDE - LINE) / LINE

# The glyph's lantern, from the top down: the ring under the margin, the
# glass where the ring overlaps it as the icon's does, and the foot above the
# bottom margin, its gap to the glass as the icon's. The glass fills what is
# left, and sets the scale of the rest.
GLYPH_RING_Y = GLYPH_MARGIN + GLYPH_LINE / 2 + GLYPH_RING_RADIUS
GLYPH_GLASS_TOP = GLYPH_RING_Y + GLYPH_RING_RADIUS + RING_OVERLAP * GLYPH_LINE
GLYPH_FOOT_Y = GLYPH_SIDE - GLYPH_MARGIN - GLYPH_LINE / 2
GLYPH_GLASS_SIDE = GLYPH_FOOT_Y - GLYPH_LINE * (1 + FOOT_GAP) - GLYPH_GLASS_TOP
GLYPH_SCALE = GLYPH_GLASS_SIDE / GLASS_SIDE
GLYPH_GLASS = write_smooth_square(
    (GLYPH_SIDE - GLYPH_GLASS_SIDE) / 2,
    GLYPH_GLASS_TOP,
    GLYPH_GLASS_SIDE,
    GLASS_RADIUS * GLYPH_SCALE,
)


def place_in_glyph(x, y):
    """Returns the glyph's point of an offset `x` from the lantern's middle
    and a height `y` on the icon's canvas, scaled as the glass."""
    return (GLYPH_SIDE / 2 + x * GLYPH_SCALE, GLYPH_GLASS_TOP + (y - GLASS_TOP) * GLYPH_SCALE)


GLYPH_FOOT_HALF = FOOT_HALF * GLYPH_SCALE
# The glyph: the lantern's ring, glass and foot, then its flame, all in black,
# which macOS draws in the menu bar's color. The flame has no core: a white
# core would take the same color.
GLYPH = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{GLYPH_SIDE}" height="{GLYPH_SIDE}" viewBox="0 0 {GLYPH_SIDE} {GLYPH_SIDE}">
  <!-- The lantern alone, in black, which macOS tints as the menu bar's text: its ring, its glass, its foot. -->
  <g fill="none" stroke="#000000" stroke-width="{GLYPH_LINE}" stroke-linecap="round" stroke-linejoin="round">
    <circle cx="{GLYPH_SIDE / 2:g}" cy="{write_number(GLYPH_RING_Y)}" r="{GLYPH_RING_RADIUS}"/>
    <path d="{GLYPH_GLASS}"/>
    <path d="M{write_number(GLYPH_SIDE / 2 - GLYPH_FOOT_HALF)} {write_number(GLYPH_FOOT_Y)} H{write_number(GLYPH_SIDE / 2 + GLYPH_FOOT_HALF)}"/>
  </g>
  <!-- The flame, in the middle of the glass. -->
  <path d="{write_drop(FLAME, place_in_glyph)}" fill="#000000"/>
</svg>
"""

for path, text in ((sys.argv[1], ICON), (sys.argv[2], GLYPH)):
    with open(path, "w", encoding="utf-8") as output:
        output.write(text)
