"""Writes the app's icon, app/icon/eremite.svg: a lantern in a fine line on a
white tile with smooth corners. Each corner is a quarter of a superellipse
whose curvature eases to zero where it meets the straight edge, as in macOS
icons. Usage: make_icon.py OUTPUT.svg"""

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


# The tile: macOS's icon grid puts an 824-pixel square in the middle of the
# 1024-pixel canvas, with corners as round as circles of 185 pixels.
TILE = write_smooth_square(100, 100, 824, 185)
# The lantern's glass: a 280-pixel square under the ring, with corners as
# round as circles of 60 pixels.
GLASS = write_smooth_square(372, 384, 280, 60)

# The icon: the tile, then the lantern's ring, glass and foot in the accent,
# then its flame in gold with a white core.
SVG = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
  <!-- The tile: a macOS icon's 824-pixel square with smooth corners, white, with a faint edge. -->
  <path d="{TILE}" fill="#FFFFFF" stroke="#000000" stroke-opacity="0.08" stroke-width="3"/>
  <!-- The lantern in a fine line: its ring, its glass as a square with smooth corners, a line for its foot. -->
  <g fill="none" stroke="#1C3F94" stroke-width="22" stroke-linecap="round" stroke-linejoin="round">
    <circle cx="512" cy="346" r="26"/>
    <path d="{GLASS}"/>
    <path d="M340 704 H684"/>
  </g>
  <!-- The flame, in the middle of the glass. -->
  <path d="M512 450 C541 493 559 522 559 551 A47 47 0 0 1 465 551 C465 522 483 493 512 450 Z" fill="#E9A23B"/>
  <!-- The flame's white core. -->
  <path d="M512 504 C525 523 534 536 534 554 A22 22 0 0 1 490 554 C490 536 499 523 512 504 Z" fill="#FFFFFF"/>
</svg>
"""

with open(sys.argv[1], "w", encoding="utf-8") as output:
    output.write(SVG)
