"""Graphical-model (plate) diagrams of the models in docs/methods.md.

    python tools/model_diagrams.py        # writes docs/figures/*.svg

Each diagram is one self-contained SVG file in docs/figures/, drawn in the
usual notation of graphical models (Bishop, 2006, ch. 8; Koller & Friedman,
2009): a circle is a random quantity, a shaded circle is observed, a double
circle is computed (a deterministic function of its parents), a small black
dot is a setting fixed by hand, and an arrow points from a quantity to one
whose distribution or formula uses it. A rounded box (a plate) holds the
quantities that repeat; its corner says over which index and how many times.
A dashed arrow from a count to a plate means that the count sets how many
times the plate repeats. Colors follow the reader's light or dark theme, as
the results plots do (tools/results_plots.py).

A diagram is a list of nodes, edges, and plates (see ``default_model``), so a
variant of the model for one experiment is a copy of the list with nodes and
edges added or taken away. ``overlaps`` lists every edge that passes through
a node it does not join, so a change of layout can be checked before it is
committed; the script stops with an error if there is one.
"""

from __future__ import annotations

import math
import os
import re
import sys
from dataclasses import dataclass, field
from html import escape

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "figures")

STYLE = """
:root { --background: #f6f7f5; --text: #1b1d1c; --muted: #5d625f; --rule: #9ea39f;
  --observed: #c4c8c4; --plate: #fbfcfb;
  --timing: #dbe7f3; --frequency: #dcecd8; --level: #f4e6cc; --spectrum: #ebdff1; --kind: #f3dcdc;
  --timing-text: #2f5b86; --frequency-text: #3d6b33; --level-text: #7d5a17; --spectrum-text: #6a3f80;
  --kind-text: #8a3434 }
@media (prefers-color-scheme: dark) { :root { --background: #1f2221; --text: #e9ebe8; --muted: #a3a8a4;
  --rule: #6b706d; --observed: #555b58; --plate: #232625;
  --timing: #22313f; --frequency: #24352a; --level: #3a3222; --spectrum: #33283b; --kind: #3b2727;
  --timing-text: #8db8e0; --frequency-text: #95c98a; --level-text: #d8b46e; --spectrum-text: #c39ad6;
  --kind-text: #e09a9a } }
.background { fill: var(--background) }
text { font-family: "Latin Modern Math", "Cambria Math", "STIX Two Math", "Times New Roman", serif;
  fill: var(--text) }
.name { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; font-size: 13px; fill: var(--muted) }
.index { font-size: 15px }
.node { fill: var(--background); stroke: var(--text); stroke-width: 1.4 }
.observed { fill: var(--observed) }
.dot { fill: var(--text) }
.plate { fill: none; stroke: var(--text); stroke-width: 1.2 }
.edge { stroke: var(--text); stroke-width: 1.3; fill: none }
.count { stroke: var(--muted); stroke-width: 1.2; stroke-dasharray: 4 3; fill: none }
.head { fill: var(--text) }
.head-count { fill: var(--muted) }
.head-computed { fill: var(--background); stroke: var(--text); stroke-width: 1.3; stroke-linejoin: miter }
:root { --mark: #c2410c } @media (prefers-color-scheme: dark) { :root { --mark: #fb923c } }
.omitted { opacity: 0.22 }
.integrated { stroke-dasharray: 5 3 }
.ring { fill: none; stroke: var(--mark); stroke-width: 3.5 }
.badge { fill: var(--mark) }
.badge-text { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; font-size: 13px;
  font-weight: 700; fill: var(--background) }
.added .node, .added .edge { stroke: var(--mark) } .added .head { fill: var(--mark) }
.added .name { fill: var(--mark) } .added .dot { fill: var(--mark) }
.note { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; font-size: 15px; fill: var(--text) }
"""

RADIUS = 24  # of a node's circle
DOT = 4  # radius of a fixed setting's dot


@dataclass
class Node:
    """A quantity. ``label`` is in the small markup of :func:`label_svg`."""

    key: str
    label: str
    x: float
    y: float
    kind: str = "latent"  # latent, structure, integrated, observed, computed, or fixed
    name: str = ""  # a word or two under the node (beside a fixed dot)
    radius: float = RADIUS
    name_side: str = "below"  # for a fixed dot: left, right, above or below
    mark: str = ""  # in a variant: "changed", "added", or "omitted"
    badge: str = ""  # in a variant: the number of the note that explains the mark

    @property
    def size(self) -> float:
        return DOT if self.kind == "fixed" else self.radius


@dataclass
class Plate:
    label: str  # in the markup of label_svg, e.g. "i = 1, …, n"
    x: float
    y: float
    width: float
    height: float


@dataclass
class Group:
    """A tinted area behind the quantities that together make up one circle of the outline diagram.

    ``tone`` names the tint (timing, frequency, or level); the outline draws
    the same tint behind that circle, and the key names the circle.
    """

    tone: str
    x: float
    y: float
    width: float
    height: float


@dataclass
class Diagram:
    title: str
    width: float
    height: float
    nodes: list[Node]
    edges: list[tuple[str, str]]
    plates: list[Plate] = field(default_factory=list)
    # a count's dashed arrow: (node, index of the plate it sets, point on that plate's edge)
    counts: list[tuple[str, int, tuple[float, float]]] = field(default_factory=list)
    key: tuple[float, float] | None = None  # top left corner of the key to the symbols
    edge_labels: dict[tuple[str, str], str] = field(default_factory=dict)  # names written beside arrows
    # a dashed line across the diagram: (height, right end, label above it, label below it)
    divider: tuple[float, float, str, str] | None = None
    groups: list[Group] = field(default_factory=list)  # tinted areas, drawn first
    key_groups: list[tuple[str, str]] = field(default_factory=list)  # key rows for the tints: (tone, text)
    notes: list[str] = field(default_factory=list)  # a variant's numbered notes, shown in place of the key
    notes_at: tuple[float, float] | None = None  # top left corner of the notes box


# ---------------------------------------------------------------- labels

TOKEN = re.compile(r"([*!]?)([^\^_\s*!{}])|([\^_])(\{[^}]*\}|[^\s{}])|(\s+)")
GREEK = set("αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩϑϕ")


def label_svg(label: str, size: float = 16) -> tuple[str, float]:
    """``label`` as SVG tspans, and its estimated width in pixels.

    Markup: a character is set in italic (letters) or upright (digits,
    punctuation); ``*`` before a character sets it in bold upright (a
    vector) and ``!`` puts a bar over it (a mean); ``^x`` or ``^{xy}`` is a superscript, ``_x`` or ``_{xy}`` a
    subscript, and a superscript followed by a subscript is stacked over it;
    text between backquotes is upright (an abbreviation, such as DRR).
    """
    small = size * 0.68
    parts: list[str] = []
    width = 0.0
    pending_sup = 0.0  # width of a superscript that a subscript may stack under
    upright = False  # inside `...`
    # Each tspan moves the baseline by dy relative to the previous one, so
    # ``offset`` tracks where it is and every tspan states the shift it needs.
    # (An empty tspan cannot carry a shift: browsers apply dy only to the
    # characters of the tspan it is on.)
    offset = 0.0

    def shift(target: float) -> str:
        nonlocal offset
        dy, offset = target - offset, target
        return f' dy="{dy:.1f}"' if abs(dy) > 1e-9 else ""

    for bold, char, script, script_text, space in TOKEN.findall(label):
        if char == "`":
            upright = not upright
            continue
        if space:
            parts.append(f'<tspan{shift(0.0)} font-style="normal">{" " * len(space)}</tspan>')
            width += size * 0.3 * len(space)
            pending_sup = 0.0
        elif char:
            text = char
            if char in "̄̅":  # combining bar: belongs to the last letter
                parts[-1] = parts[-1].replace("</tspan>", f"{char}</tspan>")
                continue
            letter = char.isalpha()
            italic = letter and not upright and char not in "ΓΔΘΛΞΠΣΦΨΩ"
            style = (
                'font-weight="bold" font-style="normal"'
                if bold == "*"
                else ('font-style="italic"' if italic else 'font-style="normal"')
            )
            if bold == "!":
                style += ' text-decoration="overline"'
            parts.append(f"<tspan{shift(0.0)} {style}>{escape(text)}</tspan>")
            width += size * (0.55 if letter or char.isdigit() else 0.4)
            pending_sup = 0.0
        else:
            text = script_text[1:-1] if script_text.startswith("{") else script_text
            text_width = small * 0.55 * len(text)
            up = script == "^"
            rise = -size * 0.38 if up else size * 0.28
            if not up and pending_sup:
                # stack under the superscript just written: step back over it
                parts.append(
                    f'<tspan dx="{-pending_sup:.1f}"{shift(size * 0.28)} font-size="{small:.1f}" '
                    f'font-style="italic">{escape(text)}</tspan>'
                )
                width += max(0.0, text_width - pending_sup)
                pending_sup = 0.0
                continue
            parts.append(
                f'<tspan{shift(rise)} font-size="{small:.1f}" font-style="italic">{escape(text)}</tspan>'
            )
            width += text_width
            pending_sup = text_width if up else 0.0
    return "".join(parts), width


# ---------------------------------------------------------------- geometry


def distance_to_segment(px, py, ax, ay, bx, by) -> float:
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def segment_hits_box(ax, ay, bx, by, box, margin) -> bool:
    x0, y0, x1, y1 = box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin
    steps = max(2, int(math.hypot(bx - ax, by - ay) / 2))
    points = ((ax + (bx - ax) * t / steps, ay + (by - ay) * t / steps) for t in range(steps + 1))
    return any(x0 <= x <= x1 and y0 <= y <= y1 for x, y in points)


def overlaps(diagram: Diagram, margin: float = 5) -> list[str]:
    """Every edge that passes within ``margin`` of a node it does not join, or across any node's text."""
    nodes = {node.key: node for node in diagram.nodes}
    found = []
    lines = [(start, end, nodes[start], nodes[end]) for start, end in diagram.edges]
    lines += [
        (key, "plate", nodes[key], Node("", "", px, py, "fixed")) for key, _, (px, py) in diagram.counts
    ]
    for start, end, a, b in lines:
        # the drawn part of the line: from circle edge to circle edge
        length = math.hypot(b.x - a.x, b.y - a.y)
        ux, uy = (b.x - a.x) / length, (b.y - a.y) / length
        ax, ay = a.x + ux * (a.size + 2), a.y + uy * (a.size + 2)
        bx, by = b.x - ux * (b.size + 2), b.y - uy * (b.size + 2)
        for node in diagram.nodes:
            if node.key not in (start, end):
                gap = distance_to_segment(node.x, node.y, ax, ay, bx, by) - node.size
                if gap < margin:
                    found.append(f"{diagram.title}: {start} -> {end} passes {gap:.0f} px from {node.key}")
            for box in text_boxes(node):
                if segment_hits_box(ax, ay, bx, by, box, 1):
                    found.append(f"{diagram.title}: edge {start} -> {end} crosses the text of {node.key}")
    return found


def arrow(x1, y1, x2, y2, start_gap, end_gap, css="edge", head="head") -> str:
    """A line from (x1, y1) to (x2, y2), shortened by the gaps, with a head at the end."""
    length = math.hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    sx, sy = x1 + ux * start_gap, y1 + uy * start_gap
    ex, ey = x2 - ux * end_gap, y2 - uy * end_gap
    tip_length, half_width = 9, 4
    bx, by = ex - ux * tip_length, ey - uy * tip_length
    corners = [
        (ex, ey),
        (bx - uy * half_width, by + ux * half_width),
        (bx + uy * half_width, by - ux * half_width),
    ]
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in corners)
    return (
        f'<line class="{css}" x1="{sx:.1f}" y1="{sy:.1f}" x2="{bx:.1f}" y2="{by:.1f}"/>'
        f'<polygon class="{head}" points="{points}"/>'
    )


# ---------------------------------------------------------------- drawing


NAME_CHAR = 7.3  # estimated width of a character of a name, px
NAME_HEIGHT = 14


def text_boxes(node: Node) -> list[tuple[float, float, float, float, str, str, str]]:
    """Where a node's label (fixed dots only) and name go: (x0, y0, x1, y1, anchor, kind, text) per line."""
    boxes = []
    if node.kind == "fixed":
        _, width = label_svg(node.label, 17)
        lines = [("label", node.label, width, 17)]
        if node.name:
            lines.append(("name", node.name, NAME_CHAR * len(node.name), NAME_HEIGHT))
        if node.name_side == "above":  # the name over the symbol, the symbol next to the dot
            lines = lines[::-1]
        gap = 12 if node.name_side == "above" else 8
    else:
        lines = [("name", line, NAME_CHAR * len(line), NAME_HEIGHT) for line in node.name.split("\n") if line]
        gap = node.radius + 4
    side = node.name_side
    if side == "above":  # stacked upward from the node
        lines = lines[::-1]
    y = {"above": node.y - gap, "below": node.y + gap}.get(side, node.y - sum(h for *_, h in lines) / 2 + 2)
    for kind, text, width, height in lines:
        if side == "above":
            y0, y = y - height - 2, y - height - 3
        else:
            y0, y = y, y + height + 3
        if side == "right":
            x0, anchor = node.x + gap, "start"
        elif side == "left":
            x0, anchor = node.x - gap - width, "end"
        else:
            x0, anchor = node.x - width / 2, "middle"
        boxes.append((x0, y0, x0 + width, y0 + height, anchor, kind, text))
    return boxes


def badge_place(diagram: Diagram, node: Node) -> tuple[float, float]:
    """The first corner of ``node`` where its badge clears every text, node, and edge."""
    nodes = {other.key: other for other in diagram.nodes}
    reach = node.size + 7
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, -1.35), (-1.35, 0), (1.35, 0)):
        x, y = node.x + dx * reach, node.y + dy * reach
        box = (x - 10, y - 10, x + 10, y + 10)
        texts = [b for other in diagram.nodes for b in text_boxes(other)]
        if any(
            b[0] < box[2] + 2 and box[0] < b[2] + 2 and b[1] < box[3] + 2 and box[1] < b[3] + 2 for b in texts
        ):
            continue
        others = (other for other in diagram.nodes if other is not node)
        if any(math.hypot(other.x - x, other.y - y) < other.size + 12 for other in others):
            continue
        if any(
            distance_to_segment(x, y, nodes[a].x, nodes[a].y, nodes[b].x, nodes[b].y) < 12
            for a, b in diagram.edges
        ):
            continue
        return x, y
    return node.x - reach, node.y - reach


def node_svg(node: Node, badge_at: tuple[float, float] | None = None) -> str:
    """A node, with a variant's ring and numbered badge or grayed out (see ``variant``)."""
    body = plain_node_svg(node)
    if node.mark == "omitted":
        body = f'<g class="omitted">{body}</g>'
    if node.mark == "added":
        body = f'<g class="added">{body}</g>'
    if node.mark == "changed":
        size = node.size + 5
        if node.kind == "structure":
            ring = square_svg("ring", node.x, node.y, SQUARE * node.radius + 5)
        else:
            ring = f'<circle class="ring" cx="{node.x}" cy="{node.y}" r="{size}"/>'
        body = ring + body
    if node.badge:
        bx, by = badge_at or (node.x - node.size - 6, node.y - node.size - 6)
        body += (
            f'<circle class="badge" cx="{bx:.1f}" cy="{by:.1f}" r="10"/>'
            f'<text class="badge-text" x="{bx:.1f}" y="{by + 4.5:.1f}" '
            f'text-anchor="middle">{node.badge}</text>'
        )
    return body


SQUARE = 0.9  # a structure node's square: half its side, as a share of its radius


def square_svg(css: str, x: float, y: float, half: float) -> str:
    return (
        f'<rect class="{css}" x="{x - half:.1f}" y="{y - half:.1f}" width="{2 * half:.1f}" '
        f'height="{2 * half:.1f}" rx="{half / 4:.1f}"/>'
    )


def plain_node_svg(node: Node) -> str:
    parts = []
    if node.kind == "fixed":
        parts.append(f'<circle class="dot" cx="{node.x}" cy="{node.y}" r="{DOT}"/>')
    elif node.kind == "structure":
        parts.append(square_svg("node", node.x, node.y, SQUARE * node.radius))
    else:
        css = {"observed": "node observed", "integrated": "node integrated"}.get(node.kind, "node")
        parts.append(f'<circle class="{css}" cx="{node.x}" cy="{node.y}" r="{node.radius}"/>')
    if node.kind != "fixed":
        if node.kind == "computed":
            parts.append(f'<circle class="node" cx="{node.x}" cy="{node.y}" r="{node.radius - 4}"/>')
        label, width = label_svg(node.label, 18)
        size = 18 if width < 2 * node.radius - 10 else 18 * (2 * node.radius - 10) / width
        if size != 18:
            label, width = label_svg(node.label, size)
        parts.append(
            f'<text x="{node.x}" y="{node.y + size * 0.3:.1f}" text-anchor="middle" '
            f'font-size="{size:.1f}">{label}</text>'
        )
    for x0, _, x1, y1, anchor, kind, text in text_boxes(node):
        x = {"start": x0, "end": x1, "middle": (x0 + x1) / 2}[anchor]
        if kind == "label":
            label, _ = label_svg(text, 17)
            parts.append(
                f'<text x="{x:.1f}" y="{y1 - 3:.1f}" text-anchor="{anchor}" font-size="17">{label}</text>'
            )
        else:
            parts.append(
                f'<text class="name" x="{x:.1f}" y="{y1 - 2:.1f}" '
                f'text-anchor="{anchor}">{escape(text)}</text>'
            )
    return "".join(parts)


def plate_svg(plate: Plate) -> str:
    label, width = label_svg(plate.label, 13)
    return (
        f'<rect class="plate" x="{plate.x}" y="{plate.y}" width="{plate.width}" '
        f'height="{plate.height}" rx="12"/>'
        f'<text class="index" x="{plate.x + plate.width - 10}" y="{plate.y + plate.height - 9}" '
        f'text-anchor="end">{label}</text>'
    )


def group_svg(group: Group) -> str:
    return (
        f'<rect x="{group.x}" y="{group.y}" width="{group.width}" height="{group.height}" rx="14" '
        f'style="fill: var(--{group.tone})"/>'
    )


KEY_WIDTH, KEY_ROW = 330, 25


def key_height(diagram: Diagram) -> float:
    return 15 + KEY_ROW * (9 + len(diagram.key_groups))


def key_svg(x: float, y: float, groups: list[tuple[str, str]], height: float) -> str:
    """The key to the symbols and tints, KEY_WIDTH wide, with its top left corner at (x, y).

    ``groups`` lists (tint, text) rows for the tinted areas.
    """
    rows: list[tuple[str, str]] = [
        ("structure", "set per hypothesis: by hand or search"),
        ("latent", "fitted to the sound, given the structure"),
        ("integrated", "integrated out in closed form"),
        ("observed", "observed"),
        ("computed", "computed from its parents"),
        ("fixed", "setting fixed by hand"),
        ("draw", "input to a distribution"),
        ("formula", "input to a formula"),
        ("count", "count: how many times a box repeats"),
    ]
    rows += [("tint:" + tone, text) for tone, text in groups]
    parts = [f'<rect class="plate" x="{x}" y="{y}" width="{KEY_WIDTH}" height="{height}" rx="6"/>']
    for row, (kind, text) in enumerate(rows):
        cx, cy = x + 30, y + 20 + row * KEY_ROW
        if kind.startswith("tint:"):
            parts.append(
                f'<rect x="{cx - 16}" y="{cy - 10}" width="32" height="20" rx="6" '
                f'style="fill: var(--{kind[5:]})"/>'
            )
            label, _ = label_svg(text, 14)
            parts.append(
                f'<text class="name" x="{cx + 28}" y="{cy + 5}" style="font-size: 14px">{label}</text>'
            )
            continue
        if kind == "count":
            parts.append(arrow(cx - 18, cy, cx + 16, cy, 0, 0, css="count", head="head-count"))
        elif kind in ("draw", "formula"):
            head = "head" if kind == "draw" else "head-computed"
            parts.append(arrow(cx - 18, cy, cx + 16, cy, 0, 0, head=head))
        elif kind == "fixed":
            parts.append(f'<circle class="dot" cx="{cx}" cy="{cy}" r="{DOT}"/>')
        elif kind == "structure":
            parts.append(square_svg("node", cx, cy, 9))
        else:
            css = {"observed": "node observed", "integrated": "node integrated"}.get(kind, "node")
            parts.append(f'<circle class="{css}" cx="{cx}" cy="{cy}" r="10"/>')
            if kind == "computed":
                parts.append(f'<circle class="node" cx="{cx}" cy="{cy}" r="6.5"/>')
        parts.append(
            f'<text class="name" x="{cx + 28}" y="{cy + 4}" style="font-size: 14px">{escape(text)}</text>'
        )
    return "".join(parts)


def render(diagram: Diagram) -> str:
    nodes = {node.key: node for node in diagram.nodes}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {diagram.width} {diagram.height}" '
        f'width="{diagram.width}" '
        f'height="{diagram.height}" role="img" aria-label="{escape(diagram.title)}">',
        f"<style>{STYLE}</style>",
        f'<rect class="background" width="{diagram.width}" height="{diagram.height}" rx="8"/>',
    ]
    parts += [group_svg(group) for group in diagram.groups]
    parts += [plate_svg(plate) for plate in diagram.plates]
    if diagram.divider:
        height, right, above, below = diagram.divider
        parts.append(f'<line class="count" x1="16" y1="{height}" x2="{right}" y2="{height}"/>')
        parts.append(
            f'<text class="name" x="20" y="{height - 7}" style="font-size: 14px">{escape(above)}</text>'
        )
        parts.append(
            f'<text class="name" x="20" y="{height + 17}" style="font-size: 14px">{escape(below)}</text>'
        )
    for (start, end), text in diagram.edge_labels.items():
        a, b = nodes[start], nodes[end]
        parts.append(
            f'<text class="name" x="{(a.x + b.x) / 2 + 10:.1f}" y="{(a.y + b.y) / 2 + 4:.1f}" '
            f'style="font-size: 14px">{escape(text)}</text>'
        )
    for start, end in diagram.edges:
        a, b = nodes[start], nodes[end]
        head = "head-computed" if b.kind == "computed" else "head"  # input to a formula, or to a distribution
        line = arrow(a.x, a.y, b.x, b.y, a.size + 2, b.size + 2, head=head)
        if "omitted" in (a.mark, b.mark):
            line = f'<g class="omitted">{line}</g>'
        elif "added" in (a.mark, b.mark):
            line = f'<g class="added">{line}</g>'
        parts.append(line)
    for key, _, (px, py) in diagram.counts:
        a = nodes[key]
        parts.append(arrow(a.x, a.y, px, py, a.size + 2, 1, css="count", head="head-count"))
    parts += [node_svg(node, badge_place(diagram, node) if node.badge else None) for node in diagram.nodes]
    if diagram.key:
        parts.append(key_svg(*diagram.key, diagram.key_groups, key_height(diagram)))
    if diagram.notes and diagram.notes_at:
        parts.append(notes_svg(*diagram.notes_at, diagram.notes))
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


NOTE_WIDTH, NOTE_ROW = 350, 21


def wrap(text: str, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + [line]


def notes_svg(x: float, y: float, notes: list[str]) -> str:
    """A variant's numbered notes in a box with its top left corner at (x, y)."""
    rows = []
    for number, note in enumerate(notes, 1):
        for index, line in enumerate(wrap(note, 40)):
            rows.append((str(number) if index == 0 else "", line))
    height = 16 + NOTE_ROW * len(rows)
    parts = [f'<rect class="plate" x="{x}" y="{y}" width="{NOTE_WIDTH}" height="{height}" rx="6"/>']
    for row, (number, line) in enumerate(rows):
        cy = y + 20 + row * NOTE_ROW
        if number:
            parts.append(f'<circle class="badge" cx="{x + 20}" cy="{cy - 5}" r="10"/>')
            parts.append(
                f'<text class="badge-text" x="{x + 20}" y="{cy - 0.5}" text-anchor="middle">{number}</text>'
            )
        parts.append(f'<text class="note" x="{x + 40}" y="{cy}">{escape(line)}</text>')
    return "".join(parts)


@dataclass
class Change:
    """One difference of an experiment's model from the default: what it says, and where it shows.

    ``changed`` nodes get a ring, ``omitted`` ones are grayed out with their
    arrows; the first node listed carries the note's number.
    """

    note: str
    changed: tuple[str, ...] = ()
    omitted: tuple[str, ...] = ()


def variant(title: str, changes: list[Change], added: list[Node] = (), added_edges=()) -> Diagram:
    """The default model with one experiment's changes marked, the numbered notes in place of the key."""
    diagram = default_model()
    for node in added:
        node.mark = "added"
    diagram.nodes += list(added)
    diagram.edges += list(added_edges)
    nodes = {node.key: node for node in diagram.nodes}
    for number, change in enumerate(changes, 1):
        for key in change.changed:
            if nodes[key].mark != "added":
                nodes[key].mark = "changed"
        for key in change.omitted:
            nodes[key].mark = "omitted"
        first = (change.changed + change.omitted)[0]
        nodes[first].badge = str(number)
    diagram.title = title
    diagram.key, diagram.key_groups = None, []
    diagram.height = 960  # the notes take less room than the key
    diagram.notes, diagram.notes_at = [change.note for change in changes], (690, 690)
    return diagram


# Each experiment's differences from the default model, as on its results page's "Model" section.
EAR_GAMMATONE = Change("Ear: gammatone cochleagram, not BASS's FFT one", changed=("y",))
EAR_CALIBRATED = Change("Ear: FFT cochleagram with each channel calibrated, not BASS's gain", changed=("y",))
NO_TRAJECTORIES = Change(
    "No trajectories: frequency and level constant over the sound",
    omitted=("delta", "eta", "gpf", "gpa"),
)
TIMING_GIVEN = Change(
    "Every event's onset and duration given (the stimulus's), not inferred",
    omitted=("d", "r", "a1", "NGd", "NGr", "ng"),
)
HARMONIC_TIMING_GIVEN = Change(
    "The harmonic source's onset and duration given; the whistle's inferred", changed=("d", "a1")
)
FLOOR = Change("Mean frequency floored at 87.5 Hz (BASS's), not 30 Hz", changed=("phibar",))
NO_LABELINGS = Change("Structure prior without the n! labelings (two sources 0.69 lower)", changed=("n",))
KERNEL_INFERRED = Change("Each GP's σ and ℓ inferred per source, Table A.2's priors", changed=("gpf", "gpa"))
CORRELOGRAM = Change(
    "Added: a correlogram term, its own noise SD σ_r (4 rectified, 8 linear)", changed=("yr",)
)

SIGMA5 = Change("Likelihood SD 5 dB, not 10 dB", changed=("sy",))
SPARSE = Change("Added: sparse spectra, each harmonic present or absent", changed=("s",))
THRESHOLD = Change(
    "Added: heard and predicted cochleagrams floored at the threshold of hearing", changed=("y",)
)
DOMINANCE = Change("Added: spectral dominance, noise SD 10/√w(f_c) dB per channel", changed=("sy",))

EXPERIMENT_CHANGES = {
    "A01": [EAR_GAMMATONE, NO_TRAJECTORIES, TIMING_GIVEN, FLOOR, NO_LABELINGS],
    "A02": [EAR_CALIBRATED, NO_TRAJECTORIES, TIMING_GIVEN, FLOOR, NO_LABELINGS],
    "A03": [EAR_CALIBRATED, NO_TRAJECTORIES, HARMONIC_TIMING_GIVEN, FLOOR, NO_LABELINGS],
    "A04": [NO_TRAJECTORIES, HARMONIC_TIMING_GIVEN, FLOOR, NO_LABELINGS],
    "A05": [FLOOR, NO_LABELINGS],
    "A08": [FLOOR],
    "B01": [FLOOR, NO_LABELINGS],
    "B03": [FLOOR, NO_LABELINGS, SIGMA5],
    "B04": [FLOOR],
    "C01": [FLOOR, KERNEL_INFERRED],
    "C02": [FLOOR, KERNEL_INFERRED],
    "C03": [FLOOR],
    "O01": [FLOOR],
    "O02": [FLOOR],
    "O03": [],
    "P01": [FLOOR],
    "P02": [FLOOR],
    "P03": [SPARSE],
    "P05": [SPARSE],
    "P06": [SPARSE],
    "P07": [SPARSE],
    "P08": [SPARSE],
    "P09": [SPARSE, THRESHOLD, DOMINANCE],
    "P10": [SPARSE, THRESHOLD, DOMINANCE],
    "P11": [SPARSE, THRESHOLD, DOMINANCE],
    "P12": [SPARSE, THRESHOLD, DOMINANCE],
    "P13": [FLOOR, THRESHOLD],
    "N01": [KERNEL_INFERRED],
    "N03": [],
}


def experiment_model(experiment: str) -> Diagram:
    title = f"{experiment}: the model, with its differences from the default marked"
    if not EXPERIMENT_CHANGES.get(experiment, True):
        title = f"{experiment}: the default model, nothing changed"
    if experiment == "T01":
        added = [
            Node("yr", "r_{cℓm}", 770, 885, "observed", "correlogram", name_side="below"),
            Node("sr", "σ_r", 960, 885, "fixed", "noise SD", name_side="above"),
        ]
        return variant(title, [EAR_GAMMATONE, CORRELOGRAM], added, [("x", "yr"), ("sr", "yr")])
    return variant(title, EXPERIMENT_CHANGES[experiment])


# ---------------------------------------------------------------- the models


def overview_model() -> Diagram:
    """§1 of methods.md in outline: each circle bundles quantities of ``default_model``."""
    n = Node
    nodes = [
        n("n", "n", 290, 60, "structure", "sources", name_side="right"),
        n("kappa", "κ_i", 100, 180, "structure", "kind", name_side="right"),
        n("g", "γ_i", 220, 180, name="timing", name_side="right"),
        n("phi", "φ_i", 340, 180, name="frequency", name_side="right"),
        n("A", "A_i", 490, 180, name="level", name_side="right"),
        n("s", "*s_i", 410, 270, name="spectrum", name_side="right"),
        n("xi", "x_i", 280, 300, "computed", "source sound", name_side="right"),
        n("x", "x", 280, 400, "computed", "mixture", name_side="right"),
        n("y", "y_{cm}", 280, 530, "observed", "heard", name_side="right"),
        n("sy", "σ_y", 120, 530, "fixed", "noise SD", name_side="above"),
    ]
    edges = [
        ("kappa", "xi"),
        ("g", "xi"),
        ("phi", "xi"),
        ("A", "xi"),
        ("phi", "s"),
        ("s", "xi"),
        ("xi", "x"),
        ("x", "y"),
        ("sy", "y"),
    ]
    plates = [
        Plate("i = 1, …, n", 50, 120, 520, 235),  # each source
        Plate("cells (c, m)", 190, 485, 230, 100),  # channel c, time window m
    ]
    counts = [("n", 0, (290, 120))]
    return Diagram(
        "The default model in outline",
        1000,
        610,
        nodes,
        edges,
        plates,
        counts,
        key=(640, 120),
        edge_labels={("x", "y"): "ear: C(x) + noise"},
        divider=(452, 600, "the world: sound sources", "the listener: auditory representation"),
        groups=[
            Group("timing", 191, 150, 104, 60),
            Group("frequency", 311, 150, 128, 60),
            Group("level", 462, 150, 98, 60),
        ],
        key_groups=[
            ("timing", "`timing` γ_i`: split up in the full diagram`"),
            ("frequency", "`frequency` φ_i`: split up in the full diagram`"),
            ("level", "`level` A_i`: split up in the full diagram`"),
        ],
    )


def default_model() -> Diagram:
    """§1 of methods.md: harmonic sources and whistles heard through a cochleagram."""
    n = Node
    nodes = [
        # fixed settings and the given duration
        n("T", "T", 70, 100, "fixed", "duration (given)", name_side="above"),
        n("ng", "μ_0, λ_0, α_0, β_0", 320, 70, "fixed", "normal-gamma settings", name_side="above"),
        n("gpf", "σ_φ, ℓ_φ, β_φ, ε_φ", 640, 70, "fixed", "frequency GP", name_side="above"),
        n("gpa", "σ_A, ℓ_A, β_A, ε_A", 880, 70, "fixed", "level GP", name_side="above"),
        n("gps", "Σ", 960, 560, "fixed", "spectrum GP", name_side="right"),
        n("K", "K", 960, 620, "fixed", "harmonics", name_side="right"),
        n("sy", "σ_y", 290, 885, "fixed", "noise SD", name_side="above"),
        # one per sound
        n("n", "n", 200, 100, "structure", "sources", name_side="right"),
        # per source
        n("m", "m_i", 120, 205, "structure", "events", name_side="above"),
        n(
            "NGd",
            "μ^d_i, τ^d_i",
            240,
            205,
            "integrated",
            radius=30,
            name="typical\nduration",
            name_side="right",
        ),
        n("NGr", "μ^r_i, τ^r_i", 400, 205, "integrated", radius=30, name="typical\nrest", name_side="right"),
        n("phibar", "!φ_i", 560, 205, name="mean freq.", name_side="above"),
        n("Abar", "!A_i", 740, 205, name="mean level", name_side="above"),
        n("a1", "a_{i1}", 120, 410, name="first onset"),
        n("delta", "*δ_i", 600, 330, name="freq.\ndeviation", name_side="right"),
        n("eta", "*η_i", 780, 330, name="level\ndeviation", name_side="right"),
        n("phi", "φ_i", 560, 450, "computed", "freq.\ntrajectory", name_side="right"),
        n("A", "A_i", 740, 450, "computed", "level\ntrajectory", name_side="right"),
        n("s", "*s_i", 680, 560, name="spectrum"),
        n("kappa", "κ_i", 120, 630, "structure", "kind"),
        # per event
        n("d", "d_{ij}", 240, 315, name="duration", name_side="right"),
        n("r", "r_{ij}", 400, 315, name="rest", name_side="right"),
        n("a", "a_{ij}", 320, 410, "computed", "onset", name_side="right"),
        n("g", "γ_{ij}", 240, 510, "computed", "gate"),
        n("xi", "x_i", 450, 630, "computed", "source sound", name_side="right"),
        # per sound again
        n("x", "x", 450, 760, "computed", "mixture", name_side="right"),
        n("y", "y_{cm}", 450, 885, "observed", "heard", name_side="right"),
    ]
    edges = [
        ("T", "n"),
        ("T", "a1"),
        ("ng", "NGd"),
        ("ng", "NGr"),
        ("NGd", "d"),
        ("NGr", "r"),
        ("a1", "a"),
        ("d", "a"),
        ("r", "a"),
        ("a", "g"),
        ("d", "g"),
        ("g", "delta"),
        ("g", "eta"),
        ("gpf", "delta"),
        ("gpa", "eta"),
        ("phibar", "phi"),
        ("delta", "phi"),
        ("Abar", "A"),
        ("eta", "A"),
        ("phi", "s"),
        ("gps", "s"),
        ("K", "s"),
        ("kappa", "xi"),
        ("g", "xi"),
        ("phi", "xi"),
        ("A", "xi"),
        ("s", "xi"),
        ("xi", "x"),
        ("x", "y"),
        ("sy", "y"),
    ]
    plates = [
        Plate("i = 1, …, n", 70, 150, 860, 530),  # each source
        Plate("j = 1, …, m_i", 180, 255, 290, 310),  # each event of source i
        Plate("cells (c, m)", 370, 840, 230, 100),  # channel c, time window m
    ]
    counts = [("n", 0, (200, 150)), ("m", 1, (180, 270))]
    return Diagram(
        "Default model: harmonic sources and whistles heard through a cochleagram",
        1060,
        1015,
        nodes,
        edges,
        plates,
        counts,
        key=(690, 690),
        edge_labels={("x", "y"): "ear: C(x) + noise"},
        divider=(812, 660, "the world: sound sources", "the listener: auditory representation"),
        groups=[
            Group("timing", 82, 158, 400, 410),
            Group("frequency", 515, 158, 180, 330),
            Group("level", 699, 158, 187, 330),
        ],
        key_groups=[
            ("timing", "`makes up timing` γ_i `of the outline`"),
            ("frequency", "`makes up frequency` φ_i `of the outline`"),
            ("level", "`makes up level` A_i `of the outline`"),
        ],
    )


def source_room_model() -> Diagram:
    """§5 of methods.md: a random spectrogram heard through a room."""
    n = Node
    nodes = [
        n("psi0", "*ψ_0", 240, 60, "fixed", "prior ranges", name_side="above"),
        n("room0", "k, ϑ", 560, 60, "fixed", "RT60 prior", name_side="above"),
        n("drr", "`DRR`, β_e", 680, 200, "fixed", "room settings", name_side="right"),
        n("se", "σ_e", 720, 400, "fixed", "likelihood SD", name_side="right"),
        n("kb", "κ_b", 120, 160, name="band corr.", name_side="left"),
        n("kt", "κ_t", 240, 160, name="time\ncorr.", name_side="right"),
        n("sd", "s", 360, 160, name="level SD", name_side="right"),
        n("l", "*l", 240, 270, name="source levels"),
        n("r", "r", 560, 160, name="RT60", name_side="right"),
        n("P", "P_{bk}", 480, 300, "computed", "expected energy", name_side="right"),
        n("Y", "Y_{bk}", 480, 400, "observed", "block energy", name_side="left"),
    ]
    edges = [
        ("psi0", "kb"),
        ("psi0", "kt"),
        ("psi0", "sd"),
        ("kb", "l"),
        ("kt", "l"),
        ("sd", "l"),
        ("room0", "r"),
        ("r", "P"),
        ("l", "P"),
        ("drr", "P"),
        ("P", "Y"),
        ("se", "Y"),
    ]
    plates = [Plate("b = 1, …, 39;  k = 1, …, 41", 360, 255, 290, 210)]
    return Diagram("Source-and-room model", 860, 500, nodes, edges, plates)


DIAGRAMS = {
    "model-overview.svg": overview_model,
    "model-default.svg": default_model,
    "model-source-room.svg": source_room_model,
}


# each experiment's model, beside the results plots (tools/results_plots.py draws those in plots/)
MODEL_PLOTS = os.path.join(os.path.dirname(OUT), os.pardir, "results", "plots", "models")


def main() -> None:
    problems = []
    os.makedirs(OUT, exist_ok=True)
    for file_name, make in DIAGRAMS.items():
        diagram = make()
        problems += overlaps(diagram)
        with open(os.path.join(OUT, file_name), "w", encoding="utf-8") as file:
            file.write(render(diagram))
        print(f"wrote docs/figures/{file_name}")
    for experiment in [*EXPERIMENT_CHANGES, "T01"]:
        diagram = experiment_model(experiment)
        problems += overlaps(diagram)
        file_name = f"{experiment}.svg"
        os.makedirs(MODEL_PLOTS, exist_ok=True)
        with open(os.path.join(MODEL_PLOTS, file_name), "w", encoding="utf-8") as file:
            file.write(render(diagram))
        print(f"wrote results/plots/models/{file_name}")
    for problem in problems:
        print("overlap:", problem, file=sys.stderr)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
