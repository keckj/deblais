# SPDX-License-Identifier: MIT OR Apache-2.0
"""Draw the tables of what each input supports and of the faster formulas.

Writes docs/tables/{support,formulas,penalty-pairs,unbalanced}-{light,dark}.png,
shown by the README, the getting started page, the page of custom costs and
the page of unbalanced transport. Each table is drawn
as SVG, then rendered at twice its size by ``rsvg-convert``.

Usage: ``python tools/support_tables.py``
"""

import subprocess
import tempfile
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "tables"
FONT = "Roboto, 'Helvetica Neue', Arial, sans-serif"
THEMES = {
    "light": {
        "card": "#ffffff",
        "ink": "#1f2328",
        "muted": "#5f6670",
        "rule": "#e3e6ea",
        "head": "#c9ced4",
        "ns": ("#d9f0ec", "#0b5c55"),
        "fs": ("#e4e6fb", "#32308f"),
        "no": ("#f3f4f6", "#9aa0a6"),
        "best": ("#0f766e", "#ffffff"),
        "good": ("#c9ebe5", "#0b5c55"),
        "slow": ("#fbe6dc", "#9a3a0e"),
        "built": ("#eef0f2", "#3d434a"),
        "jit": ("#fde7d6", "#a2400c"),
        "tq": ("#f3e3f6", "#74287f"),
        "lw": ("#dfeefb", "#1d4f8a"),
        "bx": ("#e8edd2", "#4a5714"),
        "yes": ("#d8f0d8", "#1f6b2a"),
        "part": ("#fbefc9", "#7a5600"),
    },
    "dark": {
        "card": "#1e2229",
        "ink": "#e6e8eb",
        "muted": "#a0a8b2",
        "rule": "#343a43",
        "head": "#4a515b",
        "ns": ("#163f3b", "#8ee3d6"),
        "fs": ("#2b2d5e", "#c3c6fa"),
        "no": ("#2a2e35", "#6f7680"),
        "best": ("#2bb3a3", "#06231f"),
        "good": ("#1d4a44", "#a6ebdf"),
        "slow": ("#4a2819", "#f4b896"),
        "built": ("#2d3239", "#cfd4da"),
        "jit": ("#4b2c16", "#f7bd8f"),
        "tq": ("#40244a", "#e6bdf0"),
        "lw": ("#1b3552", "#a9cdf5"),
        "bx": ("#343c16", "#d3df9b"),
        "yes": ("#1f4126", "#a8e2b0"),
        "part": ("#4a3c12", "#f2d47c"),
    },
}
SUPPORT = [
    (
        "Point clouds, |x − y|ᵖ",
        "dimension 1 to max_dim",
        "built",
        [("yes", "multiscale start")] * 3 + [("part", "balanced start"), ("tq", "tangent", "quadratics")],
    ),
    (
        "Point clouds, |x − y|²",
        "above max_dim",
        "jit",
        [("yes", "multiscale start")] * 3 + [("part", "balanced start"), ("tq", "tangent", "quadratics")],
    ),
    (
        "Grids (images, volumes)",
        "dimension 1 to max_dim",
        "built",
        [("yes", "multiscale start")] * 3 + [("part", "balanced start"), ("tq", "tangent", "quadratics")],
    ),
    (
        "A formula, cost=expr",
        "symox, any dimension",
        "jit",
        [("built", "see table 4")] * 3 + [("built", "see table 4"), ("tq", "tangent", "quadratics")],
    ),
    (
        'A C++ lambda, cost="..."',
        "any dimension",
        "jit",
        [("slow", "every pair")] * 3 + [("slow", "every pair"), ("tq", "tangent", "quadratics")],
    ),
    (
        "Dense matrix",
        "NumPy or PyTorch",
        "built",
        [("lw", "the stored costs")] * 3 + [("lw", "the stored costs"), ("tq", "tangent", "quadratics")],
    ),
    ("Sparse matrix", "SciPy, the allowed routes", "built", [("lw", "stored arcs")] * 3 + [("no", "—")] * 2),
]
PAIRS = ("slow", "every pair", "at each pricing pass")
FORMULAS = [
    (
        "|S(x − y)|ᵖ, S diagonal",
        "squared distance, 3|x − y|³",
        "native",
        ("yes", "as two clouds", "multiscale start, dim ≤ max_dim"),
        ("part", "as two clouds", "balanced start, dim ≤ 3"),
        "141 s → 0.4 s",
    ),
    (
        "Grows with each |xₖ − yₖ|",
        "Manhattan, Min(d, c), log(1 + d)",
        "monotone",
        ("bx", "boxes + coarse start", "dim ≤ 32, > 1 024 points"),
        ("bx", "boxes", "dim ≤ 32"),
        "122 s → 4.8 s",
    ),
    ("Anything else", "(x₀ − y₀)³, exp(−|x − y|²)", None, PAIRS, PAIRS, "—"),
    ("A C++ lambda string", "not read", None, PAIRS, PAIRS, "—"),
]


N = ("ns", "network", "simplex")
F = ("fs", "forest", "simplex")
T = ("tq", "tangent", "quadratics")
L = ("lw", "laws", "forest simplex")
PENALTIES = [
    ("TV", "total variation", [N, T, T, T, T, N]),
    ("KL", "Kullback-Leibler", [T, F, L, L, T, F]),
    ("L2", "quadratic", [T, L, F, L, T, F]),
    ("Law", "KLMixture, ExpSumDivergence", [T, L, L, L, T, L]),
    ("Divergence", "your own function", [T, T, T, T, T, T]),
    ("Fixed", "the mass is kept", [N, F, F, L, T, ("built", "balanced", "deblais.solve")]),
]
YES, NO = ("yes", "yes", None), ("no", "no", None)
UNBALANCED = [
    ("Point clouds", "solve", [YES, YES, YES, YES]),
    ("Grids", "solve_grid", [YES, YES, YES, YES]),
    ("Dense matrix", "solve_matrix", [YES, YES, YES, YES]),
    ("Sparse matrix", "solve_matrix", [("yes", "yes", "the stored routes"), NO, NO, NO]),
    ("A formula", "solve(..., cost=expr)", [YES, YES, YES, YES]),
    ("Real flows", 'flows="real"', [YES, YES, YES, YES]),
    ("Integer flows", 'flows="integer"', [("yes", "yes", "integer masses"), NO, NO, NO]),
    (
        "Unit masses, n = m",
        "an assignment",
        [("yes", "partial matching", "one weight")] + [("part", "real flows", None)] * 3,
    ),
    ("Methods", "Options(method=...)", [("yes", "all", None)] + [("part", '"auto"', None)] * 3),
    (
        "Tuning",
        "unbalanced.tune",
        [("yes", "yes", "searches settings"), ("part", "times", "the given settings"), NO, NO],
    ),
    ("Start from a plan", "start=plan", [NO, YES, YES, YES]),
    ("PyTorch gradients", "CPU or GPU", [("yes", "all", "x, masses, weights, C")] * 4),
]


class Svg:
    def __init__(self, width, theme):
        self.width, self.t, self.parts = width, theme, []

    def rect(self, x, y, w, h, fill, r=6):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')

    def line(self, x1, y, x2, color):
        self.parts.append(f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{color}" stroke-width="1"/>')

    def text(self, x, y, s, size, color, weight=400, anchor="start"):
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{escape(s)}</text>'
        )

    def pill(self, x, y, w, h, kind, word):
        fill, ink = self.t[kind]
        self.rect(x + 6, y + h / 2 - 10, w - 12, 20, fill, 10)
        self.text(x + w / 2, y + h / 2 + 4, word, 10.5, ink, 600, "middle")

    def cell(self, x, y, w, h, kind, title, sub=None):
        fill, ink = self.t[kind]
        self.rect(x + 3, y + 3, w - 6, h - 6, fill)
        if sub:
            self.text(x + w / 2, y + h / 2 - 2, title, 11, ink, 600, "middle")
            self.text(x + w / 2, y + h / 2 + 11, sub, 9.5, ink, 400, "middle")
        else:
            self.text(x + w / 2, y + h / 2 + 4, title, 11, ink, 600, "middle")

    def label(self, x, y, h, title, sub):
        self.text(x, y + h / 2 - 2, title, 12, self.t["ink"], 600)
        self.text(x, y + h / 2 + 12, sub, 10, self.t["muted"])

    def header(self, xs, widths, y, names):
        for k, (x, w, name) in enumerate(zip(xs, widths, names)):
            lines = name.split("\n")
            for i, part in enumerate(lines):
                yy = y + 20 + i * 13 - (len(lines) - 1) * 6.5
                if k == 0:
                    self.text(x, yy, part, 11, self.t["muted"], 600)
                else:
                    self.text(x + w / 2, yy, part, 11, self.t["muted"], 600, "middle")

    def png(self, path, height):
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {height}" '
            f'width="{self.width}" height="{height}" font-family="{FONT}">'
            f'<rect x="0.5" y="0.5" width="{self.width - 1}" height="{height - 1}" rx="10" '
            f'fill="{self.t["card"]}" stroke="{self.t["rule"]}"/>' + "".join(self.parts) + "</svg>\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".svg") as f:
            f.write(svg)
            f.flush()
            subprocess.run(["rsvg-convert", "-z", "2", f.name, "-o", str(path)], check=True)


def support(theme):
    W, LX, LW, BW, CW, RH = 780, 18, 170, 74, 100, 40
    svg = Svg(W, theme)
    xs = [LX, LX + LW] + [LX + LW + BW + k * CW for k in range(5)]
    svg.text(LX, 30, "Table 1. What each input supports, and how it is solved", 15, theme["ink"], 700)
    # One band over the columns of each solver.
    for kind, word, first, count in (("ns", "network simplex", 0, 3), ("fs", "forest simplex", 3, 2)):
        fill, ink = theme[kind]
        x = xs[2 + first]
        svg.rect(x + 3, 46, count * CW - 6, 22, fill, 6)
        svg.text(x + count * CW / 2, 61, word, 11.5, ink, 700, "middle")
    svg.header(
        xs,
        [LW, BW] + [CW] * 5,
        74,
        [
            "Input",
            "Code",
            "Balanced",
            "Partial",
            "Unbalanced\nTV, Fixed",
            "Unbalanced\nKL, L2, laws",
            "Unbalanced\nDivergence",
        ],
    )
    y = 108
    svg.line(LX, y, W - LX, theme["head"])
    for name, sub, build, cells in SUPPORT:
        svg.label(LX, y, RH, name, sub)
        svg.pill(xs[1], y, BW, RH, build, "built in" if build == "built" else "C++ JIT")
        for k, c in enumerate(cells):
            svg.cell(xs[2 + k], y, CW, RH, *c)
        y += RH
        svg.line(LX, y, W - LX, theme["rule"])
    return svg, y + 16


def formulas(theme):
    W, LX, LW, TW, CW, MW, RH = 780, 18, 232, 72, 168, 104, 44
    svg = Svg(W, theme)
    xs = [LX, LX + LW, LX + LW + TW, LX + LW + TW + CW, LX + LW + TW + 2 * CW]
    svg.text(LX, 30, "Table 4. Which formulas are solved faster", 15, theme["ink"], 700)
    # The bands of table 1: the solver of each column.
    for kind, word, k in (("ns", "network simplex", 2), ("fs", "forest simplex", 3)):
        fill, ink = theme[kind]
        svg.rect(xs[k] + 3, 46, CW - 6, 22, fill, 6)
        svg.text(xs[k] + CW / 2, 61, word, 11.5, ink, 700, "middle")
    svg.header(
        xs,
        [LW, TW, CW, CW, MW],
        74,
        [
            "Your formula",
            "analyze_cost",
            "Balanced, partial,\nTV",
            "Other unbalanced\npenalties",
            "20 000 points\nwithout → with",
        ],
    )
    y = 108
    svg.line(LX, y, W - LX, theme["head"])
    for name, example, tag, a, b, time in FORMULAS:
        svg.label(LX, y, RH, name, example)
        if tag:
            svg.pill(xs[1] - 2, y, TW + 4, RH, "built", tag)
        svg.cell(xs[2], y, CW, RH, *a)
        svg.cell(xs[3], y, CW, RH, *b)
        svg.text(xs[4] + MW / 2, y + RH / 2 + 4, time, 11.5, theme["ink"], 600 if time != "—" else 400, "middle")
        y += RH
        svg.line(LX, y, W - LX, theme["rule"])
    return svg, y + 16


def penalty_pairs(theme):
    W, LX, LW, CW, RH = 780, 18, 174, 95, 40
    svg = Svg(W, theme)
    xs = [LX] + [LX + LW + k * CW for k in range(6)]
    svg.text(LX, 30, "Table 2. Which solver takes each pair of penalties", 15, theme["ink"], 700)
    svg.header(xs, [LW] + [CW] * 6, 46, ["Source  ↓     Target  →", "TV", "KL", "L2", "Law", "Divergence", "Fixed"])
    y = 80
    svg.line(LX, y, W - LX, theme["head"])
    for name, sub, cells in PENALTIES:
        svg.label(LX, y, RH, name, sub)
        for k, c in enumerate(cells):
            svg.cell(xs[1 + k], y, CW, RH, *c)
        y += RH
        svg.line(LX, y, W - LX, theme["rule"])
    y += 24
    for x, dy, kind, word, note in (
        (LX, 0, "ns", "network simplex", "total variation"),
        (LX + 372, 0, "fs", "forest simplex", "KL or L2, one kind"),
        (LX, 22, "lw", "laws", "the forest simplex follows the laws directly"),
        (LX + 372, 22, "tq", "tangent quadratics", "repeated forest simplex"),
    ):
        svg.rect(x, y + dy - 11, 14, 14, theme[kind][0], 3)
        svg.text(x + 20, y + dy, word, 11, theme["ink"], 600)
        svg.text(x + 26 + 6.2 * len(word), y + dy, note, 10, theme["muted"])
    return svg, y + 40


def unbalanced(theme):
    W, LX, LW, CW, RH = 780, 18, 184, 140, 40
    svg = Svg(W, theme)
    xs = [LX] + [LX + LW + k * CW for k in range(4)]
    svg.text(LX, 30, "Table 3. What each solver of unbalanced transport supports", 15, theme["ink"], 700)
    svg.text(xs[0], 66, "Input or option", 11, theme["muted"], 600)
    for k, (kind, word, sub) in enumerate(
        (
            ("ns", "network simplex", "TV, TV + Fixed"),
            ("fs", "forest simplex", "KL or L2, one kind"),
            ("lw", "laws", "a law, or KL with L2"),
            ("tq", "tangent quadratics", "TV mixed, Divergence"),
        )
    ):
        svg.cell(xs[1 + k], 42, CW, 44, kind, word, sub)
    y = 92
    svg.line(LX, y, W - LX, theme["head"])
    for name, sub, cells in UNBALANCED:
        svg.label(LX, y, RH, name, sub)
        for k, c in enumerate(cells):
            svg.cell(xs[1 + k], y, CW, RH, *c)
        y += RH
        svg.line(LX, y, W - LX, theme["rule"])
    return svg, y + 16


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, draw in (
        ("support", support),
        ("formulas", formulas),
        ("penalty-pairs", penalty_pairs),
        ("unbalanced", unbalanced),
    ):
        for mode, theme in THEMES.items():
            svg, height = draw(theme)
            svg.png(OUT / f"{name}-{mode}.png", height)
