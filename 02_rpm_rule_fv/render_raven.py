"""Render a text digit matrix as a RAVEN-style picture (for slides only).

Digit n is drawn as n identical shapes in the cell, like RAVEN's Number attribute. The model
never sees these pictures: it reads the digit text version. Every figure carries that note.

Usage (from Python):
    from render_raven import render
    render(matrix, "out.png", answer_options=[8, 2], title="...")
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, RegularPolygon

RULE_COLOR = {"constant": "#4C72B0", "progression": "#DD8452", "distribute_three": "#55A868",
              "arithmetic": "#C44E52", "copy": "#8172B3", None: "#333333"}
NOTE = "Illustration only; the model reads the digit text version"


def _positions(n):
    """Grid positions inside a unit cell for n shapes (1..9)."""
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    pts = []
    for i in range(n):
        r, c = divmod(i, cols)
        n_in_row = min(cols, n - r * cols)
        x = (c + 0.5 + (cols - n_in_row) / 2) / cols
        y = 1 - (r + 0.5 + (cols - rows) / 2) / cols
        pts.append((x, y, 0.32 / cols))
    return pts


def _shape(ax, x, y, s, kind, color):
    if kind == "circle":
        ax.add_patch(Circle((x, y), s, fc="none", ec=color, lw=1.6))
    elif kind == "triangle":
        ax.add_patch(RegularPolygon((x, y), 3, radius=s * 1.15, fc="none", ec=color, lw=1.6))
    elif kind == "square":
        ax.add_patch(Rectangle((x - s * .85, y - s * .85), s * 1.7, s * 1.7, fc="none", ec=color, lw=1.6))
    else:
        ax.add_patch(RegularPolygon((x, y), 6, radius=s * 1.05, fc="none", ec=color, lw=1.6))


def _cell(ax, ox, oy, n, kind="circle", color="#333333", question=False, fill="white"):
    ax.add_patch(Rectangle((ox, oy), 1, 1, fc=fill, ec="#888888", lw=1.0))
    if question:
        ax.text(ox + .5, oy + .5, "?", ha="center", va="center", fontsize=28, color="#888888")
        return
    for x, y, s in _positions(n):
        _shape(ax, ox + x, oy + y, s, kind, color)


def render(matrix, path, answer_options=None, highlight=None, title=None, rule=None, shape="circle",
           show_digits=True, grey_rows=(), fills=None, complete=False, ax=None, note=True):
    """matrix: 3x3 list; the bottom-right cell is drawn as '?' unless complete=True.
    answer_options: digits shown below. grey_rows: rows drawn in light grey (e.g. context rows whose
    labels were shuffled). fills: 3x3 cell background colours. ax: draw into an existing axes."""
    color = RULE_COLOR.get(rule, "#333333")
    n_opt = len(answer_options or [])
    fig_h = 3.6 + (1.5 if n_opt else 0)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(3.6 + 0.1, fig_h))
    for i in range(3):
        for j in range(3):
            q = (i == 2 and j == 2) and not complete
            _cell(ax, j, 2 - i + (1.4 if n_opt else 0), matrix[i][j], shape, "#c8c8c8" if i in grey_rows else color,
                  question=q, fill=fills[i][j] if fills else "white")
            if show_digits and not q:
                ax.text(j + .04, 2 - i + (1.4 if n_opt else 0) + .04, str(matrix[i][j]), fontsize=7, color="#999999")
    if n_opt:
        w = 3 / n_opt
        for k, v in enumerate(answer_options):
            ox = k * w + (w - 0.9) / 2
            ax.add_patch(Rectangle((ox, 0.1), 0.9, 0.9, fc="#f7f7f7",
                                   ec=(RULE_COLOR.get(highlight[k]) if highlight else "#888888"), lw=2.0))
            for x, y, s in _positions(v):
                _shape(ax, ox + x * .9, 0.1 + y * .9, s * .9, shape, "#333333")
            ax.text(ox + .45, -0.12, str(v), ha="center", fontsize=8, color="#666666")
    ax.set_xlim(-0.05, 3.05)
    ax.set_ylim(-0.3, 3.05 + (1.4 if n_opt else 0))
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)
    if not own:
        return
    if note:
        fig.text(0.5, 0.01, NOTE, ha="center", fontsize=6.5, color="#777777", style="italic")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import os
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "figs"
    os.makedirs(out, exist_ok=True)
    # Webb Fig. 2(d)-style conflict item: rows are permutations of {2,4,6} (distribute-three -> 2),
    # but the query row alone looks like progression (-> 8).
    render([[2, 4, 6], [6, 2, 4], [4, 6, 0]], os.path.join(out, "example_dist_vs_prog.png"),
           answer_options=[2, 8], highlight=["distribute_three", "progression"],
           title="distribute-three says 2, progression says 8", rule="distribute_three")
    render([[3, 3, 3], [7, 7, 7], [2, 2, 0]], os.path.join(out, "example_constant.png"),
           answer_options=[2, 4], highlight=["constant", "arithmetic"],
           title="constant says 2, arithmetic (a+b) says 4", rule="constant", shape="square")
    print("wrote", out)
