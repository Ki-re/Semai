"""Render the README charts (light + dark SVG) into the Semai repo's assets/.

Numbers mirror the README tables; update both together.
Usage: python tools/readme_charts.py [out_dir]   (default ../Semai/assets)
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "Semai", "assets")

# dataviz reference palette: slot 1 blue (classic), slot 2 orange (abliterated); validated both modes
THEMES = {
    "light": dict(bg="#ffffff", text="#191919", muted="#666666", grid="#e3e3e3", s1="#257de0", s2="#f47230", dim="#c4c4c4"),
    "dark": dict(bg="#0d1117", text="#efefef", muted="#9c9c9c", grid="#30363d", s1="#338ced", s2="#e76624", dim="#4a4f57"),
}

CLASSIC_ROUNDS = [  # (label, decode tok/s)
    ("stock", 21.4), ("r1 OpenMP no-spin", 22.4), ("r2 sparse flash-attn", 22.7),
    ("r3 draft KV q4_0, 4 more GPU layers", 23.3), ("r4 prefill upload overlap", 24.0),
    ("r5 decode sync batching", 26.4),
]
ABL_ROUNDS = [("stock", 18.6), ("abl-r2 sparse-FA + offload", 22.5),
              ("abl-r3 draft KV q4_0, ubatch 768", 23.3), ("abl-r4 combined build", 26.4)]
GAINS = [  # metric, classic %, abliterated % (best vs stock llama.cpp)
    ("Decode", 23, 42), ("Prefill 4K", 11, 57), ("Prefill 16K", 154, 197),
]
QUALITY = [  # label, eval v2 /50, median answer s, series
    ("best-r5", 41, 47.1, "s1"), ("best-r6", 46, 34.2, "s1"),
    ("abl-best-r4", 38, 79.1, "s2"), ("abl-best-r5", 45, 34.4, "s2"),
]
EXPERIMENTS = [  # label, eval v2 /50, adopted?
    ("reasoning effort low", 46, True), ("GSQ-RCO IQ3_XXS", 43, False),
    ("thinking budget 8192", 41, False), ("looped layers T=3", 41, False),
    ("looped layers T=2", 40, False), ("reasoning effort xhigh", 39, False),
    ("temp 1.0 sampling", 39, False), ("n-gram drafts, cap 16", 39, False),
    ("n-gram drafts", 37, False), ("thinking budget 4096", 37, False),
]


def style(ax, t, xgrid=True):
    ax.set_facecolor(t["bg"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], length=0, labelsize=9)
    if xgrid:
        ax.grid(axis="x", color=t["grid"], linewidth=0.8)
        ax.set_axisbelow(True)


def fig(t, w, h):
    f = plt.figure(figsize=(w, h), dpi=100)
    f.patch.set_facecolor(t["bg"])
    return f


def title(f, t, main, sub):
    f.text(0.01, 0.97, main, color=t["text"], fontsize=12.5, fontweight="bold", va="top")
    f.text(0.01, 0.97 - 0.42 / f.get_figheight(), sub, color=t["muted"], fontsize=9.5, va="top")


def hbars(ax, t, rows, color, unit="", fmt="{:.1f}", xmax=None):
    labels = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    ax.barh(labels, vals, height=0.62, color=color, edgecolor=t["bg"], linewidth=2)
    for y, v in enumerate(vals):
        ax.text(v + (xmax or max(vals)) * 0.01, y, fmt.format(v) + unit, va="center", color=t["text"], fontsize=9)
    ax.set_xlim(0, (xmax or max(vals)) * 1.12)
    ax.tick_params(axis="y", colors=t["text"])


def chart_decode(t):
    f = fig(t, 8.2, 5.4)
    title(f, t, "Decode speed, round by round", "tok/s, single user, RX 6700 XT (higher is better)")
    a1 = f.add_axes([0.36, 0.43, 0.58, 0.36])
    a2 = f.add_axes([0.36, 0.06, 0.58, 0.25])
    for ax, rows, c, name in ((a1, CLASSIC_ROUNDS, t["s1"], "Qwen4-35B-A3B UD-IQ4_XS"),
                              (a2, ABL_ROUNDS, t["s2"], "Abliterated UD-Q4_K_M")):
        style(ax, t)
        hbars(ax, t, rows, c, xmax=28)
        f.text(0.01, ax.get_position().y1 + 0.025, name, color=t["text"], fontsize=10, fontweight="bold")
    return f


def chart_gains(t):
    f = fig(t, 8.2, 3.3)
    title(f, t, "Gain over stock llama.cpp", "% faster than b12987 defaults, same model and card")
    ax = f.add_axes([0.16, 0.12, 0.80, 0.52])
    style(ax, t)
    ys = range(len(GAINS))[::-1]
    for y, (m, c, a) in zip(ys, GAINS):
        ax.barh(y + 0.19, c, height=0.36, color=t["s1"], edgecolor=t["bg"], linewidth=2)
        ax.barh(y - 0.19, a, height=0.36, color=t["s2"], edgecolor=t["bg"], linewidth=2)
        ax.text(c + 2, y + 0.19, f"+{c}%", va="center", color=t["text"], fontsize=9)
        ax.text(a + 2, y - 0.19, f"+{a}%", va="center", color=t["text"], fontsize=9)
    ax.set_yticks(list(ys), [g[0] for g in GAINS], color=t["text"])
    ax.set_xlim(0, 225)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"+{v:.0f}%"))
    legend(f, t)
    return f


def legend(f, t, y=0.70):
    for i, (k, name) in enumerate((("s1", "UD-IQ4_XS (best-r6)"), ("s2", "Abliterated (abl-best-r5)"))):
        x = 0.03 + i * 0.30
        f.patches.append(matplotlib.patches.Rectangle((x - 0.02, y), 0.014, 0.045,
                                                      transform=f.transFigure, color=t[k], figure=f))
        f.text(x, y, name, color=t["text"], fontsize=9, va="bottom")


def chart_quality(t):
    f = fig(t, 8.2, 3.2)
    title(f, t, "Low reasoning effort: better answers, sooner",
          "Eval v2: 30 AIME + 20 coding problems, greedy, thinking on")
    a1 = f.add_axes([0.18, 0.10, 0.30, 0.58])
    a2 = f.add_axes([0.66, 0.10, 0.30, 0.58])
    rows = QUALITY[::-1]
    for ax, idx, head, xmax, fmt, unit in ((a1, 1, "Score (out of 50)", 50, "{:.0f}", ""),
                                            (a2, 2, "Median time to answer", 90, "{:.0f}", " s")):
        style(ax, t)
        vals = [r[idx] for r in rows]
        ax.barh(range(len(rows)), vals, height=0.62, color=[t[r[3]] for r in rows], edgecolor=t["bg"], linewidth=2)
        for y, v in enumerate(vals):
            ax.text(v + xmax * 0.015, y, fmt.format(v) + unit, va="center", color=t["text"], fontsize=9)
        ax.set_xlim(0, xmax * 1.12)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=t["text"])
        ax.set_title(head, loc="left", color=t["text"], fontsize=10)
    return f


def chart_experiments(t):
    f = fig(t, 8.2, 4.4)
    title(f, t, "Quality experiments", "Eval v2 score out of 50; dashed line = best-r5 reference (41/50)")
    ax = f.add_axes([0.30, 0.08, 0.64, 0.74])
    style(ax, t)
    ax.grid(axis="y", color=t["grid"], linewidth=0.6, linestyle=(0, (1, 3)))
    rows = EXPERIMENTS[::-1]
    for y, (lab, v, ok) in enumerate(rows):
        ax.scatter([v], [y], s=90, color=t["s1"] if ok else t["dim"], edgecolor=t["bg"], linewidth=2, zorder=3)
        ax.text(v + 0.35, y, f"{v}" + ("  adopted" if ok else ""), va="center",
                color=t["text"], fontsize=9, fontweight="bold" if ok else "normal")
    ax.axvline(41, color=t["muted"], linestyle=(0, (4, 3)), linewidth=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=t["text"])
    ax.set_xlim(35, 50)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    return f


CHARTS = {"decode": chart_decode, "gains": chart_gains, "quality": chart_quality, "experiments": chart_experiments}

if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path", "svg.hashsalt": "semai"})
    os.makedirs(OUT, exist_ok=True)
    for name, fn in CHARTS.items():
        for mode, t in THEMES.items():
            p = os.path.join(OUT, f"chart-{name}-{mode}.svg")
            fn(t).savefig(p, facecolor=t["bg"], metadata={"Date": None, "Creator": None})
            plt.close("all")
            print(p)
