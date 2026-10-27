"""The radar figure: per-category recall against each human coder separately.

Computes   recall per category against each of the four humans in turn.
Reads      data/combined-coding-matrix.csv
Writes     figures/fig4_radar.png, figures/fig4_radar.pdf
Feeds      the radar figure.

One panel per human reference, so the pattern can be checked against each coder
rather than against their consensus. A coder that only matched the consensus
might be tracking the majority rather than the codebook; holding the outer ring
against all four separately rules that out.

Extended from the published figure with the typed-decision series.
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_style as fs
from common import FIGURES, HUMANS, ORDER, load_matrix, per_class_recall

SERIES = [
    ("gpt-5", fs.NAVY, "-", "GPT-5 (frontier LLM)"),
    ("Gemma-4-26B-MoE", fs.STEEL, "-", "Gemma-4-26B-A4B (open-weight LLM)"),
    ("typesafe_jev", fs.PURPLE, "-", "Typed decision (no reasoning trace)"),
    ("embed_logreg_cv", fs.ORANGE, "--", "Embedding + labels (ceiling)"),
    ("embed_zeroshot", fs.RED, "--", "Embedding zero-shot (semantics)"),
]


def main():
    mx = load_matrix()
    series = [s for s in SERIES if s[0] in mx.columns]
    if len(series) != len(SERIES):
        raise SystemExit(f"matrix is missing: {[s[0] for s in SERIES if s[0] not in mx.columns]}")

    fs.apply()
    angles = np.linspace(0, 2 * np.pi, len(ORDER), endpoint=False).tolist()
    closed = angles + angles[:1]
    nice = [c.replace("-", "-\n") if "-" in c else c for c in ORDER]

    fig, axes = fs.plt.subplots(2, 2, figsize=(11.0, 11.6), subplot_kw=dict(polar=True))
    for ax, ref in zip(axes.ravel(), HUMANS):
        for col, colour, ls, _ in series:
            v = per_class_recall(mx, ref, col, ORDER)
            v = v + v[:1]
            ax.plot(closed, v, color=colour, lw=2.4, ls=ls, alpha=0.95, zorder=3)
            if ls == "-":
                ax.fill(closed, v, color=colour, alpha=0.06, zorder=1)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_thetagrids(np.degrees(angles), nice, fontsize=11)
        ax.tick_params(axis="x", pad=4)
        ax.set_ylim(0, 100)
        ax.set_yticks([25, 50, 75, 100])
        ax.set_yticklabels(["25", "50", "75", ""], fontsize=8.5, color="#999999")
        ax.set_title(f"vs {ref}", fontsize=13.5, color=fs.NAVY, pad=14, fontweight="bold")
        ax.grid(color="#D6D6D6", lw=0.8)
        ax.spines["polar"].set_color("#CCCCCC")

    handles = [Line2D([0], [0], color=c, lw=2.8, ls=ls) for _, c, ls, _ in series]
    fig.legend(handles, [lb for _, _, _, lb in series], loc="lower center", ncol=2,
               frameon=False, fontsize=12, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.07, 1, 0.99])

    fs.save(fig, "fig4_radar", FIGURES)


if __name__ == "__main__":
    main()
