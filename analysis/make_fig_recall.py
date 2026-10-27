"""The per-category recall figure: recall per category, for coders that work in different ways.

Computes   recall against the human consensus, per category, for four coders.
Reads      data/combined-coding-matrix.csv
Writes     figures/fig3_recall.png, figures/fig3_recall.pdf
Feeds      the per-category recall figure.

The four series are chosen to span the mechanisms rather than to rank the
coders: a reasoning LLM, a typed-decision model that neither reasons nor
measures semantic similarity, a supervised semantic classifier, and a zero-shot
semantic one. All four hold the content categories. They separate on the
rule-based ones, and the typed-decision coder separating with the LLM rather
than with the embeddings is the point.

Extended from the published figure with the typed-decision series. Layout,
colours and the recall calculation are otherwise unchanged.
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_style as fs
from common import FIGURES, ORDER, add_consensus, load_matrix, per_class_recall

SERIES = [
    ("gpt-5", fs.BLUE, None, "GPT-5 (zero-shot LLM)"),
    ("typesafe_jev", fs.PURPLE, None, "Typed decision (no reasoning trace)"),
    ("embed_logreg_cv", fs.ORANGE, "//", "Embedding + labels (ceiling)"),
    ("embed_zeroshot", fs.RED, "//", "Embedding zero-shot (semantics)"),
]


def main():
    mx = add_consensus(load_matrix())
    series = [s for s in SERIES if s[0] in mx.columns]
    if len(series) != len(SERIES):
        raise SystemExit(f"matrix is missing: {[s[0] for s in SERIES if s[0] not in mx.columns]}")

    fs.apply()
    x = np.arange(len(ORDER))
    w = 0.78 / len(series)
    fig, ax = fs.plt.subplots(figsize=(12.2, 4.9))
    for k, (col, colour, hatch, _) in enumerate(series):
        vals = per_class_recall(mx, "human_consensus", col, ORDER)
        offset = (k - (len(series) - 1) / 2) * w
        bars = ax.bar(x + offset, vals, width=w, color=colour, edgecolor="white",
                      hatch=hatch, zorder=3, alpha=0.95)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center",
                        va="bottom", fontsize=7.8, color="#333333")

    ax.axvline(3.5, color="#BBBBBB", lw=1.2, zorder=1)
    ax.text(1.5, 109, "content categories\n(signalled by wording)", ha="center", va="bottom",
            fontsize=10.5, color="#777777", style="italic")
    ax.text(5.5, 109, "rule-based categories\n(structure / discourse)", ha="center", va="bottom",
            fontsize=10.5, color="#777777", style="italic")
    ax.set_xticks(x)
    ax.set_xticklabels(ORDER, rotation=18, ha="right", fontsize=11)
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Recall vs human consensus (%)", fontsize=12.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#ECECEC", zorder=0)
    handles = [Patch(facecolor=c, hatch=h, label=lb) for _, c, h, lb in series]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2,
              frameon=False, fontsize=11)
    fig.tight_layout()

    fs.save(fig, "fig3_recall", FIGURES)
    for col, _, _, label in series:
        vals = per_class_recall(mx, "human_consensus", col, ORDER)
        print(f"  {label:<38}" + " ".join(f"{v:5.1f}" for v in vals))
    print("  " + " " * 38 + " ".join(f"{c[:5]:>5}" for c in ORDER))


if __name__ == "__main__":
    main()
