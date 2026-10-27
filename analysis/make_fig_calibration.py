"""The calibration figure: whether a coder's confidence tracks where the humans disagreed.

Computes   nothing. Reads the calibration results and draws them.
Reads      outputs/calibration_by_agreement_level.csv
           outputs/calibration_vs_human_disagreement.csv
Writes     figures/fig5_calibration.png, figures/fig5_calibration.pdf
Feeds      the calibration figure.

Panel a is the finding. Each signal's mean is plotted against how much the human
coders agreed on the same responses, on a shared 0 to 1 axis so the ranges can
be compared directly. All three slope the right way. Only one of them does so
across a range a reviewer could set a threshold on: the open-weight model's
first-token probabilities carry rank information but their means sit between .974
and .999, inside the top 3% of the scale, so there is no value to put a cut at.

Panel b is the control. Human agreement is already far lower on the rule-based
categories, so a correlation computed across all responses partly restates that.
Recomputing within each category separates item-level calibration from the
category effect. The dotted line at zero matters: two of the three signals fall
below it somewhere, and both do so on a category where knowing you are uncertain
would matter most.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_style as fs
from common import FIGURES, ORDER, OUTPUTS, published

SIGNALS = [
    ("typesafe_confidence", fs.PURPLE, "o", "Typed decision (confidence)"),
    ("gemma_logprob", fs.ORANGE, "s", "Open-weight LLM (probability)"),
    ("embed_logreg_proba", fs.SIG_LOGREG, "^", "Supervised embedding (probability)"),
]


def main():
    levels = pd.read_csv(OUTPUTS / "calibration_by_agreement_level.csv")
    stats = pd.read_csv(OUTPUTS / "calibration_vs_human_disagreement.csv")
    overall = stats[stats.scope == "overall"].set_index("signal")

    fs.apply()
    fig, (ax_a, ax_b) = fs.plt.subplots(1, 2, figsize=(13.4, 5.0),
                                        gridspec_kw={"width_ratios": [1.0, 1.15]})

    # --- a: mean signal by how much the humans agreed -----------------------
    x = levels["human_agree"] * 100
    for col, colour, marker, label in SIGNALS:
        ax_a.plot(x, levels[col], marker=marker, ms=8, lw=2.4, color=colour, label=label)
        rng = overall.loc[col, "dynamic_range"]
        ax_a.annotate(f"range {rng:.2f}", xy=(x.iloc[-1], levels[col].iloc[-1]),
                      xytext=(6, -2), textcoords="offset points",
                      fontsize=10, color=colour, va="center")
    ax_a.set_xlabel("Human coder agreement on the same response (%)", fontsize=12)
    ax_a.set_ylabel("Mean signal", fontsize=12)
    ax_a.set_ylim(0.55, 1.03)
    ax_a.set_xlim(-6, 118)
    ax_a.set_xticks([0, 17, 33, 50, 100])
    ax_a.set_title("a", loc="left", fontsize=17, fontweight="bold", pad=8)
    ax_a.grid(color="#ECECEC", zorder=0)
    ax_a.set_axisbelow(True)
    for s in ("top", "right"):
        ax_a.spines[s].set_visible(False)
    ax_a.legend(loc="lower right", frameon=False, fontsize=10.5)

    # --- b: the same correlation, computed within each category -------------
    y = np.arange(len(ORDER))[::-1]
    h = 0.24
    for k, (col, colour, marker, _) in enumerate(SIGNALS):
        sub = stats[(stats.signal == col) & (stats.scope.str.startswith("within:"))]
        sub = sub.set_index(sub.scope.str.replace("within:", "", regex=False))
        vals = [sub.loc[c, "rho"] if c in sub.index else np.nan for c in ORDER]
        ax_b.barh(y + (1 - k) * h, vals, height=h, color=colour, edgecolor="white", zorder=3)
    ax_b.axvline(0, color="#777777", lw=1.2, ls=":", zorder=4)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(ORDER, fontsize=11)
    ax_b.set_xlabel("Spearman $\\rho$ with human agreement, within category", fontsize=12)
    ax_b.set_xlim(-0.2, 0.8)
    ax_b.set_title("b", loc="left", fontsize=17, fontweight="bold", pad=8)
    ax_b.grid(axis="x", color="#ECECEC", zorder=0)
    ax_b.set_axisbelow(True)
    for s in ("top", "right"):
        ax_b.spines[s].set_visible(False)

    fig.tight_layout()
    fs.save(fig, "fig5_calibration", FIGURES)
    for col, _, _, label in SIGNALS:
        r = overall.loc[col]
        print(f"  {label:<36} rho {r.rho:.3f}  AUC {r.auc_ties:.3f}  range {r.dynamic_range:.3f}")


if __name__ == "__main__":
    main()
