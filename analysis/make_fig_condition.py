"""The condition figure: disagreement by experimental condition, and the time-point check.

Computes   automated-human disagreement by each of the five tested conditions,
           with chi-square and Cramer's V; then human tie rate and typed-decision
           confidence by response time-point.
Reads      data/combined-coding-matrix.csv, data/response-corpus.csv,
           outputs/typesafe_per_response.csv
Writes     figures/fig7_condition.png, figures/fig7_condition.pdf
           outputs/condition_tests.csv
Feeds      the condition figure, and the condition statistics in Results.

Panels a to e carry Cramer's V rather than significance, because with N near
4,000 a negligible association still clears p < .001. Every tested condition is
shown, including the significant ones, since reporting only the null tests would
not be defensible.

Each test also gets a one-sided 95% upper bound on V, so a null result can be
read as "no larger than this" and not merely "not detected". The bound inverts
the noncentral chi-square: lambda is the noncentrality at which the observed
chi-square would sit at the 5th percentile (ncx2.cdf(chi2, df, lambda) = .05),
and V_upper = sqrt(lambda / (N * (min(r, c) - 1))). The observed chi-square is
the one chi2_contingency reports, which carries Yates' correction on the two
2 x 2 tables, so the bound matches the statistic the paper prints.

Panel f is the convergent check. Where the humans disagreed most, the
typed-decision coder was least confident, and both are non-monotone across the
three time-points in the same way. The panel plots three discrete points with
intervals and fits nothing, because the non-monotonicity is the result and any
trend line would erase it.

Laid out 2 x 3 at the printed size, because the earlier 1 x 6 strip was 4.4:1
and at full text width left each panel about 3.7 cm tall, which is not enough
vertical room for type that survives printing. Two rows of three gives each panel
roughly 6 x 5 cm and lets nothing fall below 7 pt. The figure is authored at
18.0 x 10.5 cm and saved without bbox_inches="tight", so a fontsize here is the
point size on the page; include it at its natural width, not scaled to a
fraction of one.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.optimize import brentq
from scipy.stats import chi2_contingency, ncx2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_style as fs
from common import (FIGURES, HUMANS, OUTPUTS, add_consensus, apa, load_corpus,
                    load_matrix, wilson_ci)

# Ordered as the Results argues it: the two manipulations that were supposed to
# matter and did not, then the one that did, then the room, then the time-point,
# then the convergent check on the time-point.
CONDITIONS = [("Context", "Object state"), ("Item", "Object"), ("Intention", "Intention"),
              ("RoomCondition", "Room"), ("TimeCondition", "Time-point")]
PANEL = "abcdef"

# 18.0 x 10.5 cm. 18.0 cm is the journal's full text width, so the figure is
# authored at exactly the size it prints at.
FIGSIZE = (7.09, 4.13)
YMAX = 15          # headroom for the value labels and the corner statistics


def v_upper(chi2, dof, n, k, level=0.05):
    """One-sided upper bound on Cramer's V from the noncentral chi-square."""
    f = lambda lam: ncx2.cdf(chi2, dof, lam) - level
    if f(0.0) <= 0:                   # observed chi2 already beyond the 95th percentile
        return 0.0
    hi = max(10.0, 4.0 * chi2)
    while f(hi) > 0:
        hi *= 2.0
    lam = brentq(f, 0.0, hi, xtol=1e-10)
    return float(np.sqrt(lam / (n * (k - 1))))


def titled(ax, i, name):
    """Panel letter and name as one left-aligned title.

    They have to be one artist. Matplotlib keeps a separate Text for each of
    loc="left"/"center"/"right", so setting the name centred and then the letter
    on the left draws both and they overlap.
    """
    ax.set_title(f"$\\bf{{({PANEL[i]})}}$  {name}", fontsize=fs.PT_PANEL, loc="left")


def main():
    mx = add_consensus(load_matrix())
    resp = load_corpus()
    cols = [c for c, _ in CONDITIONS]
    m = mx.merge(resp[["SubjectID", "TrialNumber"] + cols], on=["SubjectID", "TrialNumber"],
                 how="left")
    if m[cols].isna().any().any():
        raise SystemExit("condition columns did not merge for every response")

    scored = m.dropna(subset=["human_consensus", "llm_consensus"]).copy()
    scored["disagree"] = scored.human_consensus.astype(str) != scored.llm_consensus.astype(str)
    overall = scored.disagree.mean() * 100
    n_total = len(scored)

    fs.apply_print()
    fig, axes = fs.plt.subplots(2, 3, figsize=FIGSIZE, constrained_layout=True)
    axes = axes.ravel()

    rows = []
    for i, (ax, (col, title)) in enumerate(zip(axes, CONDITIONS)):
        g = scored.groupby(col)["disagree"].mean() * 100
        tab = pd.crosstab(scored[col], scored["disagree"])
        chi2, p, dof, _ = chi2_contingency(tab)
        v = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
        n = int(tab.values.sum())
        rows.append(dict(condition=col, chi2=round(chi2, 2), df=dof, n=n,
                         cramers_v=round(v, 3), p_value=p,
                         cramers_v_upper95=round(v_upper(chi2, dof, n, min(tab.shape)), 3)))
        sig = p < .05
        bars = ax.bar([str(x) for x in g.index], g.values,
                      color=(fs.SLATE if sig else fs.BLUE), edgecolor="white", width=0.68,
                      zorder=3)
        ax.axhline(overall, color=fs.RED, ls="--", lw=1.0, zorder=2)
        for b, val in zip(bars, g.values):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.3, f"{val:.1f}", ha="center",
                    va="bottom", fontsize=fs.PT_INPANEL, color="#1c1c1c")

        # The test goes in the corner rather than in the title: the title has to
        # stay one line for six panels to fit in two rows.
        pstr = "$p$ < .001" if p < .001 else f"$p$ = {apa(p, 3)}"
        ax.text(0.97, 0.97, f"$V$ = {apa(v)}\n{pstr}", transform=ax.transAxes,
                ha="right", va="top", fontsize=fs.PT_INPANEL,
                color=(fs.SLATE if sig else "#555555"), linespacing=1.3)

        titled(ax, i, title)
        ax.set_ylim(0, YMAX)
        ax.tick_params(labelsize=fs.PT_TICK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#ECECEC", zorder=0)

    for ax in (axes[0], axes[3]):
        ax.set_ylabel("Automated–human\ndisagreement (%)", fontsize=fs.PT_LABEL)
    axes[4].set_xlabel("Response time-point", fontsize=fs.PT_LABEL)

    # --- panel f: the convergent check -------------------------------------
    ts = pd.read_csv(OUTPUTS / "typesafe_per_response.csv")
    conv = m.merge(ts[["SubjectID", "TrialNumber", "confidence"]],
                   on=["SubjectID", "TrialNumber"], how="inner")
    conv["tied"] = conv["human_consensus"].isna()

    ax = axes[5]
    levels = sorted(conv.TimeCondition.unique())
    ties = conv.groupby("TimeCondition")["tied"].agg(["sum", "size"])
    rate = [100 * ties.loc[t, "sum"] / ties.loc[t, "size"] for t in levels]
    err = np.array([wilson_ci(ties.loc[t, "sum"], ties.loc[t, "size"]) for t in levels]).T
    xs = np.arange(len(levels))
    ax.errorbar(xs, rate, yerr=[np.array(rate) - err[0], err[1] - np.array(rate)],
                fmt="o", ms=4, color=fs.RED, capsize=2.5, lw=1.0, zorder=3)
    ax.set_ylim(0, 16)
    ax.set_xlim(-0.4, len(levels) - 0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(int(t)) for t in levels])
    ax.set_ylabel("Human tie rate (%)", fontsize=fs.PT_LABEL, color=fs.RED)
    ax.tick_params(axis="y", labelcolor=fs.RED, labelsize=fs.PT_TICK)
    ax.tick_params(axis="x", labelsize=fs.PT_TICK)
    ax.set_xlabel("Response time-point", fontsize=fs.PT_LABEL)

    ax2 = ax.twinx()
    conf = [conv.loc[conv.TimeCondition == t, "confidence"].mean() for t in levels]
    ax2.plot(xs, conf, "s", ms=4, color=fs.PURPLE, zorder=3)
    ax2.set_ylim(0.80, 0.96)
    ax2.set_ylabel("Typed-coder confidence", fontsize=fs.PT_LABEL, color=fs.PURPLE)
    ax2.tick_params(axis="y", labelcolor=fs.PURPLE, labelsize=fs.PT_TICK)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    chi2_t, p_t, dof_t, _ = chi2_contingency(pd.crosstab(conv.TimeCondition, conv.tied))
    ax.text(0.97, 0.03, f"$\\chi^2$({dof_t}) = {chi2_t:.1f}\n$p$ < .001",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=fs.PT_INPANEL,
            color=fs.SLATE, linespacing=1.3)
    titled(ax, 5, "Where humans split")
    ax.grid(axis="y", color="#ECECEC", zorder=0)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)

    # One legend for the whole figure. The overall-disagreement line used to be
    # annotated in every panel, which spent six labels saying one thing; this
    # also gives the shading a stated meaning instead of an implied one.
    handles = [
        Patch(facecolor=fs.SLATE, label="associated with disagreement ($p$ < .05)"),
        Patch(facecolor=fs.BLUE, label="no association"),
        Line2D([], [], color=fs.RED, ls="--", lw=1.0,
               label=f"overall disagreement, {overall:.1f}%"),
        Line2D([], [], color=fs.RED, marker="o", ms=4, ls="none",
               label="human tie rate, 95% CI (f)"),
        Line2D([], [], color=fs.PURPLE, marker="s", ms=4, ls="none",
               label="mean confidence (f)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3,
               fontsize=fs.PT_LEGEND, frameon=False, handlelength=1.6,
               columnspacing=1.4, handletextpad=0.5)

    pd.DataFrame(rows).to_csv(OUTPUTS / "condition_tests.csv", index=False)
    fs.assert_min_pt(fig, floor=fs.PT_TICK)
    fs.save_exact(fig, "fig7_condition", FIGURES)
    print(f"N = {n_total:,}, overall disagreement {overall:.1f}%")
    for t, r, c in zip(levels, rate, conf):
        print(f"  T{int(t)}  tie rate {r:5.2f}%   mean confidence {c:.3f}")


if __name__ == "__main__":
    main()
