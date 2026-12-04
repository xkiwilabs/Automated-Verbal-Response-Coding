"""The condition figure: disagreement by experimental condition, and the time-point check.

Computes   disagreement with the human consensus by each of the five tested
           conditions, for the LLM consensus and for the typed-decision coder,
           with chi-square and Cramer's V; then the typed-decision coder's mean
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

Panels a to e show both coders side by side: the LLM consensus, which is the
label of record, and the typed-decision coder, whose confidence the paper
recommends for directing review, so its own disagreement is tested too.

Panel f is the convergent check: the typed-decision coder's mean confidence, with
a 95% CI, at each time-point. It is lowest at the first time-point, where the
human coders tied most often (the tie rates are reported in the text). The
panel plots three discrete points and fits nothing. An earlier version drew the
human tie rate on a second axis; two y-axes in one small panel were hard to
read, so the tie rates moved to the text.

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


# The two coders whose disagreement with the human consensus is tested. The LLM
# consensus is the label of record a study following Box 1 would take; the
# typed-decision coder is tested separately because it is the coder whose
# confidence the paper recommends using to direct review.
CODERS = [("llm_consensus", "LLM consensus", fs.BLUE),
          ("typesafe_jev", "Typed-decision coder", fs.PURPLE)]


def main():
    mx = add_consensus(load_matrix())
    resp = load_corpus()
    cols = [c for c, _ in CONDITIONS]
    m = mx.merge(resp[["SubjectID", "TrialNumber"] + cols], on=["SubjectID", "TrialNumber"],
                 how="left")
    if m[cols].isna().any().any():
        raise SystemExit("condition columns did not merge for every response")

    scored = {}
    for coder, _, _ in CODERS:
        s = m.dropna(subset=["human_consensus", coder]).copy()
        s["disagree"] = s.human_consensus.astype(str) != s[coder].astype(str)
        scored[coder] = s

    fs.apply_print()
    fig, axes = fs.plt.subplots(2, 3, figsize=FIGSIZE, constrained_layout=True)
    axes = axes.ravel()

    rows = []
    w = 0.38
    for i, (ax, (col, title)) in enumerate(zip(axes, CONDITIONS)):
        levels = sorted(m[col].unique(), key=str)
        xs = np.arange(len(levels))
        notes = []
        for k, (coder, label, colour) in enumerate(CODERS):
            s = scored[coder]
            g = s.groupby(col)["disagree"].mean().reindex(levels) * 100
            tab = pd.crosstab(s[col], s["disagree"])
            chi2, p, dof, _ = chi2_contingency(tab)
            n = int(tab.values.sum())
            v = np.sqrt(chi2 / (n * (min(tab.shape) - 1)))
            rows.append(dict(coder=coder, condition=col, chi2=round(chi2, 2), df=dof, n=n,
                             disagreement_pct=round(s.disagree.mean() * 100, 2),
                             cramers_v=round(v, 3), p_value=p,
                             cramers_v_upper95=round(v_upper(chi2, dof, n, min(tab.shape)), 3)))
            off = (k - 0.5) * w
            bars = ax.bar(xs + off, g.values, width=w, color=colour, edgecolor="white", zorder=3)
            for b, val in zip(bars, g.values):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.25, f"{val:.1f}", ha="center",
                        va="bottom", fontsize=fs.PT_INPANEL - 1, color="#1c1c1c")
            pstr = "$p$ < .001" if p < .001 else f"$p$ = {apa(p, 3)}"
            notes.append((f"$V$ = {apa(v)}, {pstr}", colour))
        # One line of statistics per coder, in that coder's colour.
        for j, (txt, colour) in enumerate(notes):
            ax.text(0.98, 0.98 - 0.11 * j, txt, transform=ax.transAxes, ha="right", va="top",
                    fontsize=fs.PT_INPANEL, color=colour)
        titled(ax, i, title)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in levels])
        ax.set_ylim(0, YMAX)
        ax.tick_params(labelsize=fs.PT_TICK)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.grid(axis="y", color="#ECECEC", zorder=0)

    for ax in (axes[0], axes[3]):
        ax.set_ylabel("Disagreement with\nhuman consensus (%)", fontsize=fs.PT_LABEL)
    axes[4].set_xlabel("Response time-point", fontsize=fs.PT_LABEL)

    # --- panel f: the typed-decision coder's confidence by time-point --------
    ts = pd.read_csv(OUTPUTS / "typesafe_per_response.csv")
    conv = m.merge(ts[["SubjectID", "TrialNumber", "confidence"]],
                   on=["SubjectID", "TrialNumber"], how="inner")
    ax = axes[5]
    levels = sorted(conv.TimeCondition.unique())
    xs = np.arange(len(levels))
    conf = conv.groupby("TimeCondition")["confidence"]
    mean = conf.mean().reindex(levels).values
    half = (1.96 * conf.std(ddof=1) / np.sqrt(conf.size())).reindex(levels).values
    ax.errorbar(xs, mean, yerr=half, fmt="s", ms=4.5, color=fs.PURPLE, capsize=2.5,
                lw=1.0, zorder=3)
    for x_, y_ in zip(xs, mean):
        ax.text(x_ + 0.12, y_, f"{y_:.2f}".lstrip("0"), va="center", ha="left",
                fontsize=fs.PT_INPANEL, color=fs.PURPLE)
    ax.set_ylim(0.80, 0.96)
    ax.set_xlim(-0.4, len(levels) - 0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(int(t)) for t in levels])
    ax.set_ylabel("Mean confidence score", fontsize=fs.PT_LABEL)
    ax.tick_params(labelsize=fs.PT_TICK)
    ax.set_xlabel("Response time-point", fontsize=fs.PT_LABEL)
    titled(ax, 5, "Typed-decision confidence")
    ax.grid(axis="y", color="#ECECEC", zorder=0)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)

    handles = [Patch(facecolor=c, label=f"{lab} (overall {scored[k].disagree.mean() * 100:.1f}%)")
               for k, lab, c in CODERS]
    handles.append(Line2D([], [], color=fs.PURPLE, marker="s", ms=4, ls="none",
                          label="mean confidence, 95% CI (f)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3,
               fontsize=fs.PT_LEGEND, frameon=False, handlelength=1.6,
               columnspacing=1.4, handletextpad=0.5)

    pd.DataFrame(rows).to_csv(OUTPUTS / "condition_tests.csv", index=False)
    fs.assert_min_pt(fig, floor=fs.PT_TICK - 1)
    fs.save_exact(fig, "fig7_condition", FIGURES)
    for k, lab, _ in CODERS:
        print(f"{lab}: N = {len(scored[k]):,}, overall disagreement "
              f"{scored[k].disagree.mean() * 100:.1f}%")
    for t, c, h in zip(levels, mean, half):
        print(f"  T{int(t)}  mean confidence {c:.3f} (95% CI half-width {h:.3f})")


if __name__ == "__main__":
    main()
