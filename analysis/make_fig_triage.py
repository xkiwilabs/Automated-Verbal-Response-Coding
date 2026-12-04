"""The triage figure: what confidence-guided triage buys.

Computes   for each review fraction, the share of a coder's errors a human
           reviewer would catch, and the accuracy remaining on the responses
           nobody reviewed. Two coders: the typed-decision coder, ranked by its
           confidence, and the open-weight LLM, ranked by the probability it
           gave its chosen label.
Reads      data/combined-coding-matrix.csv
           outputs/typesafe_per_response.csv
           outputs/gemma_logprobs.csv
Writes     figures/fig6_triage.png, figures/fig6_triage.pdf
           outputs/triage_curve.csv, outputs/triage_curve_gemma.csv
Feeds      the triage figure, and the review-fraction numbers in Results and the
           Discussion.

Responses are ranked by the coder's own confidence, least confident first. At a
review fraction of f, the least-confident f of the corpus goes to a human and is
assumed correct after review. Two quantities follow: how many of the coder's
errors sat inside that reviewed set, and how accurate the unreviewed remainder is.
A third column records how many of the 334 human ties the reviewed set holds,
which is the paper's evidence that the ranking finds ambiguity in the scheme and
not only error in the coder. The ranking is a stable sort on the matrix's row
order, which matters here: 36 responses share the typed coder's confidence at
the 20% cut, and a different tie-break moves the tie count by a few.

The open-weight probabilities are kept at full precision. Rounded to four places
most of them read 1.0000, but the ordering below that is intact and is what the
ranking uses; only 26% are exactly 1.0, and those sit beyond the 50% shown here.
The Gemma probability run (Gemma-4-26B-A4B) used a bare-label prompt with no
reasoning step, so its unaided accuracy (88.5%) is lower than the same model's
main coding run (91.9%) and its curve is not a like-for-like comparison of the
two coders' labels, only of the two rankings.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_style as fs
from common import (FIGURES, HUMANS, MISSING, OUTPUTS, encode, load_matrix,
                    majority_int)

# The fraction the paper quotes. One place, one name, used by the annotation and
# by the reported numbers so the figure and the text cannot disagree.
OPERATING_POINT = 0.20
REVIEW_FRACTIONS = np.arange(0.0, 0.501, 0.01)


def triage_table(confidence, correct, scorable):
    """One row per review fraction. correct and scorable are boolean arrays."""
    order = np.argsort(confidence, kind="stable")     # least confident first
    n = len(confidence)
    n_errors = int((~correct & scorable).sum())
    ties = ~scorable
    n_ties = int(ties.sum())
    rows = []
    for f in REVIEW_FRACTIONS:
        k = int(round(n * f))
        reviewed = np.zeros(n, dtype=bool)
        reviewed[order[:k]] = True
        caught = int((~correct & scorable & reviewed).sum())
        rest = scorable & ~reviewed
        rows.append({
            "review_fraction": round(f, 3),
            "n_reviewed": k,
            "pct_errors_caught": 100.0 * caught / n_errors if n_errors else np.nan,
            "residual_accuracy": 100.0 * (correct & rest).sum() / rest.sum() if rest.sum() else np.nan,
            "n_ties_reviewed": int((ties & reviewed).sum()),
            "pct_ties_reviewed": 100.0 * (ties & reviewed).sum() / n_ties if n_ties else np.nan,
        })
    return pd.DataFrame(rows), n_errors


def coder_curve(m, consensus, scorable, code, label_col, conf_col, out_name):
    """Score one coder against the human consensus and build its triage curve."""
    predicted = np.array([code.get(str(c).lower(), MISSING) for c in m[label_col]])
    correct = predicted == consensus
    unaided = 100.0 * (correct & scorable).sum() / scorable.sum()
    curve, n_errors = triage_table(m[conf_col].to_numpy(), correct, scorable)
    curve.to_csv(OUTPUTS / out_name, index=False)
    at = curve.loc[(curve.review_fraction - OPERATING_POINT).abs().idxmin()]
    if not np.isclose(at.review_fraction, OPERATING_POINT):
        raise SystemExit(f"operating point {OPERATING_POINT} not on the grid")
    return curve, at, unaided, n_errors


def main():
    mx = load_matrix()
    ts = pd.read_csv(OUTPUTS / "typesafe_per_response.csv")
    gm = pd.read_csv(OUTPUTS / "gemma_logprobs.csv")
    m = (mx.merge(ts[["SubjectID", "TrialNumber", "confidence"]],
                  on=["SubjectID", "TrialNumber"], how="inner")
           .merge(gm[["SubjectID", "TrialNumber", "gemma_class", "gemma_p_chosen"]],
                  on=["SubjectID", "TrialNumber"], how="inner"))
    if len(m) != len(mx):
        raise SystemExit(f"merge lost rows: {len(mx)} -> {len(m)}")

    data, cats = encode(m, HUMANS)
    code = {c: i for i, c in enumerate(cats)}
    consensus = majority_int(data)
    scorable = consensus != MISSING          # ties have no consensus to score against

    coders = [
        ("typed-decision coder", fs.PURPLE,
         coder_curve(m, consensus, scorable, code, "typesafe_jev", "confidence",
                     "triage_curve.csv")),
        ("open-weight LLM (Gemma)", fs.SIG_GEMMA,
         coder_curve(m, consensus, scorable, code, "gemma_class", "gemma_p_chosen",
                     "triage_curve_gemma.csv")),
    ]

    fs.apply()
    fig, (ax_e, ax_a) = fs.plt.subplots(
        2, 1, figsize=(7.2, 6.6), sharex=True,
        gridspec_kw={"height_ratios": [1, 1], "hspace": 0.16})
    xop = OPERATING_POINT * 100

    # Two quantities, two axes. Sharing one would invite a comparison between a
    # share of errors and a level of accuracy, and would flatten the lower panel:
    # the accuracy gain spans a few points and disappears on a 0-100 scale. One
    # colour per coder across both panels, matching the calibration and condition
    # figures (typed-decision coder purple, open-weight model orange).
    for i, (name, col, (curve, at, unaided, _)) in enumerate(coders):
        x = curve.review_fraction * 100
        ax_e.plot(x, curve.pct_errors_caught, color=col, lw=2.6, label=name)
        ax_e.plot([xop], [at.pct_errors_caught], "o", color=col, ms=8, zorder=5)
        # Labels sit on the side of each point the other curve does not occupy:
        # above-left for the upper curve, below-right for the lower one.
        upper = i == 0
        ax_e.annotate(f"{at.pct_errors_caught:.1f}%", xy=(xop, at.pct_errors_caught),
                      xytext=(xop - 1.2, at.pct_errors_caught + 4) if upper
                      else (xop + 1.2, at.pct_errors_caught - 11),
                      ha="right" if upper else "left", fontsize=11.5, color=col)

        ax_a.plot(x, curve.residual_accuracy, color=col, lw=2.6)
        ax_a.axhline(unaided, color=col, lw=1.2, ls=":", zorder=1)
        ax_a.text(49.5, unaided + 0.25, f"no review: {unaided:.1f}%",
                  ha="right", va="bottom", color=col, fontsize=10.5)
        ax_a.plot([xop], [at.residual_accuracy], "o", color=col, ms=8, zorder=5)
        ax_a.annotate(f"{at.residual_accuracy:.1f}%", xy=(xop, at.residual_accuracy),
                      xytext=(xop - 1.2, at.residual_accuracy + 0.5) if upper
                      else (xop + 1.2, at.residual_accuracy - 1.6),
                      ha="right" if upper else "left", fontsize=11.5, color=col)

    ax_e.set_ylabel("Errors caught (%)")
    ax_e.set_ylim(0, 102)
    ax_e.set_yticks(range(0, 101, 25))
    ax_e.legend(loc="lower right", frameon=True, fontsize=10.5, framealpha=0.95,
                edgecolor="#dddddd")

    ax_a.set_ylabel("Accuracy of the\nunreviewed remainder (%)")
    lo = np.floor(min(u for _, _, (_, _, u, _) in coders)) - 1
    ax_a.set_ylim(lo, 100.4)
    ax_a.set_yticks(np.arange(lo + 1, 100.1, 2))

    # The operating point is the one the Results quote, so it is the most
    # prominent thing on the panel: the reviewed share is shaded, the rule is
    # solid rather than faint, and the label sits at the top where it is read
    # first. It is an example, not Box 1's rule, which sets f from a sample.
    for ax in (ax_e, ax_a):
        ax.axvspan(0, xop, color=fs.SLATE, alpha=.07, zorder=0)
        ax.axvline(xop, color=fs.SLATE, lw=1.6, zorder=2)
        ax.grid(axis="y", color="#DDDDDD", lw=.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 50)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    # 10 pt so the label fits inside the shaded band; at 11 pt it ran past the axis.
    ax_e.text(xop / 2, 97, f"review the least-confident {xop:.0f}%",
              ha="center", va="top", fontsize=10, color=fs.SLATE, fontweight="bold")
    ax_a.set_xlabel("Responses sent to a human reviewer (%), least confident first")

    fs.save(fig, "fig6_triage", FIGURES)
    for name, _, (curve, at, unaided, n_errors) in coders:
        at10 = curve.loc[(curve.review_fraction - 0.10).abs().idxmin()]
        print(f"{name}: unaided {unaided:.1f}%  errors {n_errors}  "
              f"10%: {at10.pct_errors_caught:.1f}% caught, {at10.residual_accuracy:.1f}% residual  "
              f"{OPERATING_POINT:.0%}: {at.pct_errors_caught:.1f}% caught, "
              f"{at.residual_accuracy:.1f}% residual, "
              f"{at.n_ties_reviewed:.0f} of {(~scorable).sum()} ties "
              f"({at.pct_ties_reviewed:.1f}%) reviewed")


if __name__ == "__main__":
    main()
