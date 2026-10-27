"""The clustering figure: the responses coders cannot reproduce are the contested ones.

Computes   for each response in the repeat-coding sample, how many of the nine
           coders failed to return the same label on all three passes, against
           how much the four human coders agreed about it.
Reads      outputs/stability_runs.csv
           data/combined-coding-matrix.csv
Writes     figures/figS2_clustering.png, figures/figS2_clustering.pdf
Feeds      the clustering result in the Discussion.

Two panels, because the finding has two halves and one panel cannot carry both.

Left: how many coders flipped each response. If the nine coders failed
independently the count would be close to Poisson-binomial, drawn here as the
comparison. The observed distribution has a much heavier tail: three responses
defeated five different coders. That is the clustering.

Right: what those responses are. Human agreement drops sharply the moment even
one coder flips, from a mean of .91 to .61, and stays low. It does not fall
monotonically after that and the panel does not pretend otherwise: the last two
groups hold nine and three responses, and their medians move around accordingly.
The grey points behind the boxes are the responses themselves, so the reader can
see how thin the tail is rather than read a summary of four numbers as a trend.

The right panel is the one that carries the claim. The left panel exists to
establish that there is something to explain, since a reader who is not
persuaded the flips cluster will read the right panel as a category effect.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_style as fs
from common import FIGURES, NOT_REPORTED, OUTPUTS, load_matrix
from run_stability_analysis import human_agreement_per_item

N_RUNS = 3


def main():
    runs = pd.read_csv(OUTPUTS / "stability_runs.csv")
    runs = runs[~runs.coder.isin(NOT_REPORTED)]
    runs = runs[runs.Class.notna() & (runs.Class != "")]
    wide = runs.pivot_table(index=["SubjectID", "TrialNumber"], columns=["coder", "run"],
                            values="Class", aggfunc="first")
    coders = sorted({c for c, _ in wide.columns})

    flips = pd.Series(0, index=wide.index)
    rates = []
    for c in coders:
        s = wide[c]
        same = np.ones(len(s), dtype=bool)
        for a in range(1, N_RUNS + 1):
            for b in range(a + 1, N_RUNS + 1):
                same &= (s[a].values == s[b].values)
        flips += (~same).astype(int)
        rates.append(float((~same).mean()))

    mx = load_matrix()
    mx["h_agree"] = human_agreement_per_item(mx)
    h = mx.set_index(["SubjectID", "TrialNumber"]).h_agree.reindex(wide.index)

    # What independent failure would look like, at each coder's own rate. The
    # Poisson-binomial, not a binomial on the pooled rate: the coders' rates
    # differ five-fold and pooling them flatters the comparison.
    n = len(coders)
    pmf = np.zeros(n + 1)
    pmf[0] = 1.0
    for p in rates:
        pmf[1:] = pmf[1:] * (1 - p) + pmf[:-1] * p
        pmf[0] *= (1 - p)
    expected = pmf * len(wide)

    fs.apply()
    fig, (ax_l, ax_r) = fs.plt.subplots(1, 2, figsize=(11.4, 4.5),
                                        gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.26})

    kmax = int(flips.max())
    obs = np.array([(flips == k).sum() for k in range(kmax + 1)])
    x = np.arange(kmax + 1)
    ax_l.bar(x - 0.19, obs, width=0.38, color=fs.PURPLE, label="observed")
    ax_l.bar(x + 0.19, expected[:kmax + 1], width=0.38, color=fs.GREY, alpha=.55,
             label="if coders failed independently")
    ax_l.set_yscale("symlog", linthresh=10)
    ax_l.set_yticks([0, 10, 100, 400])
    ax_l.set_yticklabels(["0", "10", "100", "400"])
    ax_l.set_xticks(x)
    ax_l.set_xlabel("Coders (of 9) whose label changed across three runs")
    ax_l.set_ylabel("Responses")
    ax_l.legend(frameon=False, fontsize=11, loc="upper right")
    ax_l.set_title("Flips cluster on the same responses", fontsize=12.5, loc="left")

    groups, labels, counts = [], [], []
    for k in range(kmax + 1):
        v = h[(flips == k).values].dropna().values
        if len(v) == 0:
            continue                      # keep every populated group, however small,
                                          # so both panels span the same x range
        groups.append(v)
        labels.append(str(k))
        counts.append(len(v))

    pos = np.arange(len(groups))
    rng = np.random.default_rng(0)
    for i, v in enumerate(groups):
        ax_r.scatter(pos[i] + rng.uniform(-.17, .17, len(v)), v, s=7, color=fs.GREY,
                     alpha=.28, zorder=1, linewidths=0)
    bp = ax_r.boxplot(groups, positions=pos, widths=.5, showfliers=False,
                      patch_artist=True, zorder=3,
                      medianprops=dict(color=fs.NAVY, lw=2.0),
                      whiskerprops=dict(color=fs.SLATE, lw=1.1),
                      capprops=dict(color=fs.SLATE, lw=1.1),
                      boxprops=dict(edgecolor=fs.SLATE, lw=1.1))
    for patch in bp["boxes"]:
        patch.set_facecolor(fs.TYPED_FILL)
        patch.set_alpha(.9)
    for i, c in enumerate(counts):
        ax_r.text(pos[i], 1.055, f"n={c}", ha="center", va="bottom",
                  fontsize=9.5, color=fs.GREY)
    means = [v.mean() for v in groups]
    ax_r.plot(pos, means, marker="D", ms=5.5, lw=1.4, color=fs.RED, zorder=4,
              label="mean")
    ax_r.legend(frameon=False, fontsize=10.5, loc="lower left")
    ax_r.set_xticks(pos)
    ax_r.set_xticklabels(labels)
    ax_r.set_ylim(-0.05, 1.16)
    ax_r.set_yticks([0, .25, .5, .75, 1.0])
    ax_r.set_xlabel("Coders (of 9) whose label changed across three runs")
    ax_r.set_ylabel("Human agreement on the response\n(share of agreeing coder pairs)")
    ax_r.set_title("and those are the responses the humans argued over",
                   fontsize=12.5, loc="left")

    for ax in (ax_l, ax_r):
        ax.grid(axis="y", color="#DDDDDD", lw=.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fs.save(fig, "figS2_clustering", FIGURES)
    print(f"{int((flips > 0).sum())} of {len(wide)} responses flipped for at least one coder")
    print(f"observed variance {flips.var():.3f} against {sum(p*(1-p) for p in rates):.3f} "
          "if independent")
    for k, v in zip(labels, groups):
        print(f"  {k} coder(s): n={len(v):>3}  mean human agreement {v.mean():.3f}")


if __name__ == "__main__":
    main()
