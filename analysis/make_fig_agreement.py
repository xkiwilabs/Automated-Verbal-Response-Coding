"""The agreement figure: how much every coder agrees with every other, and with the humans.

Computes   pairwise Cohen's kappa for all 16 coders, and each model's mean kappa
           against the four humans.
Reads      data/combined-coding-matrix.csv
Writes     figures/fig2_agreement.png, figures/fig2_agreement.pdf
Feeds      the agreement figure.

Panel a is the full pairwise matrix, ordered humans, LLMs, typed-decision,
embeddings, with a rule between each group so the block structure is visible.
Panel b is each model's mean kappa against the humans, ordered by that mean,
against the human-human ceiling and the LLM-LLM consistency line.

This is the published figure extended with the typed-decision coder. Layout,
colours and the kappa function are unchanged from the version that produced the
figure in the submitted manuscript, so the pre-existing cells are identical.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_style as fs
from common import EMBEDS, FIGURES, HUMANS, LLMS, TYPED, load_matrix, published

mx = load_matrix()
CODERS = HUMANS + LLMS + TYPED + EMBEDS
MODELS = LLMS + TYPED + EMBEDS


def kappa(a, b):
    """Cohen's kappa on the responses both coders labelled."""
    sub = mx[[a, b]].dropna()
    if len(sub) < 2:
        return np.nan
    return cohen_kappa_score(sub.iloc[:, 0].astype(str), sub.iloc[:, 1].astype(str))


def block_mean(cols):
    v = [kappa(cols[a], cols[b]) for a in range(len(cols)) for b in range(a + 1, len(cols))]
    return np.nanmean(v)


def bar_colour(m):
    if "embed" in m:
        return fs.ORANGE
    if m in TYPED:
        return fs.PURPLE
    return fs.STEEL if "Gemma" in m else fs.BLUE


def main():
    missing = [c for c in CODERS if c not in mx.columns]
    if missing:
        raise SystemExit(f"matrix is missing coders: {missing}")

    n = len(CODERS)
    K = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            K[i, j] = 1.0 if i == j else kappa(CODERS[i], CODERS[j])

    meank = {m: np.nanmean([kappa(m, h) for h in HUMANS]) for m in MODELS}
    hh, ll = block_mean(HUMANS), block_mean(LLMS)

    fs.apply()
    cmap = LinearSegmentedColormap.from_list("blue", ["#F2F7FC", "#B6D0EA", "#2E6DA4", "#0B2C4D"])

    fig = fs.plt.figure(figsize=(17.6, 7.9))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 0.045, 0.28, 0.62], wspace=0.05)
    axh = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    axb = fig.add_subplot(gs[0, 3])

    im = axh.imshow(K, cmap=cmap, vmin=0.5, vmax=1.0, aspect="auto")
    axh.set_xticks(range(n))
    axh.set_yticks(range(n))
    axh.set_xticklabels([published(c) for c in CODERS], rotation=45, ha="right", fontsize=10.5)
    axh.set_yticklabels([published(c) for c in CODERS], fontsize=10.5)
    for i in range(n):
        for j in range(n):
            if not np.isnan(K[i, j]):
                tc = "white" if K[i, j] > 0.80 else "#1c1c1c"
                axh.text(j, i, f"{K[i, j]:.2f}", ha="center", va="center", fontsize=7.6, color=tc)
    axh.set_xticks(np.arange(-.5, n, 1), minor=True)
    axh.set_yticks(np.arange(-.5, n, 1), minor=True)
    axh.grid(which="minor", color="white", lw=1.3)
    axh.tick_params(which="minor", length=0)
    axh.tick_params(which="major", length=0)
    axh.set_title("a", loc="left", fontsize=18, fontweight="bold", pad=8)
    # Rules between the four coder groups.
    for pos in (len(HUMANS) - 0.5,
                len(HUMANS) + len(LLMS) - 0.5,
                len(HUMANS) + len(LLMS) + len(TYPED) - 0.5):
        axh.axhline(pos, color="#1c1c1c", lw=1.6)
        axh.axvline(pos, color="#1c1c1c", lw=1.6)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Cohen's $\\kappa$", fontsize=13)
    cb.ax.tick_params(labelsize=10)

    order = sorted(MODELS, key=lambda m: meank[m])
    y = np.arange(len(order))
    bars = axb.barh(y, [meank[m] for m in order], color=[bar_colour(m) for m in order],
                    edgecolor="white", height=0.74, zorder=3)
    for b, m in zip(bars, order):
        if "embed" in m:
            b.set_hatch("//")
            b.set_alpha(0.92)
    axb.set_yticks(y)
    axb.set_yticklabels([published(m) for m in order], fontsize=11)
    axb.set_xlim(0, 1.0)
    for yi, m in zip(y, order):
        axb.text(meank[m] + 0.012, yi, f"{meank[m]:.2f}", va="center", fontsize=10.5, color="#1c1c1c")
    axb.axvline(hh, color=fs.RED, ls="--", lw=1.6, zorder=4)
    axb.axvline(ll, color=fs.NAVY, ls=":", lw=1.8, zorder=4)
    axb.set_xlabel("Mean Cohen's $\\kappa$ vs the four human coders", fontsize=12.5)
    axb.set_title("b", loc="left", fontsize=18, fontweight="bold", pad=8)
    for s in ("top", "right"):
        axb.spines[s].set_visible(False)
    axb.grid(axis="x", color="#EAEAEA", zorder=0)
    axb.margins(y=0.02)
    leg = [Line2D([0], [0], color=fs.RED, ls="--", lw=1.8, label=f"human–human ceiling = {hh:.2f}"),
           Line2D([0], [0], color=fs.NAVY, ls=":", lw=2.0, label=f"LLM–LLM consistency = {ll:.2f}"),
           Patch(facecolor=fs.BLUE, label="proprietary LLM"),
           Patch(facecolor=fs.STEEL, label="open-weight LLM"),
           Patch(facecolor=fs.PURPLE, label="typed-decision coder"),
           Patch(facecolor=fs.ORANGE, hatch="//", label="embedding baseline")]
    # Six entries no longer clear the bars, so the legend sits under the panel.
    # Two columns keeps it shallow enough not to crowd the axis label.
    axb.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
               frameon=True, fontsize=10, framealpha=0.95, edgecolor="#dddddd")
    fig.subplots_adjust(left=0.12, right=0.995, top=0.96, bottom=0.22)

    fs.save(fig, "fig2_agreement", FIGURES)
    for m in order[::-1]:
        print(f"  {published(m):<28}{meank[m]:.3f}")
    print(f"human ceiling {hh:.3f}   LLM-LLM {ll:.3f}")


if __name__ == "__main__":
    main()
