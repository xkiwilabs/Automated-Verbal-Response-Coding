"""House style for every figure in the paper. Import, do not restate.

These settings are the ones the published figures were drawn with. A figure that
sets its own fonts or colours will not sit beside the others, so pull from here
and add a colour to this module rather than to a plotting script.
"""
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must follow the backend choice)

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "savefig.dpi": 300, "figure.dpi": 150,
    "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11.5,
    "axes.edgecolor": "#555555", "text.color": "#1c1c1c",
    "axes.labelcolor": "#1c1c1c", "xtick.color": "#1c1c1c", "ytick.color": "#1c1c1c",
}

# Blue with red accents, as in the published figures.
BLUE = "#1F6FB2"       # primary
NAVY = "#11436E"       # dark
STEEL = "#6BA3D6"      # secondary, open-weight models
RED = "#C0392B"        # accent, reference lines
ORANGE = "#E08E0B"
SLATE = "#33455A"
GREY = "#8A8A8A"
PURPLE = "#7B4FA8"     # the typed-decision coder class

HUMAN_FILL = "#F6CBC4"
LLM_FILL = "#DCE9F6"
EMB_FILL = "#F6E2C0"
TYPED_FILL = "#D9D2E9"   # the fourth coder class, distinct from the other three

# Per-signal colours for the calibration comparison, used across Figs C and D.
SIG_TYPED = BLUE
SIG_GEMMA = ORANGE
SIG_LOGREG = "#6AA84F"


def apply():
    mpl.rcParams.update(RC)


def save(fig, name, outdir):
    """Write the PNG preview and the vector PDF the LaTeX build uses.

    Trims to the drawn content, which is what you want when the figure is
    included at some fraction of the text width and the exact canvas size does
    not matter. Use save_exact() instead when it does.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {name}.png and {name}.pdf")


def assert_min_pt(fig, floor=7.0):
    """Fail if anything drawn is smaller than the legibility floor.

    Only meaningful for a figure authored at its printed size, where a fontsize
    is a point size. Checking this by eye does not work: a tick label inheriting
    a stale rcParam looks fine at screen magnification and is unreadable in
    print, and the sizes that slip are always the ones nobody set by hand.
    """
    import matplotlib.text as mtext
    bad = {}
    for t in fig.findobj(mtext.Text):
        if not t.get_visible() or not str(t.get_text()).strip():
            continue
        pt = t.get_fontsize()
        if pt < floor - 1e-9:
            bad.setdefault(round(pt, 2), []).append(str(t.get_text())[:40])
    if bad:
        detail = "; ".join(f"{pt} pt: {', '.join(v[:3])}" for pt, v in sorted(bad.items()))
        raise AssertionError(
            f"text below the {floor} pt floor, which will not reproduce in print -- {detail}")
    return True


def save_exact(fig, name, outdir, dpi=400):
    """Write the figure at exactly the canvas size it was authored at.

    No bbox_inches="tight". Trimming changes the canvas after the fact, so a
    figure authored at its final printed size stops being that size and every
    font in it is scaled by whatever LaTeX then does to fit the given width. The
    point of authoring at printed size is that a fontsize in the script is the
    point size on the page; trimming quietly removes that guarantee.

    So: set figsize to the printed size in inches, use this to save, and include
    the result at its natural width.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{ext}", dpi=dpi, facecolor="white")
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"wrote {name}.png and {name}.pdf  ({w * 2.54:.1f} x {h * 2.54:.1f} cm, "
          f"authored at printed size)")


# Point sizes for a figure authored at its final printed size. Nothing below
# 7 pt: that is the floor at which this reproduces legibly in print, and it is
# the number to check output against.
PRINT_RC = {
    "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
}
PT_TICK, PT_LABEL, PT_PANEL, PT_INPANEL, PT_LEGEND = 7, 8, 9, 7, 7


def apply_print():
    """House style, then the print point sizes over the top."""
    apply()
    mpl.rcParams.update(PRINT_RC)
