"""Shared paths, coder names and statistics for every analysis script here.

Import from this module rather than redefining anything. The kappa and alpha
implementations are integer-coded and missing-aware, which matters because one
human coder's labels arrived in two files and every pairwise statistic has to
handle that the same way.

Nothing in this module reads the network or needs credentials.
"""
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
OUTPUTS = REPO / "outputs"
TABLES = OUTPUTS / "tables"
FIGURES = REPO / "figures"

MATRIX = DATA / "combined-coding-matrix.csv"
CORPUS = DATA / "response-corpus.csv"
HUMAN_CODING = DATA / "human-coding-results"
AUTOMATED_CODING = DATA / "automated-coding-results"

for _d in (OUTPUTS, TABLES, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

N_RESPONSES = 4320
N_PARTICIPANTS = 60

HUMANS = ["human001", "human002", "human003", "human004"]
LLMS = ["gpt-5", "gpt-5-mini", "gpt-5-nano", "claude-opus", "claude-sonnet",
        "claude-haiku", "Gemma-4-26B-MoE", "Gemma4-EB4"]
# Held apart from LLMS because llm_modal is the modal label across the LLMs and
# this coder is not one, so no LLM-derived number moves when its column is present.
TYPED = ["typesafe_jev"]
# Columns that stay in the deposited matrix and run logs but are not reported in
# the paper. The decomposed-predicate condition (the same model given the
# codebook as seven yes/no questions) was dropped from the paper; its scripts and
# outputs remain for transparency (see reproduction.md).
NOT_REPORTED = ["typesafe_jev_predicates"]
EMBEDS = ["embed_zeroshot", "embed_centroid_cv", "embed_logreg_cv"]
CODERS = HUMANS + LLMS + TYPED + EMBEDS

# Matrix columns keep the aliases from the run logs so a deposited file ties back
# to them. These are the designations used in the paper.
PUBLISHED = {
    "gpt-5": "GPT-5", "gpt-5-mini": "GPT-5-mini", "gpt-5-nano": "GPT-5-nano",
    "claude-opus": "Claude Opus 4.6", "claude-sonnet": "Claude Sonnet 4.6",
    "claude-haiku": "Claude Haiku 4.5",
    "Gemma-4-26B-MoE": "Gemma-4-26B-A4B", "Gemma4-EB4": "Gemma-4-E4B",
    "typesafe_jev": "TypeSafe Jev", "typesafe_jev_predicates": "TypeSafe Jev (predicates)",
    "embed_zeroshot": "Embedding (zero-shot)", "embed_centroid_cv": "Embedding (centroid)",
    "embed_logreg_cv": "Embedding (logreg)",
}


def published(name):
    """Run-log alias to the designation used in the paper. Unknown names pass through."""
    return PUBLISHED.get(name, name)


# Content categories first, then the rule-based ones, the order of the paper's
# per-category tables.
ORDER = ["drink", "pour", "clear", "eat",
         "object-action", "actor-movement", "multiple", "other"]
CONTENT = ORDER[:4]
RULE_BASED = ORDER[4:]

MISSING = -1


def load_matrix():
    return pd.read_csv(MATRIX)


def load_corpus():
    return pd.read_csv(CORPUS)


def encode(mx, cols):
    """Label strings to contiguous ints, missing to MISSING.

    Returns (array of shape (n_items, n_coders), category list). Column order
    matches cols.
    """
    cats = sorted({str(v) for v in pd.unique(mx[cols].values.ravel()) if pd.notna(v)})
    code = {c: i for i, c in enumerate(cats)}
    out = np.full((len(mx), len(cols)), MISSING, dtype=np.int64)
    for j, c in enumerate(cols):
        vals = mx[c].to_numpy()
        for i, v in enumerate(vals):
            if pd.notna(v):
                out[i, j] = code[str(v)]
    return out, cats


def kappa_int(a, b, k):
    """Cohen's kappa on integer label vectors, computed on the items both coded."""
    m = (a != MISSING) & (b != MISSING)
    a, b = a[m], b[m]
    n = a.size
    if n < 2:
        return np.nan
    cm = np.bincount(a * k + b, minlength=k * k).reshape(k, k)
    po = np.trace(cm) / n
    pe = (cm.sum(0) @ cm.sum(1)) / (n * n)
    if pe == 1.0:
        return np.nan
    return (po - pe) / (1.0 - pe)


def alpha_nominal(data, k):
    """Krippendorff's alpha (nominal) on an (n_items, n_coders) integer array."""
    counts = np.zeros((data.shape[0], k), dtype=np.int64)
    for j in range(data.shape[1]):
        col = data[:, j]
        valid = col != MISSING
        np.add.at(counts, (np.nonzero(valid)[0], col[valid]), 1)
    n_u = counts.sum(1)
    keep = n_u >= 2                      # a single rating carries no information
    counts, n_u = counts[keep], n_u[keep]
    n_total = n_u.sum()
    if n_total < 2:
        return np.nan
    within = (counts * (counts - 1)).sum(1)
    all_pairs = n_u * (n_u - 1)
    d_o = ((all_pairs - within) / (n_u - 1)).sum() / n_total
    n_c = counts.sum(0)
    d_e = (n_total * n_total - (n_c * n_c).sum()) / (n_total * (n_total - 1))
    if d_e == 0:
        return np.nan
    return 1.0 - d_o / d_e


def majority_int(data):
    """Unique modal label per row. Ties and all-missing become MISSING.

    Ties are dropped rather than broken. Where the coders split evenly there is
    no consensus to report, and picking one would invent agreement.
    """
    n, k = data.shape[0], int(data.max()) + 1
    out = np.full(n, MISSING, dtype=np.int64)
    for i in range(n):
        row = data[i]
        row = row[row != MISSING]
        if row.size == 0:
            continue
        counts = np.bincount(row, minlength=k)
        top = counts.max()
        if (counts == top).sum() == 1:
            out[i] = int(counts.argmax())
    return out


def add_consensus(mx):
    """Add human_consensus and llm_consensus columns. Ties become NaN.

    The consensus is the unique modal label. Where coders split evenly there is
    no consensus to report and picking one would invent agreement, so those
    responses carry NaN and are excluded from anything scored against it.
    """
    def modal(row):
        vc = row.dropna().value_counts()
        if len(vc) == 0:
            return np.nan
        top = vc[vc == vc.max()].index
        return top[0] if len(top) == 1 else np.nan
    mx = mx.copy()
    mx["human_consensus"] = mx[HUMANS].apply(modal, axis=1)
    mx["llm_consensus"] = mx[LLMS].apply(modal, axis=1)
    return mx


def per_class_recall(mx, ref_col, coder_col, classes):
    """Recall (%) per category, on the responses both columns have a label for."""
    sub = mx[[ref_col, coder_col]].dropna()
    out = []
    for cls in classes:
        mask = sub[ref_col] == cls
        denom = mask.sum()
        out.append(np.nan if denom == 0 else 100.0 * (sub.loc[mask, coder_col] == cls).sum() / denom)
    return out


def per_class_precision(mx, ref_col, coder_col, classes):
    """Precision (%) per category. Recall alone hides over-prediction."""
    sub = mx[[ref_col, coder_col]].dropna()
    out = []
    for cls in classes:
        mask = sub[coder_col] == cls
        denom = mask.sum()
        out.append(np.nan if denom == 0 else 100.0 * (sub.loc[mask, ref_col] == cls).sum() / denom)
    return out


def wilson_ci(k, n, z=1.96):
    """Wilson score interval as (lo, hi) percentages. Stays informative near 0 and 1."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (100 * (centre - half), 100 * (centre + half))


def pct_ci(stats, lo=2.5, hi=97.5):
    stats = np.asarray(stats, dtype=float)
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return (np.nan, np.nan)
    return tuple(np.percentile(stats, [lo, hi]))


def apa(x, dec=2, drop_zero=True):
    """Format a bounded statistic APA-7 style, with the leading zero dropped."""
    if not np.isfinite(x):
        return "--"
    s = f"{x:.{dec}f}"
    if drop_zero and s.startswith("0."):
        return s[1:]
    if drop_zero and s.startswith("-0."):
        return "-" + s[2:]
    return s


def apa_p(p):
    if not np.isfinite(p):
        return "--"
    if p < .001:
        return "< .001"
    return "= " + f"{p:.3f}"[1:]
