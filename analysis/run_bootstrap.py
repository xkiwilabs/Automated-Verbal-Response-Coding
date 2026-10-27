"""Handover item 2: percentile-bootstrap 95% CIs for every kappa, alpha and
recall value in the manuscript, plus CIs on the differences that carry claims.

Responses (rows) are resampled with replacement; the same resampled indices are
reused across every coder within an iteration, so pairing is preserved and the
difference CIs are valid.

Writes:
  outputs/kappa_with_ci.csv       -- agreement summary table + ceiling + LLM-LLM + alpha
  outputs/differences_with_ci.csv -- claim-carrying differences
  outputs/recall_with_ci.csv      -- per-category recall table
"""
import numpy as np
import pandas as pd

from common import (EMBEDS, HUMANS, LLMS, MISSING, ORDER, OUTPUTS, TYPED,
                    alpha_nominal, apa, encode, kappa_int, load_matrix,
                    majority_int, pct_ci, published)

N_BOOT = 10_000
SEED = 0
OUT = OUTPUTS
RECALL_CODERS = [("gpt-5", "LLM"), ("typesafe_jev", "Typed"),
                 ("embed_zeroshot", "Emb. 0-shot"),
                 ("embed_logreg_cv", "Emb. +lab.")]

mx = load_matrix()
cols = HUMANS + LLMS + TYPED + EMBEDS
data, cats = encode(mx, cols)
K = len(cats)
idx_of = {c: i for i, c in enumerate(cols)}
h_idx = [idx_of[c] for c in HUMANS]
l_idx = [idx_of[c] for c in LLMS]

# Consensus labels are a per-row function of that row, so they are computed once
# and then resampled along with everything else.
human_cons = majority_int(data[:, h_idx])
llm_cons = majority_int(data[:, l_idx])
cat_code = {c: i for i, c in enumerate(cats)}
recall_classes = [cat_code[c] for c in ORDER if c in cat_code]
assert len(recall_classes) == len(ORDER), set(ORDER) - set(cat_code)

n_rows = data.shape[0]
rng = np.random.default_rng(SEED)


def mean_kappa_vs_humans(d, col_i, rows=None):
    a = d[:, col_i] if rows is None else d[rows, col_i]
    ks = [kappa_int(a, d[:, j] if rows is None else d[rows, j], K) for j in h_idx]
    return float(np.mean(ks))


def mean_pairwise(d, idxs, rows=None):
    ks = []
    for i in range(len(idxs)):
        for j in range(i + 1, len(idxs)):
            a = d[:, idxs[i]] if rows is None else d[rows, idxs[i]]
            b = d[:, idxs[j]] if rows is None else d[rows, idxs[j]]
            ks.append(kappa_int(a, b, K))
    return float(np.mean(ks))


def recall_vec(ref, coder):
    out = []
    m = (ref != MISSING) & (coder != MISSING)
    r, c = ref[m], coder[m]
    for cls in recall_classes:
        sel = r == cls
        d = sel.sum()
        out.append(np.nan if d == 0 else 100.0 * (c[sel] == cls).sum() / d)
    return out


def all_stats(rows=None):
    """Every reported quantity, computed on one (re)sample. Order is fixed."""
    d, s = data, {}
    r = rows
    for c in LLMS + EMBEDS:
        s[f"kappa::{c}"] = mean_kappa_vs_humans(d, idx_of[c], r)
    s["kappa::human_ceiling"] = mean_pairwise(d, h_idx, r)
    s["kappa::llm_llm"] = mean_pairwise(d, l_idx, r)

    hc = human_cons if r is None else human_cons[r]
    lc = llm_cons if r is None else llm_cons[r]
    # The manuscript's "LLM consensus 0.85, up to 0.89" is the modal LLM label
    # against each human separately -- not against the human consensus.
    per_human = [kappa_int(lc, d[:, j] if r is None else d[r, j], K) for j in h_idx]
    s["kappa::llm_consensus_vs_humans_mean"] = float(np.mean(per_human))
    s["kappa::llm_consensus_vs_humans_max"] = float(np.max(per_human))
    s["kappa::llm_consensus_vs_human_consensus"] = kappa_int(hc, lc, K)

    hd = d[:, h_idx] if r is None else d[r][:, h_idx]
    ld = d[:, l_idx] if r is None else d[r][:, l_idx]
    s["alpha::humans"] = alpha_nominal(hd, K)
    s["alpha::llms"] = alpha_nominal(ld, K)

    for col, _ in RECALL_CODERS:
        cv = d[:, idx_of[col]] if r is None else d[r, idx_of[col]]
        for cls_name, val in zip(ORDER, recall_vec(hc, cv)):
            s[f"recall::{col}::{cls_name}"] = val
    return s


point = all_stats()
keys = list(point.keys())
print(f"Bootstrapping {len(keys)} statistics x {N_BOOT:,} iterations...")

boot = np.empty((N_BOOT, len(keys)), dtype=float)
for b in range(N_BOOT):
    rows = rng.integers(0, n_rows, n_rows)
    s = all_stats(rows)
    boot[b] = [s[k] for k in keys]
    if (b + 1) % 2000 == 0:
        print(f"  {b+1:,}/{N_BOOT:,}")

ci = {k: pct_ci(boot[:, i]) for i, k in enumerate(keys)}

# ------------------------------------------------------- kappa / alpha table
kcol = {k: i for i, k in enumerate(keys)}
rows_out = []


def add(label, kind, key):
    lo, hi = ci[key]
    # `label` stays the run-log alias so the deposit ties back to the raw logs;
    # `model` carries the designation printed in the manuscript.
    rows_out.append(dict(label=label, model=published(label), kind=kind,
                         estimate=point[key],
                         ci_lo=lo, ci_hi=hi, ci_width=hi - lo))


for c in LLMS:
    add(c, "llm-human-mean", f"kappa::{c}")
for c in EMBEDS:
    add(c, "embed-human-mean", f"kappa::{c}")
add("human-human ceiling (mean pairwise)", "human-human", "kappa::human_ceiling")
add("LLM-LLM (mean pairwise)", "llm-llm", "kappa::llm_llm")
add("LLM consensus vs 4 humans (mean)", "consensus", "kappa::llm_consensus_vs_humans_mean")
add("LLM consensus vs 4 humans (best)", "consensus", "kappa::llm_consensus_vs_humans_max")
add("LLM consensus vs human consensus", "consensus", "kappa::llm_consensus_vs_human_consensus")
add("Krippendorff alpha (4 humans)", "alpha", "alpha::humans")
add("Krippendorff alpha (8 LLMs)", "alpha", "alpha::llms")

kdf = pd.DataFrame(rows_out)
kdf.to_csv(OUT / "kappa_with_ci.csv", index=False)

# ---------------------------------------------------- claim-carrying diffs
ceil_i = kcol["kappa::human_ceiling"]
diffs = []
for c in LLMS:
    i = kcol[f"kappa::{c}"]
    d = boot[:, i] - boot[:, ceil_i]
    lo, hi = pct_ci(d)
    diffs.append(dict(comparison=f"{c} minus human ceiling",
                      comparison_display=f"{published(c)} minus human ceiling",
                      estimate=point[f"kappa::{c}"] - point["kappa::human_ceiling"],
                      ci_lo=lo, ci_hi=hi,
                      excludes_zero="yes" if (lo > 0 or hi < 0) else "no"))

d = boot[:, kcol["kappa::llm_llm"]] - boot[:, ceil_i]
lo, hi = pct_ci(d)
diffs.append(dict(comparison="LLM-LLM minus human-human",
                  comparison_display="LLM-LLM minus human-human",
                  estimate=point["kappa::llm_llm"] - point["kappa::human_ceiling"],
                  ci_lo=lo, ci_hi=hi, excludes_zero="yes" if (lo > 0 or hi < 0) else "no"))

best = max(LLMS, key=lambda c: point[f"kappa::{c}"])
d = boot[:, kcol[f"kappa::{best}"]] - boot[:, kcol["kappa::embed_zeroshot"]]
lo, hi = pct_ci(d)
diffs.append(dict(comparison=f"best LLM ({best}) minus zero-shot embedding",
                  comparison_display=f"best LLM ({published(best)}) minus zero-shot embedding",
                  estimate=point[f"kappa::{best}"] - point["kappa::embed_zeroshot"],
                  ci_lo=lo, ci_hi=hi, excludes_zero="yes" if (lo > 0 or hi < 0) else "no"))

d = boot[:, kcol[f"kappa::{best}"]] - boot[:, kcol["kappa::embed_logreg_cv"]]
lo, hi = pct_ci(d)
diffs.append(dict(comparison=f"best LLM ({best}) minus supervised embedding",
                  comparison_display=f"best LLM ({published(best)}) minus supervised embedding",
                  estimate=point[f"kappa::{best}"] - point["kappa::embed_logreg_cv"],
                  ci_lo=lo, ci_hi=hi, excludes_zero="yes" if (lo > 0 or hi < 0) else "no"))

ddf = pd.DataFrame(diffs)
ddf.to_csv(OUT / "differences_with_ci.csv", index=False)

# ------------------------------------------------------------------ recall
def wilson(k, n, z=1.959963985):
    """Wilson score interval (%), conditioning on the reference-class count.

    Reported alongside the bootstrap because the percentile bootstrap degenerates
    to [100, 100] at a boundary proportion (e.g. `eat`, 74/74), which is not a
    usable interval.
    """
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


rrows = []
for col, disp in RECALL_CODERS:
    coder_vec = data[:, idx_of[col]]
    for cls_name in ORDER:
        key = f"recall::{col}::{cls_name}"
        lo, hi = ci[key]
        cls = cat_code[cls_name]
        m = (human_cons == cls) & (coder_vec != MISSING)
        n_ref, n_hit = int(m.sum()), int((coder_vec[m] == cls).sum())
        w_lo, w_hi = wilson(n_hit, n_ref)
        # Precision as well as recall. Recall alone cannot show over-prediction,
        # and one coder over-predicts `multiple` badly enough that a recall-only
        # table would let a reader discover it for themselves.
        pm = (coder_vec == cls) & (human_cons != MISSING)
        n_pred = int(pm.sum())
        n_pred_right = int((human_cons[pm] == cls).sum())
        precision = 100.0 * n_pred_right / n_pred if n_pred else float("nan")
        p_lo, p_hi = wilson(n_pred_right, n_pred)
        rrows.append(dict(coder=disp, column=col, model=published(col),
                          category=cls_name,
                          n_reference=n_ref, n_correct=n_hit, recall=point[key],
                          boot_lo=lo, boot_hi=hi, wilson_lo=w_lo, wilson_hi=w_hi,
                          n_predicted=n_pred, precision=precision,
                          precision_wilson_lo=p_lo, precision_wilson_hi=p_hi))
rdf = pd.DataFrame(rrows)
rdf.to_csv(OUT / "recall_with_ci.csv", index=False)

# ------------------------------------------------------------------ report
print("\n" + "=" * 82)
print("AGREEMENT SUMMARY -- mean kappa against the four human coders, 95% bootstrap CI")
print("=" * 82)
for _, r in kdf[kdf.kind.isin(["llm-human-mean", "embed-human-mean"])] \
        .sort_values("estimate", ascending=False).iterrows():
    print(f"  {r['label']:<22} {apa(r['estimate'])}  "
          f"[{apa(r['ci_lo'])}, {apa(r['ci_hi'])}]   (width {r['ci_width']:.3f})")

print("\n  Reference values")
for _, r in kdf[~kdf.kind.isin(["llm-human-mean", "embed-human-mean"])].iterrows():
    print(f"  {r['label']:<38} {apa(r['estimate'])}  [{apa(r['ci_lo'])}, {apa(r['ci_hi'])}]")

print("\n" + "=" * 82)
print("DIFFERENCES THAT CARRY CLAIMS -- 95% bootstrap CI (paired resampling)")
print("=" * 82)
for _, r in ddf.iterrows():
    flag = "*" if r["excludes_zero"] == "yes" else " "
    print(f" {flag} {r['comparison']:<50} {r['estimate']:+.3f}  "
          f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]")
print("  (* = 95% CI excludes zero)")

print("\n" + "=" * 82)
print("PER-CATEGORY RECALL -- recall vs human consensus (%), 95% bootstrap CI")
print("=" * 82)
print("  Interval shown is Wilson; bootstrap agrees except at boundary proportions.")
print(f"  {'Category':<16}{'N':>6}   " + "".join(f"{d:<26}" for _, d in RECALL_CODERS))
for cls_name in ORDER:
    sub = rdf[rdf.category == cls_name]
    n_ref = int(sub.iloc[0]["n_reference"])
    cells = ""
    for col, _ in RECALL_CODERS:
        r = sub[sub.column == col].iloc[0]
        cells += f"{r['recall']:.0f} [{r['wilson_lo']:.0f}, {r['wilson_hi']:.0f}]".ljust(26)
    print(f"  {cls_name:<16}{n_ref:>6}   {cells}")

degen = rdf[(rdf.boot_hi - rdf.boot_lo) < 1e-9]
for _, r in degen.iterrows():
    print(f"\n  NOTE: {r['coder']} / {r['category']} is {r['n_correct']}/{r['n_reference']} "
          f"-- bootstrap degenerates to [{r['boot_lo']:.0f}, {r['boot_hi']:.0f}]; "
          f"use Wilson [{r['wilson_lo']:.1f}, {r['wilson_hi']:.1f}].")

print(f"\nWrote: kappa_with_ci.csv, differences_with_ci.csv, recall_with_ci.csv")
