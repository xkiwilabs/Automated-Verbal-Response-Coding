"""Per-category human-human agreement: which categories did the four coders split on?

Supports the Results claims that the human coders diverged on the rule-based
categories rather than the content ones, and that the categories the humans
found hard are the ones the LLM finds hard.

Three statistics per category, all one-vs-rest ("is this response category C"):
  1. Mean Cohen's kappa over the six human pairs -- parallel to the per-category
     recall table, computed on the items each pair both labelled.
  2. Krippendorff's alpha (nominal) across all four coders -- consistent with the
     four-coder reliability index already reported in Methods. Reported alongside
     kappa because kappa is a two-rater statistic; the two agree to within .03.
  3. Unanimity and tie involvement -- descriptive, for the tie discussion.

Also computes the human tie rate by TimeCondition, which is what the
"disagreement was concentrated at the earliest time-point" claim rests on.

Writes:
  outputs/per_category_human_agreement.csv
  outputs/human_ties_by_condition.csv
"""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr

from common import (HUMANS, MISSING, ORDER, OUTPUTS, alpha_nominal, apa, apa_p,
                    encode, kappa_int, load_corpus, load_matrix, majority_int,
                    pct_ci)

N_BOOT = 10_000
SEED = 0
OUT = OUTPUTS

# Published values this analysis must reproduce if it is reading the matrix the
# same way the rest of the pipeline does. These are assertions, not printouts:
# if the matrix or the tie rule drifts, this script fails rather than quietly
# reporting per-category numbers keyed to a different denominator.
EXPECT_N_ROWS = 4320
EXPECT_TIES = 334
EXPECT_H003_COVERAGE = 1.0          # to 3 dp
EXPECT_CONSENSUS_N = {"drink": 1005, "pour": 693, "clear": 737, "eat": 74,
                   "object-action": 1102, "actor-movement": 148,
                   "multiple": 158, "other": 69}

mx = load_matrix()
data, cats = encode(mx, HUMANS)
cat_code = {c: i for i, c in enumerate(cats)}
n_rows = data.shape[0]

human_cons = majority_int(data)
tied = human_cons == MISSING

# ---- validation against the published numbers ------------------------------
assert n_rows == EXPECT_N_ROWS, f"{n_rows} rows, expected {EXPECT_N_ROWS}"
assert (data != MISSING).all(axis=1).sum() + (data == MISSING).any(axis=1).sum() == n_rows
assert int(tied.sum()) == EXPECT_TIES, f"{tied.sum()} ties, expected {EXPECT_TIES}"
h003_cov = (data[:, HUMANS.index("human003")] != MISSING).mean()
assert round(h003_cov, 3) == EXPECT_H003_COVERAGE, f"human003 coverage {h003_cov:.4f}"
for c, n in EXPECT_CONSENSUS_N.items():
    got = int((human_cons == cat_code[c]).sum())
    assert got == n, f"{c}: consensus N {got}, the recall table says {n}"
assert set(ORDER) == set(EXPECT_CONSENSUS_N), "category list drifted from the recall table"
print(f"validated: {n_rows} responses, {int(tied.sum())} ties "
      f"({tied.mean()*100:.1f}%), human003 coverage {h003_cov*100:.1f}%, "
      f"all {len(ORDER)} per-category N match the recall table\n")

# ---- one-vs-rest binary views ----------------------------------------------
# MISSING is preserved so kappa stays pairwise complete-case and alpha drops
# single-rating units, matching kappa_int / alpha_nominal elsewhere.
binary = {}
for c in ORDER:
    b = (data == cat_code[c]).astype(np.int64)
    b[data == MISSING] = MISSING
    binary[c] = b

PAIRS = list(itertools.combinations(range(len(HUMANS)), 2))


def mean_pair_kappa(b, rows=None):
    d = b if rows is None else b[rows]
    ks = [kappa_int(d[:, i], d[:, j], 2) for i, j in PAIRS]
    ks = [k for k in ks if np.isfinite(k)]
    return float(np.mean(ks)) if ks else np.nan


point = {c: (mean_pair_kappa(binary[c]), alpha_nominal(binary[c], 2)) for c in ORDER}

# ---- bootstrap -------------------------------------------------------------
# Responses resampled with replacement; the same indices are applied to every
# coder and every category within an iteration, matching run_bootstrap.py.
rng = np.random.default_rng(SEED)
boot_k = {c: np.empty(N_BOOT) for c in ORDER}
boot_a = {c: np.empty(N_BOOT) for c in ORDER}
print(f"Bootstrapping 8 categories x {N_BOOT:,} iterations...")
for b in range(N_BOOT):
    rows = rng.integers(0, n_rows, n_rows)
    for c in ORDER:
        d = binary[c][rows]
        boot_k[c][b] = mean_pair_kappa(d)
        boot_a[c][b] = alpha_nominal(d, 2)
    if (b + 1) % 2500 == 0:
        print(f"  {b+1:,}/{N_BOOT:,}")

# ---- descriptives ----------------------------------------------------------
rows_out = []
for c in ORDER:
    code = cat_code[c]
    touched = (data == code).any(axis=1)
    sub = data[touched]
    n_rated = (sub != MISSING).sum(axis=1)
    n_same = (sub == code).sum(axis=1)
    unanimity = float(((n_same == n_rated) & (n_rated > 1)).mean()) if touched.any() else np.nan
    tie_involved = int((data[tied] == code).any(axis=1).sum())

    kap, alp = point[c]
    klo, khi = pct_ci(boot_k[c])
    alo, ahi = pct_ci(boot_a[c])
    rows_out.append(dict(
        category=c,
        n_human_consensus=int((human_cons == code).sum()),
        n_any_human=int(touched.sum()),
        kappa_mean_pairs=round(kap, 4), kappa_ci_lo=round(klo, 4), kappa_ci_hi=round(khi, 4),
        alpha_four_coders=round(alp, 4), alpha_ci_lo=round(alo, 4), alpha_ci_hi=round(ahi, 4),
        unanimity_rate_pct=round(unanimity * 100, 1),
        n_ties_involving=tie_involved,
        pct_of_ties_involving=round(tie_involved / max(1, int(tied.sum())) * 100, 1)))

# ---- what the typed coder did on the same categories -----------------------
# Human agreement per category and coder confidence per category belong in one
# table, because the Discussion's claim is about the relationship between them:
# the categories the humans could not agree on are the ones the coder was least
# sure of. Kept beside the agreement columns so that claim can be read off the
# file rather than assembled from two of them.
#
# Two denominators, deliberately. n_predicted counts every response the coder
# assigned to the category, all 4,320. Precision is computed on the 3,999 with a
# human consensus, because a tie has no right answer to be measured against.
typed = pd.read_csv(OUT / "typesafe_per_response.csv")
typed["pred"] = typed.Class.astype(str).str.strip().str.lower()
mx_keys = mx[["SubjectID", "TrialNumber"]].copy()
mx_keys["cons"] = [cats[c] if c != MISSING else None for c in human_cons]
typed = mx_keys.merge(typed, on=["SubjectID", "TrialNumber"], how="left")
assert typed.confidence.notna().all(), "typed coder is missing confidences"

scorable = typed.cons.notna()
for r in rows_out:
    c = r["category"]
    pred_all = typed.pred == c
    pred_sc = pred_all & scorable
    r["typed_n_predicted"] = int(pred_all.sum())
    r["typed_n_predicted_scorable"] = int(pred_sc.sum())
    r["typed_precision_pct"] = (round(100 * float((typed.cons[pred_sc] == c).mean()), 1)
                                if pred_sc.any() else np.nan)
    r["typed_mean_confidence"] = round(float(typed.confidence[pred_all].mean()), 4)
    r["typed_mean_confidence_on_consensus"] = round(
        float(typed.confidence[typed.cons == c].mean()), 4)

out = pd.DataFrame(rows_out)
out.to_csv(OUT / "per_category_human_agreement.csv", index=False)

print("\nTYPED CODER, BY CATEGORY")
h2 = (f"{'category':<16}{'human k':>9}{'predicted':>11}{'scorable':>10}"
      f"{'prec%':>8}{'conf(pred)':>12}{'conf(cons)':>12}")
print(h2); print("-" * len(h2))
for r in rows_out:
    print(f"{r['category']:<16}{apa(r['kappa_mean_pairs']):>9}{r['typed_n_predicted']:>11}"
          f"{r['typed_n_predicted_scorable']:>10}{r['typed_precision_pct']:>8.1f}"
          f"{r['typed_mean_confidence']:>12.3f}{r['typed_mean_confidence_on_consensus']:>12.3f}")

# The categories the humans agreed on least are the ones the coder was least
# sure of. Reported as a rank correlation over eight categories, which is what
# it is: suggestive, and far weaker evidence than the per-response result in
# run_calibration.py. Stated here so nobody has to infer it by eye.
rho, pval = spearmanr([r["kappa_mean_pairs"] for r in rows_out],
                      [r["typed_mean_confidence_on_consensus"] for r in rows_out])
print(f"\nhuman kappa vs coder confidence, across the eight categories: "
      f"rho = {rho:.3f}, p = {pval:.4f}  (n = 8)")

hdr = (f"{'category':<16}{'N':>6}{'kappa':>7}{'95% CI':>16}"
       f"{'alpha':>8}{'95% CI':>16}{'unan%':>7}{'ties':>6}")
print("\nPER-CATEGORY HUMAN AGREEMENT (one-vs-rest)")
print(hdr)
print("-" * len(hdr))
for r in rows_out:
    print(f"{r['category']:<16}{r['n_human_consensus']:>6}"
          f"{apa(r['kappa_mean_pairs']):>7}"
          f"{'[' + apa(r['kappa_ci_lo']) + ', ' + apa(r['kappa_ci_hi']) + ']':>16}"
          f"{apa(r['alpha_four_coders']):>8}"
          f"{'[' + apa(r['alpha_ci_lo']) + ', ' + apa(r['alpha_ci_hi']) + ']':>16}"
          f"{r['unanimity_rate_pct']:>7.1f}{r['n_ties_involving']:>6}")

content, rule = ORDER[:4], ORDER[4:]
mk = lambda g, key: np.mean([r[key] for r in rows_out if r["category"] in g])
print(f"\ncontent categories    mean kappa {apa(mk(content,'kappa_mean_pairs'))}  "
      f"mean alpha {apa(mk(content,'alpha_four_coders'))}")
print(f"rule-based categories mean kappa {apa(mk(rule,'kappa_mean_pairs'))}  "
      f"mean alpha {apa(mk(rule,'alpha_four_coders'))}")

# ---- does human difficulty track LLM difficulty? ---------------------------
# Uses unrounded recall from recall_with_ci.csv. Reading the rounded percentages
# off the recall table instead ties drink and pour at 99 and gives rho = .87.
rec = pd.read_csv(OUT / "recall_with_ci.csv")
g = rec[rec.column == "gpt-5"].set_index("category")["recall"]
rho, p = spearmanr([r["kappa_mean_pairs"] for r in rows_out], [g[r["category"]] for r in rows_out])
print(f"\nper-category human kappa vs GPT-5 recall: "
      f"Spearman rho = {apa(rho)}, p {apa_p(p)} (n = {len(ORDER)})")

# ---- tie rate by TimeCondition ---------------------------------------------
resp = load_corpus()[["SubjectID", "TrialNumber", "TimeCondition"]]
m = mx[["SubjectID", "TrialNumber"]].merge(resp, on=["SubjectID", "TrialNumber"], how="left")
assert len(m) == n_rows and m.TimeCondition.notna().all(), "TimeCondition merge lost rows"
m["tied"] = tied

cond = []
for tc, grp in m.groupby("TimeCondition"):
    k, n = int(grp.tied.sum()), len(grp)
    p_hat = k / n
    z, den = 1.96, 1 + 1.96 ** 2 / n
    centre = (p_hat + z * z / (2 * n)) / den
    half = z * np.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n)) / den
    cond.append(dict(TimeCondition=int(tc), n=n, n_tied=k,
                     tie_rate_pct=round(p_hat * 100, 2),
                     wilson_lo=round((centre - half) * 100, 2),
                     wilson_hi=round((centre + half) * 100, 2)))
cdf = pd.DataFrame(cond)
cdf.to_csv(OUT / "human_ties_by_condition.csv", index=False)

chi2, pc, dof, _ = chi2_contingency(pd.crosstab(m.TimeCondition, m.tied))
print("\nHUMAN TIE RATE BY TIME CONDITION")
for r in cond:
    print(f"  T{r['TimeCondition']}: {r['n_tied']:>4}/{r['n']}  {r['tie_rate_pct']:>5.2f}% "
          f"[{r['wilson_lo']:.2f}, {r['wilson_hi']:.2f}]")
print(f"  chi2({dof}) = {chi2:.2f}, p {apa_p(pc)}")
print(f"\nwrote {OUT/'per_category_human_agreement.csv'}")
print(f"wrote {OUT/'human_ties_by_condition.csv'}")
