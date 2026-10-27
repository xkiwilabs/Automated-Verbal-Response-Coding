"""Paired bootstrap intervals for the typed-decision coder and its comparators.

Computes   the typed coder's agreement with the four humans, and its difference
           from the human ceiling, from the best language model, and from the
           supervised embedding classifier.
Reads      data/combined-coding-matrix.csv
           outputs/typesafe_per_response.csv
Writes     outputs/typesafe_kappa_with_ci.csv
Feeds      the typed-coder rows of the agreement table and the comparisons in
           Results.

Responses are resampled with replacement and the same resampled responses are
used for every coder within an iteration, so the differences are paired and
their intervals are valid for a comparison rather than only for each coder.
Same scheme and same 10,000 iterations as run_bootstrap.py.

This lived outside the pipeline for a while and its output went stale: the
committed file still carried a ceiling of .789 and a GPT-5 of .838 after the
coding matrix had moved underneath it, and nothing complained, because a stale
CSV is a well-formed CSV. It is a step in run_all.py now for that reason.
"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (EMBEDS, HUMANS, LLMS, MISSING, OUTPUTS, apa, encode,
                    kappa_int, load_matrix, pct_ci)

N_BOOT, SEED = 10_000, 0
ts = pd.read_csv(OUTPUTS / "typesafe_per_response.csv")
ts["typesafe"] = ts["Class"].str.lower()
mx = load_matrix().merge(ts[["SubjectID","TrialNumber","typesafe"]],
                         on=["SubjectID","TrialNumber"], how="inner")
assert len(mx) == 4320

cols = HUMANS + LLMS + EMBEDS + ["typesafe"]
data, cats = encode(mx, cols); K = len(cats)
ix = {c:i for i,c in enumerate(cols)}
h = [ix[c] for c in HUMANS]

def mean_vs_humans(col, rows):
    return float(np.mean([kappa_int(data[rows, ix[col]], data[rows, j], K) for j in h]))

def ceiling(rows):
    return float(np.mean([kappa_int(data[rows, h[a]], data[rows, h[b]], K)
                          for a in range(4) for b in range(a+1, 4)]))

TARGETS = ["typesafe", "gpt-5", "embed_logreg_cv", "embed_zeroshot"]
allr = np.arange(len(mx))
point = {t: mean_vs_humans(t, allr) for t in TARGETS}
point["ceiling"] = ceiling(allr)

rng = np.random.default_rng(SEED)
boot = {k: np.empty(N_BOOT) for k in list(TARGETS) + ["ceiling"]}
print(f"Bootstrapping {N_BOOT:,} iterations (paired)...")
for b in range(N_BOOT):
    rows = rng.integers(0, len(mx), len(mx))
    for t in TARGETS:
        boot[t][b] = mean_vs_humans(t, rows)
    boot["ceiling"][b] = ceiling(rows)
    if (b+1) % 2500 == 0: print(f"  {b+1:,}/{N_BOOT:,}")

rows_out = []
print(f"\n{'coder':<20}{'kappa':>8}{'95% CI':>18}")
for k in ["typesafe", "gpt-5", "embed_logreg_cv", "embed_zeroshot", "ceiling"]:
    lo, hi = pct_ci(boot[k])
    rows_out.append(dict(coder=k, kappa=round(point[k],4), ci_lo=round(lo,4), ci_hi=round(hi,4)))
    print(f"{k:<20}{apa(point[k]):>8}{'['+apa(lo)+', '+apa(hi)+']':>18}")

print(f"\n{'difference':<34}{'delta':>9}{'95% CI':>18}  excludes 0?")
diffs = [("typesafe - human ceiling", "typesafe", "ceiling"),
         ("typesafe - gpt-5", "typesafe", "gpt-5"),
         ("typesafe - embed_logreg_cv", "typesafe", "embed_logreg_cv")]
for name, a, b_ in diffs:
    d = boot[a] - boot[b_]; lo, hi = pct_ci(d)
    excl = "YES" if (lo > 0 or hi < 0) else "no"
    rows_out.append(dict(coder=name, kappa=round(point[a]-point[b_],4),
                         ci_lo=round(lo,4), ci_hi=round(hi,4)))
    print(f"{name:<34}{point[a]-point[b_]:>+9.4f}{'['+f'{lo:+.4f}'+', '+f'{hi:+.4f}'+']':>18}  {excl}")

pd.DataFrame(rows_out).to_csv(OUTPUTS / "typesafe_kappa_with_ci.csv", index=False)
print(f"\nwrote {OUTPUTS / 'typesafe_kappa_with_ci.csv'}")
