"""Does each coder reproduce its own labels, and do coders fail on the same responses?

Reads outputs/stability_runs.csv, written by src/run_stability.py: one shared
sample of responses, coded three times by every coder. Needs no credentials and
makes no calls.

Three questions, in increasing order of interest.

1. HOW OFTEN DOES A CODER CHANGE ITS MIND. Per coder, the share of responses
   labelled identically on all three runs, with a Wilson interval, and the mean
   pairwise kappa across the three runs. Three runs rather than two because two
   only tell you same-or-different, while three separate a single odd run from
   general jitter.

2. WAS IT THE CACHE. Prompt caching was on, and the first run of each coder is a
   cache miss while the later two are hits. If caching changed sampling, run 1
   would sit apart from runs 2 and 3. This splits the disagreements by which run
   was the odd one out and tests them against the uniform expectation. It is a
   check on the method, not a result, and it has to pass before the rest means
   anything.

3. DO THE CODERS FAIL ON THE SAME RESPONSES, AND ARE THEY THE ONES THE HUMANS
   ARGUED OVER. This is what the shared sample buys, and it is the reason the
   sample is shared rather than drawn per coder. If instability concentrates on
   the responses human coders disagreed about, then a coder changing its mind is
   itself an uncertainty signal, and the paper's calibration claim arrives from
   a direction independent of both the confidence analysis and the condition
   analysis.

   Human disagreement is measured as the share of agreeing human coder pairs on
   that response, the same continuous quantity the calibration analysis uses,
   rather than a tie / not-tie split. Ties are only 7.7% of the corpus, so a
   binary split throws away most of the signal and would not be comparable to
   the existing result.

Writes outputs/stability_by_coder.csv and outputs/stability_by_response.csv.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chisquare, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (HUMANS, MISSING, NOT_REPORTED, OUTPUTS, add_consensus, encode,
                    kappa_int, load_matrix, wilson_ci)

RUNS_CSV = OUTPUTS / "stability_runs.csv"
N_RUNS = 3


def human_agreement_per_item(mx):
    """Share of agreeing human coder pairs, per response.

    NaN where fewer than two humans labelled it, since a single rating carries
    no agreement. Three responses carry a single human label, so this is not
    hypothetical.
    """
    data, _ = encode(mx, HUMANS)
    out = np.full(len(mx), np.nan)
    for i in range(len(mx)):
        row = data[i]
        row = row[row != MISSING]
        if row.size < 2:
            continue
        pairs = list(itertools.combinations(row, 2))
        out[i] = sum(a == b for a, b in pairs) / len(pairs)
    return pd.Series(out, index=mx.index)


def main():
    if not RUNS_CSV.exists():
        raise SystemExit(f"{RUNS_CSV} not found. Run src/run_stability.py first.")
    d = pd.read_csv(RUNS_CSV)
    d = d[~d.coder.isin(NOT_REPORTED)]

    # Assert what was consumed, not what was asked for. A partial run analysed
    # as a whole one would report flip rates from whichever coders finished.
    failed = d[d.Class.isna() | (d.Class == "")]
    if len(failed):
        print(f"[WARN] {len(failed)} calls returned no label and are excluded:")
        print(failed.groupby("coder").size().to_string())
        d = d.drop(failed.index)
    unparseable = int((d.Class == "Unparseable").sum())
    if unparseable:
        print(f"[WARN] {unparseable} responses were unparseable and count as a label")

    counts = d.groupby(["coder", "run"]).size().unstack(fill_value=0)
    # Responses, not participants. SubjectID alone counts the 60 people, so a
    # complete run of 500 responses would read as 60 and every coder would be
    # reported incomplete.
    n_items = int(d.groupby(["SubjectID", "TrialNumber"]).ngroups)
    complete = counts[(counts == n_items).all(axis=1)].index.tolist()
    partial = [c for c in counts.index if c not in complete]
    if partial:
        print(f"[WARN] incomplete, excluded: {', '.join(partial)}")
        print(counts.loc[partial].to_string())
    if not complete:
        raise SystemExit("no coder has all three runs complete")
    d = d[d.coder.isin(complete)]
    print(f"{len(complete)} coders x {N_RUNS} runs x {n_items} responses\n")

    wide = d.pivot_table(index=["SubjectID", "TrialNumber"], columns=["coder", "run"],
                         values="Class", aggfunc="first")

    mx = add_consensus(load_matrix())
    mx["h_agree"] = human_agreement_per_item(mx)
    key = mx.set_index(["SubjectID", "TrialNumber"]).h_agree
    h_agree = key.reindex(wide.index)

    # ---- 1 and 2: per coder -------------------------------------------------
    rows, flips_per_item = [], pd.Series(0, index=wide.index)
    odd_counts = np.zeros(N_RUNS, dtype=int)
    for coder in complete:
        sub = wide[coder]
        runs = [sub[r] for r in range(1, N_RUNS + 1)]
        same = np.ones(len(sub), dtype=bool)
        for a, b in itertools.combinations(range(N_RUNS), 2):
            same &= (runs[a].values == runs[b].values)
        n_same = int(same.sum())
        lo, hi = wilson_ci(n_same, len(sub))

        # pairwise kappa across runs, on this coder's own labels
        cats = sorted({str(v) for v in sub.values.ravel() if pd.notna(v)})
        code = {c: i for i, c in enumerate(cats)}
        enc = [np.array([code.get(str(v), MISSING) for v in r.values]) for r in runs]
        ks = [kappa_int(enc[a], enc[b], len(cats))
              for a, b in itertools.combinations(range(N_RUNS), 2)]

        # which run was the odd one out, where exactly one differed
        odd = np.full(len(sub), -1)
        for i in range(len(sub)):
            vals = [str(r.values[i]) for r in runs]
            for j in range(N_RUNS):
                others = [vals[k] for k in range(N_RUNS) if k != j]
                if others[0] == others[1] and vals[j] != others[0]:
                    odd[i] = j
                    break
        for j in range(N_RUNS):
            odd_counts[j] += int((odd == j).sum())

        flips_per_item += (~same).astype(int)
        flipped = ~same
        rows.append(dict(
            coder=coder, n=len(sub), n_identical=n_same,
            pct_identical=round(100 * n_same / len(sub), 2),
            wilson_lo=round(lo, 2), wilson_hi=round(hi, 2),
            kappa_across_runs=round(float(np.nanmean(ks)), 4),
            n_flipped=int(flipped.sum()),
            odd_run_1=int((odd == 0).sum()), odd_run_2=int((odd == 1).sum()),
            odd_run_3=int((odd == 2).sum()),
            n_three_way=int((flipped & (odd == -1)).sum()),
            mean_h_agree_flipped=round(float(h_agree[flipped].mean()), 4) if flipped.any() else np.nan,
            mean_h_agree_stable=round(float(h_agree[~flipped].mean()), 4),
        ))

    by_coder = pd.DataFrame(rows).sort_values("pct_identical", ascending=False)
    by_coder.to_csv(OUTPUTS / "stability_by_coder.csv", index=False)

    hdr = f"{'coder':<26}{'identical %':>13}{'95% CI':>16}{'kappa':>8}{'flips':>7}"
    print("1. HOW OFTEN EACH CODER REPRODUCED ITSELF")
    print(hdr); print("-" * len(hdr))
    for r in by_coder.itertuples():
        print(f"{r.coder:<26}{r.pct_identical:>13.1f}"
              f"{f'[{r.wilson_lo:.1f}, {r.wilson_hi:.1f}]':>16}"
              f"{r.kappa_across_runs:>8.3f}{r.n_flipped:>7}")

    # ---- 2: the cache check -------------------------------------------------
    print("\n2. WAS IT THE CACHE  (run 1 missed the cache; runs 2 and 3 hit it)")
    total_odd = int(odd_counts.sum())
    if total_odd < 10:
        print(f"   only {total_odd} single-run disagreements; too few to test. "
              "Treat the caching assumption as unchecked.")
    else:
        chi, p = chisquare(odd_counts)
        print(f"   odd run was run 1: {odd_counts[0]}, run 2: {odd_counts[1]}, "
              f"run 3: {odd_counts[2]}  (n = {total_odd})")
        print(f"   uniform across runs: chi2 = {chi:.2f}, p = {p:.3f}")
        print("   " + ("run 1 does NOT stand apart, so caching shows no sign of "
                       "changing sampling." if p >= .05 else
                       "runs are NOT interchangeable. If run 1 is the outlier the "
                       "cache is implicated and this run cannot measure stability."))

    # ---- 3: do they fail on the same responses ------------------------------
    per_item = pd.DataFrame({"n_coders_flipped": flips_per_item, "human_agreement": h_agree})
    per_item.to_csv(OUTPUTS / "stability_by_response.csv")

    print("\n3. DO THE CODERS FAIL ON THE SAME RESPONSES")
    dist = flips_per_item.value_counts().sort_index()
    n_any = int((flips_per_item > 0).sum())
    print(f"   {n_any} of {len(wide)} responses flipped for at least one coder")
    print("   responses by how many coders flipped them:")
    for k, v in dist.items():
        print(f"     {k:>2} coder(s): {v:>4}")

    # If flips were independent across coders, the count per response would be
    # Poisson-binomial with each coder's own rate, and its variance is the sum
    # of p(1-p) over coders. Not n*pbar*(1-pbar): the coders' rates differ by a
    # factor of five, and pooling them overstates the independent variance, so
    # the pooled version quietly understates the clustering it is meant to show.
    rates = (by_coder.set_index("coder").n_flipped / len(wide))
    exp_var = float(sum(p * (1 - p) for p in rates))
    print(f"\n   mean flips per response {flips_per_item.mean():.3f}, "
          f"variance {flips_per_item.var():.3f}")
    print(f"   variance if coders failed independently: {exp_var:.3f}  "
          f"(ratio {flips_per_item.var() / exp_var:.2f}; above 1 means they cluster)")

    ok = h_agree.notna()
    rho, p = spearmanr(flips_per_item[ok], h_agree[ok])
    print(f"\n   coders flipping a response vs human agreement on it: "
          f"rho = {rho:.3f}, p = {p:.4g}  (n = {int(ok.sum())})")
    flipped_any = flips_per_item > 0
    print(f"   mean human agreement, responses that flipped:      "
          f"{h_agree[flipped_any & ok].mean():.3f}")
    print(f"   mean human agreement, responses that never flipped:"
          f" {h_agree[~flipped_any & ok].mean():.3f}")
    # The control that matters. Some categories are both harder for humans and
    # more unstable for coders, so the overall correlation could be a category
    # effect rather than a response-level one. Conditioning on the human
    # consensus label removes it. This is the same control run_calibration.py
    # applies to the confidence result, deliberately, so the two are comparable.
    cons = mx.set_index(["SubjectID", "TrialNumber"]).human_consensus.reindex(wide.index)
    within = []
    print("\n   within category, which separates this from a category effect:")
    for cat, idx in pd.Series(cons).dropna().groupby(lambda i: cons[i]).groups.items():
        g_f, g_h = flips_per_item.loc[idx], h_agree.loc[idx]
        keep = g_h.notna()
        if keep.sum() < 25 or g_f[keep].nunique() < 2 or g_h[keep].nunique() < 2:
            continue
        r, pp = spearmanr(g_f[keep], g_h[keep])
        within.append(r)
        print(f"     {cat:<16} n = {int(keep.sum()):>4}   rho = {r:+.3f}   p = {pp:.3g}")
    if within:
        print(f"     {'mean':<16} {'':>8}   rho = {np.mean(within):+.3f}   "
              f"({len(within)} categories with n >= 25)")

    print("\n   " + ("Negative rho means the responses coders could not reproduce are the "
                     "ones the humans disagreed about." if rho < 0 else
                     "No such relationship. Instability does not track human disagreement, "
                     "and this line of support is not available."))
    if within and np.mean(within) >= 0:
        print("   But it does not survive conditioning on category, so it is a property "
              "of which categories are hard, not of which responses are.")

    print(f"\nwrote {OUTPUTS / 'stability_by_coder.csv'}")
    print(f"wrote {OUTPUTS / 'stability_by_response.csv'}")


if __name__ == "__main__":
    main()
