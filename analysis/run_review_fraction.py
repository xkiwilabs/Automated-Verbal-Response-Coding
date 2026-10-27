"""Can you set the review fraction from a sample instead of from complete coding?

Computes   the review fraction f that Box 1 route A would have returned if it
           had been estimated from a human-coded random sample of 5% or 10%,
           against the f that complete coding actually gives.
Reads      data/combined-coding-matrix.csv
           outputs/typesafe_per_response.csv
Writes     outputs/review_fraction_simulation.csv
Feeds      the Box 1 route A justification in the Discussion.

Box 1 route A tells a reader to set f from a small human-coded sample, and the
Discussion concedes that this is the one step the study did not itself perform.
It can be simulated, because we hold complete coding: draw a sample, set f from
the sample alone, and compare against the answer the full data gives.

    rank the scorable responses by the coder's confidence, least confident first
    draw a random sample of the corpus and pretend only those are human-coded
    for each candidate cut, estimate the residual error above it FROM THE SAMPLE
    take the smallest f whose estimated residual is at or below the tolerance

The headline is that this works: the median f from a 10% sample is the f that
complete coding gives, and a 5% sample lands one grid point below it.

The headline is also not the whole result, and the rest of it matters more for a
reader who is going to follow the recipe. Choosing the SMALLEST f whose ESTIMATED
residual clears the tolerance stops as soon as sampling noise dips below the
line, so it stops early. The estimate of f is roughly right, but the procedure
misses the tolerance it was aiming at about half the time -- 54% of draws at 5%
and 47% at 10%. Doubling the sample does not fix this, because the bias is in
the stopping rule and not in the sample size.

So this script evaluates two rules, not one. Adding a small fixed margin to the
chosen f costs a few per cent more review and brings the miss rate to 13% at 5%
and 7% at 10%. That is the version worth recommending, and it is the reason Box 1
should give a range with a margin rather than the bare argmin.

A one-sided 95% upper bound on the sampled residual, which is the textbook fix,
is also computed and is reported as never reached: with 5-10% of this corpus the
interval above a cut is wider than the tolerance itself at every f, so the rule
never fires. That is a real finding about sample sizes this small and not a bug.

    python analysis/run_review_fraction.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (HUMANS, MISSING, OUTPUTS, encode, load_matrix, majority_int,
                    wilson_ci)

GRID = np.arange(0.0, 1.001, 0.01)   # candidate review fractions
TOLERANCES = (0.02, 0.03)            # allowed residual error on the unreviewed remainder
SAMPLE_FRACTIONS = (0.05, 0.10)      # the 5-10% Box 1 route A suggests
MARGIN = 0.05                        # added to the chosen f by the margin rule
N_SIM = 2_000
SEED = 0

# Below this many sampled responses above a cut the estimate is meaningless.
# Verified immaterial: 0, 20 and 50 give the same medians and the same reach.
MIN_ABOVE = 20

EXPECT_N = 3_986
EXPECT_ERRORS = 321


def load_ranked():
    """Scorable responses, sorted least-confident first, as a correctness mask."""
    mx = load_matrix()
    ts = pd.read_csv(OUTPUTS / "typesafe_per_response.csv")[
        ["SubjectID", "TrialNumber", "confidence"]]
    m = mx.merge(ts, on=["SubjectID", "TrialNumber"], how="inner")
    data, cats = encode(m, HUMANS)
    consensus = majority_int(data)
    code = {c: i for i, c in enumerate(cats)}
    predicted = np.array([code.get(str(c).lower(), MISSING) for c in m["typesafe_jev"]])
    scorable = consensus != MISSING      # a human tie has no consensus to score against
    correct = (predicted == consensus)[scorable]
    confidence = m.confidence.to_numpy()[scorable]
    return correct[np.argsort(confidence, kind="stable")]


def true_residual(correct_sorted, f):
    """The error rate actually left on the unreviewed remainder at fraction f."""
    rest = correct_sorted[int(round(f * len(correct_sorted))):]
    return float((~rest).mean()) if len(rest) else 0.0


def choose_f(correct_sorted, sample_idx, tol, rule, margin):
    """The f a reader would pick, seeing only the sampled responses."""
    n = len(correct_sorted)
    for f in GRID:
        above = sample_idx[sample_idx >= int(round(f * n))]
        if len(above) < MIN_ABOVE:
            continue
        bad, total = int((~correct_sorted[above]).sum()), len(above)
        stat = bad / total if rule != "upper_bound" else wilson_ci(bad, total)[1]
        if stat <= tol:
            return min(f + margin, 1.0)
    return np.nan


def main():
    correct = load_ranked()
    n = len(correct)
    n_err = int((~correct).sum())
    print(f"scorable n = {n:,}, errors = {n_err}, unaided accuracy {100 * correct.mean():.2f}%\n")
    assert n == EXPECT_N, f"{n} scorable, expected {EXPECT_N}"
    assert n_err == EXPECT_ERRORS, f"{n_err} errors, expected {EXPECT_ERRORS}"

    rules = [("smallest f, point estimate", "point", 0.0),
             (f"the same, plus a {MARGIN:.2f} margin", "point", MARGIN),
             ("smallest f, 95% upper bound", "upper_bound", 0.0)]

    rows = []
    print(f"{'rule':<30}{'tol':>5}{'sample':>8}{'median f':>10}{'90% of draws':>16}"
          f"{'found':>7}{'misses tol':>12}")
    for tol in TOLERANCES:
        full_f = next(f for f in GRID if true_residual(correct, f) <= tol)
        print(f"\n  complete coding gives f = {full_f:.2f} at tolerance {tol:.0%}")
        for name, rule, margin in rules:
            for p in SAMPLE_FRACTIONS:
                n_s = int(round(p * n))
                rng = np.random.default_rng(SEED)
                chosen = np.array([
                    choose_f(correct, np.sort(rng.choice(n, n_s, replace=False)),
                             tol, rule, margin)
                    for _ in range(N_SIM)])
                found = ~np.isnan(chosen)
                rec = dict(tolerance=tol, rule=rule, margin=margin, sample_fraction=p,
                           n_sampled=n_s, full_coding_f=full_f, n_sim=N_SIM,
                           pct_found=round(100 * found.mean(), 1))
                if found.any():
                    v = chosen[found]
                    resid = np.array([true_residual(correct, f) for f in v])
                    lo, hi = np.percentile(v, [5, 95])
                    rec.update(median_f=round(float(np.median(v)), 4),
                               p5_f=round(float(lo), 4), p95_f=round(float(hi), 4),
                               median_true_residual=round(float(np.median(resid)), 5),
                               pct_misses_tolerance=round(100 * float((resid > tol + 1e-12).mean()), 1))
                    print(f"{name:<30}{tol:>5.0%}{p:>8.0%}{np.median(v):>10.2f}"
                          f"{f'[{lo:.2f}, {hi:.2f}]':>16}{100 * found.mean():>6.0f}%"
                          f"{rec['pct_misses_tolerance']:>11.0f}%")
                else:
                    print(f"{name:<30}{tol:>5.0%}{p:>8.0%}{'--':>10}{'never reached':>16}"
                          f"{0:>6}%{'--':>12}")
                rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUTS / "review_fraction_simulation.csv", index=False)
    print(f"\nwrote {OUTPUTS / 'review_fraction_simulation.csv'}")

    point = out[(out.rule == "point") & (out.margin == 0)]
    assert (point.pct_misses_tolerance > 40).all(), (
        "the point-estimate rule is supposed to miss its tolerance about half the time; "
        "if that is no longer true the Discussion's caveat about it needs rewriting")
    print("\nThe sample recovers about the right f. The stopping rule is what biases it:\n"
          "taking the smallest f that clears the tolerance in-sample stops on noise, so\n"
          "it misses the tolerance roughly half the time at both sample sizes. A small\n"
          "margin fixes that; a larger sample does not.")


if __name__ == "__main__":
    main()
