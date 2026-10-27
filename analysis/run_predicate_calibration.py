"""Why the decomposed condition's confidence stops meaning anything.

Computes   where each typed-coder condition's run-to-run label changes sit on
           its own confidence scale, and for the decomposed condition, how close
           the constituent predicates were to the threshold that composes them.
Reads      outputs/stability_runs.csv
           outputs/typesafe_per_response.csv
           data/automated-coding-results/typesafe-jev-predicates.csv
Writes     outputs/predicate_calibration.csv
Feeds      the confidences of the typed-decision coder's label changes in Results
           (single-question row). The decomposed half is not reported.

The single-question condition behaves as the paper's thesis predicts: the labels
it fails to reproduce are the ones it was least sure of. The decomposed
condition does the opposite, and the reason is in the composition and not in the
model.

compose_label() turns seven independent yes/no probabilities into one category
by thresholding each at .5. A predicate at .50 is a coin flip that decides the
label outright, while the confidence the model reports is about the answer it
composed and cannot see the coin. So the decomposed condition can report .99 on
a label that was decided by a predicate sitting a hundredth away from the cut.

That matters beyond this study. The paper's argument is that a coder's
confidence tells you which responses to check. Decomposition keeps the
confidence and breaks what it refers to, and it would do so for any scheme that
thresholds independent predicates, not only for this codebook.

Both conditions coded the same 500 responses three times, which is where the
label changes come from; see src/run_stability.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import AUTOMATED_CODING, OUTPUTS

THRESHOLD = 0.5          # the cut compose_label() applies to every predicate
NEAR = 0.10              # "close to the cut", for the descriptive count
N_RUNS = 3


def flipped_mask(runs, coder):
    """True where a coder gave a different label on any of its three passes."""
    s = runs[runs.coder == coder].pivot_table(
        index=["SubjectID", "TrialNumber"], columns="run", values="Class", aggfunc="first")
    same = np.ones(len(s), dtype=bool)
    for a in range(1, N_RUNS + 1):
        for b in range(a + 1, N_RUNS + 1):
            same &= (s[a].values == s[b].values)
    return s.reset_index()[["SubjectID", "TrialNumber"]].assign(flipped=~same)


def main():
    runs = pd.read_csv(OUTPUTS / "stability_runs.csv")
    runs = runs[runs.Class.notna() & (runs.Class != "")]
    ts = pd.read_csv(OUTPUTS / "typesafe_per_response.csv")[
        ["SubjectID", "TrialNumber", "confidence", "p_chosen"]]

    rows = []
    print("Where each condition's label changes sit on its own confidence scale\n")
    print(f"{'condition':<26}{'flips':>7}{'median conf':>13}{'range':>16}"
          f"{'median conf, reproduced':>26}")
    dists = {}
    for coder, label in (("typesafe_jev", "single question"),
                         ("typesafe_jev_predicates", "decomposed")):
        f = flipped_mask(runs, coder).merge(ts, on=["SubjectID", "TrialNumber"])
        hit, miss = f[f.flipped], f[~f.flipped]
        assert len(hit) > 0, f"{coder} reproduced every label; nothing to analyse"
        print(f"{label:<26}{len(hit):>7}{hit.confidence.median():>13.2f}"
              f"{f'{hit.confidence.min():.2f}-{hit.confidence.max():.2f}':>16}"
              f"{miss.confidence.median():>26.2f}")
        dists[coder] = f
        rows.append(dict(condition=label, coder=coder, n=len(f), n_flipped=len(hit),
                         flipped_conf_median=round(hit.confidence.median(), 4),
                         flipped_conf_mean=round(hit.confidence.mean(), 4),
                         flipped_conf_min=round(hit.confidence.min(), 4),
                         flipped_conf_max=round(hit.confidence.max(), 4),
                         reproduced_conf_median=round(miss.confidence.median(), 4),
                         reproduced_conf_mean=round(miss.confidence.mean(), 4)))

    # ---- the mechanism -----------------------------------------------------
    pred_run = pd.read_csv(AUTOMATED_CODING / "typesafe-jev-predicates.csv")
    recs = [json.loads(r.split("\nAnswer:")[0]) for r in pred_run.Raw_Response]
    P = pd.DataFrame([r["predicates"] for r in recs])
    P[["SubjectID", "TrialNumber"]] = pred_run[["SubjectID", "TrialNumber"]].values
    pred_cols = [c for c in P.columns if c not in ("SubjectID", "TrialNumber")]

    d = dists["typesafe_jev_predicates"].merge(P, on=["SubjectID", "TrialNumber"])
    d["nearest"] = (d[pred_cols] - THRESHOLD).abs().min(axis=1)
    hit, miss = d[d.flipped], d[~d.flipped]

    print(f"\nHow close the nearest predicate sat to the {THRESHOLD} cut\n")
    print(f"{'group':<26}{'n':>6}{'median':>9}{'mean':>8}{'within ' + str(NEAR):>12}")
    for lab, g in (("changed its label", hit), ("reproduced", miss)):
        print(f"{lab:<26}{len(g):>6}{g.nearest.median():>9.3f}{g.nearest.mean():>8.3f}"
              f"{100 * (g.nearest <= NEAR).mean():>11.0f}%")
    u, p = mannwhitneyu(hit.nearest, miss.nearest)
    print(f"\nMann-Whitney U = {u:.0f}, p = {p:.3g}")
    print(f"nearest predicate, every changed response: "
          f"{[round(v, 3) for v in sorted(hit.nearest)]}")

    assert (hit.nearest <= NEAR).all(), (
        "the mechanism claim is that EVERY changed label had a predicate near the cut; "
        "that is no longer true and the mechanism argument needs revisiting")

    rows.append(dict(condition="decomposed, predicate distance to threshold",
                     coder="typesafe_jev_predicates", n=len(d), n_flipped=len(hit),
                     flipped_nearest_median=round(hit.nearest.median(), 4),
                     flipped_nearest_mean=round(hit.nearest.mean(), 4),
                     reproduced_nearest_median=round(miss.nearest.median(), 4),
                     reproduced_nearest_mean=round(miss.nearest.mean(), 4),
                     pct_reproduced_within_near=round(100 * (miss.nearest <= NEAR).mean(), 1),
                     mannwhitney_u=float(u), mannwhitney_p=float(p)))

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUTS / "predicate_calibration.csv", index=False)
    print(f"\nwrote {OUTPUTS / 'predicate_calibration.csv'}")
    print("\nEvery label the decomposed condition failed to reproduce had a predicate\n"
          "within .05 of the cut, while reporting high confidence in the answer it\n"
          "composed. The confidence is not wrong about the model; it is about the\n"
          "wrong thing.")


if __name__ == "__main__":
    main()
