"""Does a coder's uncertainty track where the four humans disagreed?

Every other coder in the study emits only a label, so agreement can be measured
in aggregate (kappa) but not per response. TypeSafe returns a probability
distribution, and Gemma's logprobs can be read as one, so both can be asked a
question kappa cannot: do they know which responses are hard?

Outcome variable is per-item human agreement -- the share of available human
pairs that agree on that response. Five levels, 28.7% of items non-unanimous.

The category control is the point of this script. Human agreement is already
known to be far lower on the rule-based categories, so a raw correlation would
partly restate that. The within-category correlations are what distinguish
genuine item-level calibration from the category effect.

Writes  outputs/calibration_vs_human_disagreement.csv
Feeds   the calibration figure, and the calibration statistics in Results.
"""
import itertools, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HUMANS, MISSING, ORDER, OUTPUTS, encode, load_matrix, majority_int

OUT = OUTPUTS
SIGNALS = [("typesafe_p_chosen", "p_chosen"),
           ("typesafe_confidence", "confidence"),
           ("gemma_logprob", "gemma_p_chosen"),
           ("embed_logreg_proba", "logreg_p_chosen")]


def item_agreement(row):
    """Share of available human pairs that agree. NaN if fewer than two coders."""
    labels = [x for x in row if isinstance(x, str)]
    pairs = list(itertools.combinations(labels, 2))
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else np.nan


def load():
    ts = pd.read_csv(OUT / "typesafe_per_response.csv")
    gm = pd.read_csv(OUT / "gemma_logprobs.csv")
    lr = pd.read_csv(OUT / "embed_logreg_proba.csv")
    m = (load_matrix()
         .merge(ts[["SubjectID", "TrialNumber", "p_chosen", "confidence"]],
                on=["SubjectID", "TrialNumber"])
         .merge(gm[["SubjectID", "TrialNumber", "gemma_p_chosen"]],
                on=["SubjectID", "TrialNumber"])
         .merge(lr[["SubjectID", "TrialNumber", "logreg_p_chosen"]],
                on=["SubjectID", "TrialNumber"]))
    if len(m) != 4320:
        raise SystemExit(f"expected 4320 rows after merge, got {len(m)}")
    return m


def main():
    m = load()
    data, cats = encode(m, HUMANS)
    code = {c: i for i, c in enumerate(cats)}
    cons = majority_int(data)
    m["tied"] = cons == MISSING
    m["human_agree"] = [item_agreement(r) for r in m[HUMANS].values]
    n_ties = int(m.tied.sum())
    print(f"n={len(m)}  ties={n_ties}  non-unanimous items={(m.human_agree < 1).sum()}\n")

    rows = []
    print(f"{'signal':<24}{'rho':>8}{'AUC':>8}{'mean':>8}{'median':>8}{'p>.99':>8}{'range':>8}")
    for name, col in SIGNALS:
        rho, p = spearmanr(m[col], m["human_agree"])
        auc = roc_auc_score(m["tied"], -m[col])
        by = m.groupby("human_agree")[col].mean()
        rng = by.max() - by.min()
        rows.append(dict(signal=name, scope="overall", n=len(m), rho=round(rho, 4),
                         p_value=p, auc_ties=round(auc, 4), mean=round(m[col].mean(), 4),
                         median=round(m[col].median(), 4),
                         pct_above_99=round((m[col] > 0.99).mean() * 100, 1),
                         dynamic_range=round(rng, 4)))
        print(f"{name:<24}{rho:>8.3f}{auc:>8.3f}{m[col].mean():>8.3f}"
              f"{m[col].median():>8.3f}{(m[col] > 0.99).mean()*100:>7.1f}%{rng:>8.3f}")

    print(f"\nwithin-category rho (the control):\n{'category':<17}"
          + "".join(f"{n:>21}" for n, _ in SIGNALS))
    for c in ORDER:
        sel = cons == code[c]
        if sel.sum() <= 40:
            continue
        line = f"{c:<17}"
        for name, col in SIGNALS:
            rho, p = spearmanr(m.loc[sel, col], m.loc[sel, "human_agree"])
            rows.append(dict(signal=name, scope=f"within:{c}", n=int(sel.sum()),
                             rho=round(rho, 4), p_value=p, auc_ties=None, mean=None,
                             median=None, pct_above_99=None, dynamic_range=None))
            line += f"{rho:>21.3f}"
        print(line)

    print("\nmean signal by human agreement level:")
    g = m.groupby("human_agree").agg(n=("tied", "size"),
                                     **{n: (c, "mean") for n, c in SIGNALS}).round(4)
    print(g.to_string())
    g.reset_index().to_csv(OUT / "calibration_by_agreement_level.csv", index=False)

    pd.DataFrame(rows).to_csv(OUT / "calibration_vs_human_disagreement.csv", index=False)
    print(f"\nwrote {OUT/'calibration_vs_human_disagreement.csv'}")
    print(f"wrote {OUT/'calibration_by_agreement_level.csv'}")


if __name__ == "__main__":
    main()
