"""Threshold and precedence sweep for the TypeSafe predicate condition.

The predicate condition's label is produced by compose_label(), a hand-written
encoding of the codebook's precedence rules with an arbitrary 0.5 threshold.
That function is part of the experiment, so a weak result from the default
settings cannot be attributed to decomposition until the settings themselves
have been varied. Every predicate probability is stored per response, so this
sweep costs no API calls.

Variants:
  codebook   ill_defined -> multiple -> content(argmax) -> table_object -> actor-movement
             (as shipped; `multiple` outranks the content categories because the
              codebook defines it by unclear ordering)
  approved   ill_defined -> (>=2 content AND multiple) -> content -> table_object -> ...
             (the sketch originally approved, before the walk-to-table-or-kitchen case)
  content1st content(argmax) -> multiple -> ill_defined -> table_object -> ...
  argmax     no precedence: highest predicate wins, mapped to its category

Writes outputs/predicate_sweep.csv
"""
import json
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (AUTOMATED_CODING, HUMANS, MISSING, ORDER, OUTPUTS, encode,
                    kappa_int, load_matrix, majority_int)

CONTENT = ["drink", "pour", "clear", "eat"]
OUT = OUTPUTS


def compose(p, t, variant):
    hits = {c: p[c] for c in CONTENT if p[c] >= t}
    if variant == "argmax":
        best = max(p, key=p.get)
        return {"table_object": "object-action", "multiple": "multiple",
                "ill_defined": "other"}.get(best, best)
    if variant == "content1st":
        if hits: return max(hits, key=hits.get)
        if p["multiple"] >= t: return "multiple"
        if p["ill_defined"] >= t: return "other"
        return "object-action" if p["table_object"] >= t else "actor-movement"
    if p["ill_defined"] >= t: return "other"
    if variant == "approved":
        if len(hits) >= 2 and p["multiple"] >= t: return "multiple"
    else:                                     # codebook (as shipped)
        if p["multiple"] >= t: return "multiple"
    if hits: return max(hits, key=hits.get)
    return "object-action" if p["table_object"] >= t else "actor-movement"


def main():
    run = AUTOMATED_CODING / "typesafe-jev-predicates.csv"
    if not run.exists():
        raise SystemExit(f"predicate run not found: {run}")
    d = pd.read_csv(run)
    recs = [json.loads(r.split("\nAnswer:")[0]) for r in d.Raw_Response]
    if "predicates" not in recs[0]:
        raise SystemExit(f"{run} is not a predicate run")
    print(f"source: {run.name}  n={len(d)}")
    preds = pd.DataFrame([r["predicates"] for r in recs])
    keys = d[["SubjectID", "TrialNumber"]].reset_index(drop=True)

    mx = load_matrix()
    order = mx[["SubjectID", "TrialNumber"]].merge(
        keys.assign(_i=np.arange(len(keys))), on=["SubjectID", "TrialNumber"], how="left")
    assert order._i.notna().all()
    preds = preds.iloc[order._i.astype(int).values].reset_index(drop=True)

    data, cats = encode(mx, HUMANS); K = len(cats)
    code = {c: i for i, c in enumerate(cats)}
    cons = majority_int(data); ok = cons != MISSING
    P = preds.to_dict("records")

    rows = []
    print(f"\n{'variant':<12}" + "".join(f"{t:>8.2f}" for t in np.arange(0.2, 0.85, 0.05)))
    for variant in ["codebook", "approved", "content1st", "argmax"]:
        line = f"{variant:<12}"
        for t in np.arange(0.2, 0.85, 0.05):
            lab = [compose(p, t, variant) for p in P]
            pred = np.array([code.get(c, MISSING) for c in lab])
            k = float(np.mean([kappa_int(pred, data[:, j], K) for j in range(4)]))
            acc = (pred[ok] == cons[ok]).mean() * 100
            rows.append(dict(variant=variant, threshold=round(t, 2),
                             kappa=round(k, 4), accuracy=round(acc, 2)))
            line += f"{k:>8.3f}"
        print(line)

    r = pd.DataFrame(rows)
    r.to_csv(OUT / "predicate_sweep.csv", index=False)
    best = r.loc[r.kappa.idxmax()]
    print(f"\nbest: {best.variant} @ threshold {best.threshold} -> kappa {best.kappa:.4f} "
          f"(accuracy {best.accuracy:.1f}%)")
    print("reference: Choice condition kappa .8132 | human ceiling .79 | embed logreg .77")
    print(f"\nwrote {OUT/'predicate_sweep.csv'}")


if __name__ == "__main__":
    main()
