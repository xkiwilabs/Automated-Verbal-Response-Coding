"""Does the embedding baseline depend on which sentence encoder it uses?

Computes   the zero-shot and supervised embedding kappas against the humans with
           all-MiniLM-L6-v2 and with all-mpnet-base-v2, and the paired
           difference between them.
Reads      data/combined-coding-matrix.csv, data/response-corpus.csv
           codebook/coder_instructions.md
Writes     outputs/encoder_robustness.csv
Feeds      the encoder robustness check in Methods.

Methods reports that substituting the larger all-mpnet-base-v2 for
all-MiniLM-L6-v2 lowers the zero-shot baseline and leaves the supervised ceiling
alone. That is a claim about two models and four numbers, and until this script
existed it was a claim with no artefact behind it. It went stale once already:
a docstring in rebuild_embedding_coders.py carried ".51 down to .32", which is
not the like-for-like comparison and matches nothing measurable here.

The check that makes the rest of it trustworthy is that MiniLM is recomputed
from scratch alongside mpnet rather than read from kappa_with_ci.csv. If the
MiniLM numbers come back equal to the published ones, the mpnet numbers were
produced by the same pipeline and are comparable; if they do not, nothing here
means anything. That equality is asserted.

The result is that the prototype degrades, not the embedding. Zero-shot drops by
a wide margin because a stronger encoder places the codebook's include-examples
more confidently in a semantic space the rule-based categories do not live in.
Give the same embeddings labels to train on and the difference disappears.

Downloads all-mpnet-base-v2, about 420 MB, the first time it runs.

    python analysis/run_encoder_robustness.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestCentroid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CORPUS, HUMANS, ORDER, OUTPUTS, encode, kappa_int,
                    load_matrix, pct_ci)
from rebuild_embedding_coders import CODEBOOK, load_class_examples, majority_label

ENCODERS = [("MiniLM", "all-MiniLM-L6-v2"), ("mpnet", "all-mpnet-base-v2")]
N_BOOT = 10_000
SEED = 0

# The published MiniLM values, from outputs/kappa_with_ci.csv. Recomputing them
# here is the control on the whole comparison, so a drift is fatal, not cosmetic.
EXPECT_MINILM = {"zeroshot": 0.5539, "centroid_cv": 0.5508, "logreg_cv": 0.7680}


def columns_for(model, texts, mx, X_cache):
    """The three embedding coder columns for one encoder."""
    X = X_cache
    examples = load_class_examples(CODEBOOK)

    def prototype(phrases):
        v = model.encode(phrases, normalize_embeddings=True,
                         show_progress_bar=False).mean(axis=0)
        return v / (np.linalg.norm(v) + 1e-12)

    P = np.vstack([prototype(examples[c]) for c in ORDER])
    cols = {"zeroshot": np.array(ORDER)[(X @ P.T).argmax(axis=1)]}

    y = mx[HUMANS].apply(majority_label, axis=1)
    labelled = y.notna().values
    Xl, yl, idx_l = X[labelled], y[labelled].astype(str).values, mx.index[labelled]

    def oof(make):
        pred = pd.Series(index=mx.index, dtype="object")
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xl, yl):
            pred.loc[idx_l[te]] = make().fit(Xl[tr], yl[tr]).predict(Xl[te])
        miss = pred.isna().values
        if miss.any():
            pred.loc[mx.index[miss]] = make().fit(Xl, yl).predict(X[miss])
        return pred.values

    cols["centroid_cv"] = oof(NearestCentroid)
    cols["logreg_cv"] = oof(lambda: LogisticRegression(max_iter=2000))
    return cols


def main():
    from sentence_transformers import SentenceTransformer

    mx = load_matrix()
    corpus = pd.read_csv(CORPUS)[["SubjectID", "TrialNumber", "Transcription"]]
    d = mx[["SubjectID", "TrialNumber"]].merge(corpus, on=["SubjectID", "TrialNumber"],
                                               how="left")
    assert len(d) == len(mx) and d.Transcription.notna().all()
    texts = d.Transcription.fillna("").tolist()

    built = {}
    for tag, name in ENCODERS:
        print(f"embedding {len(texts):,} transcriptions with {name} ...", flush=True)
        model = SentenceTransformer(name)
        X = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        built[tag] = columns_for(model, texts, mx, X)

    tmp = mx.copy()
    names = []
    for tag, cols in built.items():
        for kind, values in cols.items():
            col = f"{tag}_{kind}"
            tmp[col] = values
            names.append(col)

    # One encoding for every column, so every kappa uses the same category codes.
    data, cats = encode(tmp, HUMANS + names)
    K = len(cats)
    idx = {c: i for i, c in enumerate(HUMANS + names)}
    h_idx = [idx[c] for c in HUMANS]

    def mean_kappa(col, rows=None):
        a = data[:, idx[col]] if rows is None else data[rows, idx[col]]
        return float(np.mean([kappa_int(a, data[:, j] if rows is None else data[rows, j], K)
                              for j in h_idx]))

    point = {c: mean_kappa(c) for c in names}
    for kind, expected in EXPECT_MINILM.items():
        got = point[f"MiniLM_{kind}"]
        assert abs(got - expected) < 5e-4, (
            f"MiniLM_{kind} recomputes to {got:.4f}, published {expected:.4f}. This script "
            "is not reproducing the published pipeline, so its mpnet numbers mean nothing.")
    print("MiniLM reproduces the published values, so the comparison is like for like.\n")

    rng = np.random.default_rng(SEED)
    n_rows = data.shape[0]
    boot = {c: np.empty(N_BOOT) for c in names}
    print(f"bootstrapping {N_BOOT:,} paired resamples ...", flush=True)
    for b in range(N_BOOT):
        rows = rng.integers(0, n_rows, n_rows)
        for c in names:
            boot[c][b] = mean_kappa(c, rows)

    rows_out = []
    print(f"\n{'encoder':<10}{'column':<14}{'kappa':>9}{'95% CI':>20}")
    for tag, _ in ENCODERS:
        for kind in ("zeroshot", "centroid_cv", "logreg_cv"):
            c = f"{tag}_{kind}"
            lo, hi = pct_ci(boot[c])
            print(f"{tag:<10}{kind:<14}{point[c]:>9.4f}   [{lo:.4f}, {hi:.4f}]")
            rows_out.append(dict(encoder=tag, column=kind, kappa=round(point[c], 4),
                                 ci_low=round(lo, 4), ci_high=round(hi, 4)))

    print(f"\n{'column':<14}{'mpnet - MiniLM':>16}{'95% CI':>22}   excludes zero")
    for kind in ("zeroshot", "centroid_cv", "logreg_cv"):
        diff = boot[f"mpnet_{kind}"] - boot[f"MiniLM_{kind}"]
        lo, hi = pct_ci(diff)
        dp = point[f"mpnet_{kind}"] - point[f"MiniLM_{kind}"]
        excludes = lo * hi > 0
        print(f"{kind:<14}{dp:>+16.4f}   [{lo:+.4f}, {hi:+.4f}]   {'yes' if excludes else 'no'}")
        rows_out.append(dict(encoder="mpnet - MiniLM", column=kind, kappa=round(dp, 4),
                             ci_low=round(lo, 4), ci_high=round(hi, 4),
                             excludes_zero=bool(excludes)))

    pd.DataFrame(rows_out).to_csv(OUTPUTS / "encoder_robustness.csv", index=False)
    print(f"\nwrote {OUTPUTS / 'encoder_robustness.csv'}")

    zs = [r for r in rows_out if r["encoder"] == "mpnet - MiniLM" and r["column"] == "zeroshot"][0]
    lr = [r for r in rows_out if r["encoder"] == "mpnet - MiniLM" and r["column"] == "logreg_cv"][0]
    assert zs["excludes_zero"], "the zero-shot drop is the finding and it is no longer significant"
    assert not lr["excludes_zero"], (
        "the supervised column is supposed to be unchanged between encoders; it now differs")


if __name__ == "__main__":
    main()
