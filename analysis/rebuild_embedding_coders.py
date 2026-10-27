"""Recompute the three embedding baseline columns in the coding matrix.

Two of the three are trained on the human consensus label, so they are not fixed
data: change what the humans collectively said and those columns are stale. That
happened once, when coder 3's remaining 250 labels were recovered and the
consensus moved on 250 responses. Nothing warned about it, because a stale
column is still a column full of plausible labels.

  embed_zeroshot      argmax cosine to a prototype built from the codebook's own
                      include-examples. Uses no human labels at all, so it does
                      NOT depend on the consensus and must come back unchanged.
                      This script asserts that, which is the check that the rest
                      of the recomputation is doing what it claims.
  embed_centroid_cv   nearest centroid, trained on the consensus, 5-fold.
  embed_logreg_cv     logistic regression, the same, and the supervised ceiling
                      the paper compares the language models against.

Ported from cell 12 of the original analysis notebook and kept faithful to it:
MiniLM with normalised embeddings, prototypes averaged over each category's
quoted include-examples, StratifiedKFold(5, shuffle, random_state=0),
out-of-fold predictions, ties dropped from training and predicted from a model
fitted on everything else.

MiniLM on purpose. A stronger encoder makes this worse rather than better: the
rule-based categories are not linearly recoverable from raw semantics, so a
bigger model amplifies prototype bias. Substituting all-mpnet-base-v2, which is
the larger and generally stronger encoder, takes zero-shot kappa against the
humans from .554 [.538, .569] down to .474 [.458, .490] -- a paired drop of
-.080 [-.095, -.064] -- while the supervised column barely moves, .768 to .765,
a difference whose interval includes zero. The prototype is what degrades, not
the embedding.

    python analysis/rebuild_embedding_coders.py          # report only
    python analysis/rebuild_embedding_coders.py --write  # update the matrix

Reports by default and writes only when asked, because it edits a file every
other script treats as data.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestCentroid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CORPUS, HUMANS, MATRIX, ORDER, load_matrix

CODEBOOK = Path(__file__).resolve().parent.parent / "codebook" / "coder_instructions.md"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
COLUMNS = ["embed_zeroshot", "embed_centroid_cv", "embed_logreg_cv"]


def load_class_examples(path):
    """Each category's name plus the include-examples quoted under it.

    The prototype is the average of real example phrasings, not of the
    definition prose. The prose sent everything mentioning juice or a glass to
    `pour`, which predicted it 1,521 times against a true 692; the examples
    bring that to 878 and lift zero-shot kappa from .51 to .56.
    """
    text = Path(path).read_text(encoding="utf-8")
    m = re.search(r"###\s*Category\s+Definitions(.*?)(?=\n###|\Z)", text, re.S | re.I)
    section = m.group(1) if m else text
    quote_re = r"[\"“”‘’']([^\"“”‘’']{2,60}?)[\"“”‘’']"
    out = {}
    for name, body in re.findall(r"\*\s+\*\*([^*]+)\*\*(.*?)(?=\n\*\s+\*\*|\Z)", section, re.S):
        include_only = re.split(r"\*\*Exclude", body)[0]
        quotes = [re.sub(r"\s+", " ", q).strip().strip(",.;")
                  for q in re.findall(quote_re, include_only) if q.strip()]
        out[name.strip().lower()] = [name.strip()] + quotes
    return out


def majority_label(row):
    """The unique modal human label. Ties are NaN and are dropped from training."""
    vc = row.dropna().value_counts()
    if len(vc) == 0:
        return np.nan
    top = vc[vc == vc.max()].index
    return top[0] if len(top) == 1 else np.nan


def main():
    write = "--write" in sys.argv
    from sentence_transformers import SentenceTransformer

    mx = load_matrix()
    corpus = pd.read_csv(CORPUS)[["SubjectID", "TrialNumber", "Transcription"]]
    d = mx[["SubjectID", "TrialNumber"]].merge(corpus, on=["SubjectID", "TrialNumber"], how="left")
    assert len(d) == len(mx) and d.Transcription.notna().all()
    texts = d.Transcription.fillna("").tolist()

    print(f"embedding {len(texts):,} transcriptions with {EMBED_MODEL_NAME} ...")
    model = SentenceTransformer(EMBED_MODEL_NAME)
    X = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    examples = load_class_examples(CODEBOOK)
    missing = [c for c in ORDER if c not in examples]
    assert not missing, f"no include-examples parsed for {missing}"

    def prototype(phrases):
        v = model.encode(phrases, normalize_embeddings=True, show_progress_bar=False).mean(axis=0)
        return v / (np.linalg.norm(v) + 1e-12)

    P = np.vstack([prototype(examples[c]) for c in ORDER])
    new = {"embed_zeroshot": np.array(ORDER)[(X @ P.T).argmax(axis=1)]}

    y = mx[HUMANS].apply(majority_label, axis=1)
    labelled = y.notna().values
    Xl, yl, idx_l = X[labelled], y[labelled].astype(str).values, mx.index[labelled]
    print(f"training items, ties dropped: {labelled.sum():,} of {len(mx):,}")

    def oof(make):
        """Out-of-fold predictions, so no response is predicted by a model trained on it."""
        pred = pd.Series(index=mx.index, dtype="object")
        for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(Xl, yl):
            pred.loc[idx_l[te]] = make().fit(Xl[tr], yl[tr]).predict(Xl[te])
        miss = pred.isna().values
        if miss.any():
            pred.loc[mx.index[miss]] = make().fit(Xl, yl).predict(X[miss])
        return pred.values

    new["embed_centroid_cv"] = oof(NearestCentroid)
    new["embed_logreg_cv"] = oof(lambda: LogisticRegression(max_iter=2000))

    print(f"\n{'column':<20}{'changed':>9}{'of':>8}   depends on the human consensus")
    for col in COLUMNS:
        old = mx[col].astype(str).values
        cur = np.asarray(new[col]).astype(str)
        n_diff = int((old != cur).sum())
        supervised = col != "embed_zeroshot"
        print(f"{col:<20}{n_diff:>9}{len(mx):>8}   {'yes' if supervised else 'no'}")
        if not supervised:
            assert n_diff == 0, (
                f"{col} uses no human labels, so it cannot change with the consensus. "
                f"{n_diff} rows differ, which means this script is not reproducing the "
                "published column and nothing it writes should be trusted.")

    if not write:
        print("\nReport only. Pass --write to update the matrix.")
        return 0

    out = mx.copy()
    for col in COLUMNS:
        out[col] = new[col]
    for col in out.columns:
        if col in COLUMNS:
            continue
        assert out[col].equals(mx[col]), f"{col} changed and should not have"
    out.to_csv(MATRIX, index=False)
    print(f"\nwrote {MATRIX}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
