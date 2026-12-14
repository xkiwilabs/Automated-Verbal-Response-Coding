"""Rebuild outputs/embed_logreg_proba.csv, the control in the calibration analysis.

The supervised embedding classifier is the only coder besides TypeSafe and the
Gemma log probabilities that emits a probability per response, so it is the fair
test of whether calibration against human disagreement belongs to a model built
for it or to any probabilistic classifier. It is trained on the human labels
themselves and is still the worst calibrated of the three, which is the point.

Part of run_all.py. The first run downloads the MiniLM weights, about 90 MB;
after that it is a couple of minutes on CPU.

The settings are fixed to what the published run used: normalised MiniLM
embeddings of Transcription, LogisticRegression(max_iter=2000),
StratifiedKFold(5, shuffle, random_state=0), trained on the human consensus with
ties dropped.

Two guards, because this script writes a file the rest of the analysis treats as
an input. It checks the labels it reproduces against the embed_logreg_cv column
already in the matrix and refuses to go on if they have drifted apart, since a
probability is only worth having if it belongs to the classifier in the paper.
And where the output already exists it compares rather than overwrites, so a
different PyTorch build cannot silently rewrite a deposited file underneath a
result computed from it. Pass --force to overwrite deliberately.

    python analysis/run_embed_logreg_proba.py
    python analysis/run_embed_logreg_proba.py --force
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HUMANS, MATRIX, ORDER, OUTPUTS, load_corpus, load_matrix

OUT = OUTPUTS
mx = load_matrix()
resp = load_corpus()[["SubjectID", "TrialNumber", "Transcription"]]
m = mx.merge(resp, on=["SubjectID", "TrialNumber"], how="left")
assert len(m) == len(mx) and m.Transcription.notna().all()

def majority_label(row):
    vc = row.dropna().value_counts()
    if len(vc) == 0:
        return np.nan
    top = vc[vc == vc.max()].index
    return top[0] if len(top) == 1 else np.nan      # ties dropped from training

print("embedding 4,320 transcriptions with all-MiniLM-L6-v2 ...")
X = SentenceTransformer("all-MiniLM-L6-v2").encode(
    m["Transcription"].fillna("").tolist(), normalize_embeddings=True, show_progress_bar=False)

y = m[HUMANS].apply(majority_label, axis=1)
lab = y.notna().values
Xl, yl, idx_l = X[lab], y[lab].astype(str).values, m.index[lab]
print(f"training items (ties dropped): {lab.sum()}")

classes = sorted(set(yl))
proba = pd.DataFrame(index=m.index, columns=classes, dtype=float)
for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(Xl, yl):
    est = LogisticRegression(max_iter=2000).fit(Xl[tr], yl[tr])
    proba.loc[idx_l[te], est.classes_] = est.predict_proba(Xl[te])
miss = proba.isna().all(axis=1).values
if miss.any():
    est = LogisticRegression(max_iter=2000).fit(Xl, yl)
    proba.loc[m.index[miss], est.classes_] = est.predict_proba(X[miss])

pred = proba.idxmax(axis=1)

# Fidelity check against the column already in the matrix.
agree = (pred.values == mx["embed_logreg_cv"].values).mean()
print(f"reproduced labels match matrix embed_logreg_cv: {agree*100:.1f}%")
# 99%, not 97%. The loose threshold was set to tolerate platform noise, and it
# does, but it also passed silently at 98.4% when the matrix column was stale:
# the human consensus had moved and embed_logreg_cv had been trained on the old
# one. Platform noise here is nought point nought percent; a stale column is
# one to two. Anything below 99% means the column needs rebuilding, with
# analysis/rebuild_embedding_coders.py, not that these probabilities are
# slightly off.
if agree < 0.99:
    raise SystemExit(
        f"reproduced labels match the matrix column only {agree*100:.1f}% of the time. "
        "That usually means embed_logreg_cv was trained on a different human consensus "
        "than the matrix now holds. Run analysis/rebuild_embedding_coders.py --write.")

out = pd.DataFrame({
    "SubjectID": m.SubjectID, "TrialNumber": m.TrialNumber,
    "logreg_class": pred.values,
    "logreg_p_chosen": proba.max(axis=1).values,
})
for c in ORDER:
    out[f"lp_{c}"] = proba[c].values if c in proba.columns else np.nan
dest = OUT / "embed_logreg_proba.csv"
stamp = dest.with_suffix(".source.txt")
force = "--force" in sys.argv

# Which matrix the committed file was built from. Without this the comparison
# below cannot tell "the coding matrix legitimately changed, so rebuild" from
# "the matrix is the same but this machine computes something different, so
# stop". Those need opposite answers and both look like a numeric difference.
import hashlib
matrix_sha = hashlib.sha1(MATRIX.read_bytes()).hexdigest()
prev_sha = stamp.read_text().strip() if stamp.exists() else None
if dest.exists() and prev_sha and prev_sha != matrix_sha:
    print("the coding matrix has changed since this file was built; rebuilding.")
    force = True

if dest.exists() and not force:
    prev = pd.read_csv(dest)
    cols = [c for c in out.columns if c.startswith(("lp_", "logreg_p"))]
    if list(prev.columns) == list(out.columns) and len(prev) == len(out):
        same_lab = bool((prev.logreg_class.values == out.logreg_class.values).all())
        drift = float(np.nanmax(np.abs(prev[cols].to_numpy(float) - out[cols].to_numpy(float))))
        print(f"{dest.name} already exists; comparing rather than overwriting.")
        print(f"  labels identical: {same_lab}   largest probability difference: {drift:.2e}")
        if same_lab and drift < 1e-9:
            print("  reproduced exactly. Nothing written; pass --force to overwrite anyway.")
            raise SystemExit(0)
        print("  DIFFERS, although the coding matrix it was built from has not changed.\n"
              "  That points at this machine rather than at the data: a different PyTorch\n"
              "  or sentence-transformers build. The committed file is what the paper\n"
              "  used and has been left alone, so every later step still reads the\n"
              "  published probabilities. Pass --force to replace it anyway.")
        raise SystemExit(0)
    print(f"{dest.name} exists but has a different shape; overwriting.")
out.to_csv(dest, index=False)
stamp.write_text(matrix_sha + "\n")
print(f"mean p_chosen {out.logreg_p_chosen.mean():.4f}  median {out.logreg_p_chosen.median():.4f}  "
      f">.99 {(out.logreg_p_chosen>0.99).mean()*100:.1f}%")
print(f"wrote {dest}")
