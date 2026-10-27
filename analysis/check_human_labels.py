"""Check the human coders' files against the coding matrix.

Anyone checking our work will open a coder's file in data/human-coding-results/,
compare it to data/combined-coding-matrix.csv, and expect the two to say the
same thing. This script checks that they do: every coder has all 4,320
responses, every label is one of the codebook's eight categories, and each
file's labels equal that coder's column in the matrix row for row. It also
checks that the human ceiling computed from the matrix is the one the paper
reports. Writes nothing.

    python analysis/check_human_labels.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATA, HUMANS, HUMAN_CODING, N_RESPONSES, alpha_nominal,
                    encode, kappa_int, load_matrix)

# The codebook's eight categories, as written in the coders' files.
CATEGORIES = {"Drink", "Pour", "Clear", "Eat", "Object-Action", "Actor-Movement",
              "Multiple", "Other"}
KEY = ["SubjectID", "TrialNumber"]
EXPECT_CEILING = 0.785          # to 3 dp, as reported in the paper


def ceiling(mx):
    """Mean pairwise Cohen's kappa among the four humans, and Krippendorff's alpha."""
    data, cats = encode(mx, HUMANS)
    k = len(cats)
    pairs = [kappa_int(data[:, i], data[:, j], k) for i, j in itertools.combinations(range(4), 2)]
    return float(np.mean(pairs)), float(alpha_nominal(data, k)), pairs


def main():
    mx = load_matrix()
    raw = pd.read_csv(DATA / "combined-coding-matrix.csv")

    print("Checking each human coder's file against the matrix\n")
    for coder in HUMANS:
        f = pd.read_csv(HUMAN_CODING / f"{coder}.csv", keep_default_na=False)
        assert len(f) == N_RESPONSES, f"{coder}: {len(f)} rows, expected {N_RESPONSES}"
        assert not f.duplicated(KEY).any(), f"{coder}: a response appears twice"
        odd = sorted(set(f.Class) - CATEGORIES)
        assert not odd, f"{coder}: labels outside the codebook: {odd}"

        joined = raw[KEY + [coder]].merge(f[KEY + ["Class"]], on=KEY, how="left",
                                          validate="one_to_one")
        assert joined.Class.notna().all(), f"{coder}: responses missing from its file"
        agree = int((joined.Class.str.lower() == joined[coder].astype(str).str.lower()).sum())
        print(f"  {coder}  rows {len(f):>5}   match the matrix {agree:>5}/{len(joined)}")
        assert agree == len(joined), f"{coder}: {len(joined) - agree} rows differ from the matrix"

    c, a, _ = ceiling(mx)
    assert abs(c - EXPECT_CEILING) < 5e-4, c
    print(f"\n  human ceiling from the matrix: kappa {c:.3f}, alpha {a:.3f}")


if __name__ == "__main__":
    main()
