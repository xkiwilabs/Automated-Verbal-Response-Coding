"""Pull the typed-decision coder's per-response detail out of its raw output.

The coder stores its full answer as JSON in the Raw_Response column, which is
where the pipeline keeps whatever a model actually returned. This turns that into
columns: the probability on the chosen category, the confidence, a column per
category, and the tokens and time each call took.

Reads   data/automated-coding-results/typesafe-jev-choice.csv
Writes  outputs/typesafe_per_response.csv
Feeds   the calibration and triage figures, figures in Results, and the cost and
        latency table (not reported in the paper).

The API returns probabilities rounded to two decimal places, so eight of them sum
to 1.00 in most rows and to 0.99 in a handful. The tolerance below admits that
rounding and still catches a genuinely truncated response.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import AUTOMATED_CODING, N_RESPONSES, ORDER, OUTPUTS

SOURCE = AUTOMATED_CODING / "typesafe-jev-choice.csv"
DEST = OUTPUTS / "typesafe_per_response.csv"
SUM_TOLERANCE = 0.02


def main():
    df = pd.read_csv(SOURCE)
    if len(df) != N_RESPONSES:
        raise SystemExit(f"{SOURCE.name}: {len(df)} rows, expected {N_RESPONSES}")

    rows = []
    for _, r in df.iterrows():
        raw = r["Raw_Response"]
        if not isinstance(raw, str):
            raise SystemExit(f"row {r.SubjectID}/{r.TrialNumber}: no raw response stored")
        rec = json.loads(raw.split("\nAnswer:")[0])
        probs = {k.lower(): float(v) for k, v in (rec.get("probabilities") or {}).items()}
        usage = rec.get("usage") or {}
        out = {
            "SubjectID": r["SubjectID"], "TrialNumber": r["TrialNumber"],
            "Class": r["Class"],
            "p_chosen": probs.get(str(r["Class"]).lower()),
            "confidence": rec.get("confidence"),
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "latency_s": rec.get("latency_s"),
            "model": rec.get("model"),
        }
        out.update({f"p_{c}": probs.get(c) for c in ORDER})
        rows.append(out)

    out = pd.DataFrame(rows)
    missing = [c for c in ORDER if out[f"p_{c}"].isna().all()]
    if missing:
        raise SystemExit(f"no probabilities recorded for: {missing}")
    drift = (out[[f"p_{c}" for c in ORDER]].sum(axis=1) - 1).abs()
    if (drift > SUM_TOLERANCE).any():
        raise SystemExit(f"{int((drift > SUM_TOLERANCE).sum())} rows: probabilities do not sum to 1")

    out.to_csv(DEST, index=False)
    print(f"{len(out)} responses, max probability drift {drift.max():.3f}")
    print(f"mean p_chosen {out.p_chosen.mean():.3f}, mean confidence {out.confidence.mean():.3f}")
    print(f"tokens {out.input_tokens.sum():,} in / {out.output_tokens.sum():,} out")
    print(f"wrote {DEST}")


if __name__ == "__main__":
    main()
