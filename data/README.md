# data

Everything the coders read, everything they produced, and the single table that
joins the two. Nothing here is computed by the analysis scripts. These files are
inputs, and they do not change when the analysis does.

## What is in this folder

**`response-corpus.csv`** — the 4,320 verbal responses that were coded. Sixty
participants each watched 72 short video clips and said aloud what they thought
the person in the clip intended to do. One row per response.

Columns you are likely to want:

| Column | What it holds |
|---|---|
| `SubjectID`, `TrialNumber` | Together these identify a response. Every other file keys on this pair. |
| `Transcription` | What the participant said, transcribed and manually corrected. |
| `TimeCondition` | How early the clip was stopped. Three levels, 1,440 responses each. |
| `RoomCondition` | Kitchen or Wall. 2,160 responses each. |
| `VideoName`, `VideoStopTime`, `Actor`, `Intention`, `Context`, `Item` | Properties of the clip shown. |

**`human-coding-results/`** — one CSV per human coder, `human001.csv` to
`human004.csv`, each holding all 4,320 responses:

- `SubjectID`, `TrialNumber` — the response, as in the corpus.
- `Class` — the category that coder assigned, spelled as in the codebook.

`human003.csv` has one more column, `CoderNote`, holding seven queries that coder
wrote beside their labels, such as "or multiple?" and "clear or pour". It is
empty on every other row.

The coders are identified only as `human001` to `human004`. The paper's Methods
describes who they were and how they coded.

You do not need to open any of these to reproduce anything. Every label they
hold is already in `combined-coding-matrix.csv`, which is what the analysis
reads, and `analysis/check_human_labels.py` checks that the two agree row for
row.

**`automated-coding-results/`** — one file per automated coder, ten in total,
named for the model that produced it. One of them, `typesafe-jev-predicates.csv`,
is the decomposed condition, which the paper does not report; see
`reproduction.md`. Each has the corpus columns plus two more:

- `Class` — the category assigned, after parsing.
- `Raw_Response` — whatever the model actually returned, kept so that any label
  can be audited back to its source.

What `Raw_Response` contains differs by coder, and the difference matters. The
eight language models were prompted to reason step by step, so their raw output
is a chain of reasoning ending in an answer line. The two TypeSafe files instead
hold a JSON record with the probability the model assigned to every category,
its confidence, the tokens used and the time taken.

`automated-coding-results/coder-runs.json` records when each run happened, which model version was used,
and the original filename it was written under. The files here are renamed to
the model designations used in the paper; that record is how you get back to the
run log.

**`combined-coding-matrix.csv`** — one row per response, one column per coder,
and the file that every analysis script reads. Build nothing from the individual
coder files unless you are reproducing this table itself.

## Two things that will trip you up

**The Gemma columns are named oddly.** In the matrix they appear as
`Gemma-4-26B-MoE` and `Gemma4-EB4`. These are the aliases from our run logs, and
the second is a transposition of E4B that was never corrected. They map to
`Gemma-4-26B-A4B` and `Gemma-4-E4B` in the paper. The aliases were kept here on
purpose, so that a deposited file still ties back to the raw logs. The mapping
lives in `analysis/common.py` under `PUBLISHED`. The underlying open weights are
`google/gemma-4-26B-A4B-it` and `google/gemma-4-E4B-it`; see `src/README.md`.

**Ties are blank, not a category.** Where two labels tie for the most votes (a
2-2 split) or all four coders gave different labels, the human consensus is
missing rather than guessed. That happens for 334 responses, 7.7% of the
corpus. Analyses that need a consensus
label drop those rows; analyses of disagreement use them directly.

## Can I re-run the coders and get these files back?

Mostly. The two Gemma files cannot be regenerated outside our lab, because they
were served on an internal host. The weights are open, so an equivalent run on
your own server is possible, but it will not reproduce these labels exactly. See
`src/README.md`.

You do not need to re-run anything to reproduce the paper. Every table and
figure comes from the files already in this folder and in `outputs/`.
