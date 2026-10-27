# analysis

Everything that turns the coded data into the numbers and pictures in the paper.
Nothing here needs an API key and nothing here costs anything, because every
script reads files already in `data/` and `outputs/`. The first run downloads two
sentence-transformer models, about 90 MB and about 420 MB, for the two steps that
need them.

## Reproducing the paper

```bash
pip install -r requirements.txt
python analysis/run_all.py
```

That runs twenty-one steps in order and rebuilds every table and every figure.
It takes a few minutes, most of it the bootstrap in `run_bootstrap.py`, which
resamples the corpus 10,000 times. If a step fails the run stops there and prints the error
instead of carrying on, so you never end up with a half-rebuilt set of
outputs and no way to tell which ones are stale.

## What each script does

The order below is the order `run_all.py` runs them in, because the later ones
read files the earlier ones write.

**`check_coders_construct.py`** — builds every coder in `src/models.py` and
checks nothing more than that it builds. No credentials, no calls, no cost. It
is first because it caught a real one: the codebook had moved, both TypeSafe
coders raised an error the moment anything tried to construct them, and the
pipeline passed anyway for four runs, because reproducing the paper never
constructs a coder.

**`check_human_labels.py`** — checks the four human coders' files in
`data/human-coding-results/` against the coding matrix, before anything reads
it: all 4,320 responses, labels from the codebook only, and each coder's labels
equal to that coder's column in the matrix, row for row. It runs before any
analysis because if the matrix does not say what the coders' files say, nothing
after it is worth computing.

**`expand_typed_responses.py`** — pulls the typed-decision coder's per-response
probabilities out of the JSON it stored, into columns the rest of the analysis
can use.

**`run_embed_logreg_proba.py`** — the supervised embedding classifier used as
the control in the calibration analysis: a classifier trained on the human
labels themselves, which still turns out to be the worst calibrated of the
three. This is the step that downloads a model. Where its output already exists
it compares rather than overwrites, so a different PyTorch build cannot quietly
replace a deposited file that later steps read.

**`run_bootstrap.py`** — pairwise agreement for every coder, the differences
that carry claims in the paper, and per-category recall. Confidence intervals
are percentile bootstrap over 10,000 resamples of responses, with the same
resampled responses used for both sides of every difference so the comparisons
are paired.

**`run_typesafe_bootstrap.py`** — the typed-decision coder's agreement with
each human coder, with the same paired bootstrap, so its differences from the
human ceiling and from the strongest language model are paired comparisons.

**`run_per_category_human.py`** — how much the four human coders agreed, broken
down by category. This is what establishes that the disagreement sits in the
rule-based categories and is not spread evenly across them.

**`run_calibration.py`** — whether a coder's confidence tracks the responses the
humans disagreed about, for three different coders that each report a
probability. Also computes the same correlation within each category separately,
which is the check that separates a real result from the category effect.

**`run_predicate_sweep.py`** — the decomposed condition evaluated across four
composition rules and thirteen thresholds. It costs no API calls, because every
predicate probability was stored when the coder ran. The condition is not
reported in the paper; see `reproduction.md`.

**`run_stability_analysis.py`** — whether each coder reproduces its own labels,
and whether the coders fail on the same responses. Reads the repeat-coding runs
in `outputs/stability_runs.csv`; makes no calls itself. It refuses to report
anything for a coder whose three runs are not all complete, because a partial
run analysed as a whole one gives flip rates for whichever coders happened to
finish.

**`run_predicate_calibration.py`** — where each TypeSafe condition's
run-to-run label changes sit on its own confidence scale. The single-question
row supplies the confidences the paper reports for the typed-decision coder's
label changes. The decomposed half, which explains why that condition's
confidence stops tracking its label changes, is not reported.

**`run_review_fraction.py`** — whether Box 1's route A works. It sets the review
fraction from a simulated 5% or 10% human-coded sample and compares that against
the fraction complete coding gives. The sample recovers roughly the right
fraction; the stopping rule it is paired with is what biases the answer, and the
script reports both rather than only the reassuring half.

**`run_encoder_robustness.py`** — the embedding baseline recomputed with
all-mpnet-base-v2 alongside all-MiniLM-L6-v2. It recomputes MiniLM from scratch
rather than reading the published numbers, and asserts they come back equal,
because that equality is the only thing making the two encoders comparable.
Downloads about 420 MB the first time.

**`make_tables.py`** — writes the LaTeX table fragments. The manuscript `\input`s
one of them, the human agreement table, so no number in that table is
hand-typed. The other two hold the predicate sweep and the cost and latency
measurements, which the paper does not report.

**`make_fig_*.py`** — one script per figure, each named for what it produces.

## One thing that is not rebuilt here

`outputs/stability_runs.csv` is the 15,000 repeat-coding calls that
`run_stability_analysis.py` reads. Producing it costs 15,000 API calls, so it is
committed rather than rebuilt; `src/run_stability.py` is there if you want to
run it yourself.

## If you change something

The scripts assert what they expect and stop when it is wrong, rather than
warning and continuing. A run that reaches the end has checked that the matrix
holds 4,320 responses, that every coder's labels merged, that the probabilities
sum to one, and that the pre-existing columns did not move. Those checks exist
because each of them caught something real at least once.
