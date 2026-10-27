# Reproduction map

Which script and which output file produce each number, table and figure in the
paper.

> **Figure and table numbers track the current manuscript and have changed more
> than once during drafting.** The script-to-output pairings are the durable
> part. If a number below disagrees with the manuscript, trust the filename.

Everything here runs from committed files alone: no credentials, no provider
account, no cost. `python analysis/run_all.py` runs all twenty-one steps in
order and stops at the first failure rather than leaving a half-rebuilt set of
results. Two steps download a sentence-transformer model on first run (about
90 MB and about 420 MB); nothing else reaches the network.

## Figures

| Paper element | Produced by | Reads |
|---|---|---|
| Fig. 1 — study design | drawn inline in the manuscript (TikZ) | — |
| Fig. 2 — agreement structure across all 16 coders | `analysis/make_fig_agreement.py` | `combined-coding-matrix.csv` |
| Fig. 3 — per-category recall | `analysis/make_fig_recall.py` | `combined-coding-matrix.csv` |
| Fig. 4 — recall against each human separately (radar) | `analysis/make_fig_radar.py` | `combined-coding-matrix.csv` |
| Fig. 5 — confidence against human disagreement | `analysis/make_fig_calibration.py` | `calibration_by_agreement_level.csv`, `calibration_vs_human_disagreement.csv` |
| Fig. 6 — confidence-guided review | `analysis/make_fig_triage.py` | `combined-coding-matrix.csv`, `typesafe_per_response.csv`, `gemma_logprobs.csv` |
| Fig. 7 — disagreement by condition, and the time-point check | `analysis/make_fig_condition.py` | `combined-coding-matrix.csv`, `response-corpus.csv`, `typesafe_per_response.csv` |
| Fig. S1 — the behavioural task | reproduced from the parent study; not generated here | — |
| Fig. S2 — label changes across runs, against human agreement | `analysis/make_fig_clustering.py` | `stability_runs.csv`, `combined-coding-matrix.csv` |

Figure 7 is the one figure authored at its final printed size. Include it with
no width argument; see `figures/README.md` for why.

## Tables

| Paper element | Produced by | Reads |
|---|---|---|
| Table 1 — coders | static table in the manuscript | — |
| Table 2 — human agreement by category (LaTeX fragment) | `analysis/make_tables.py` | `per_category_human_agreement.csv` |
| Table 3 — agreement summary, κ against the four humans | `analysis/run_bootstrap.py` | `kappa_with_ci.csv`, `differences_with_ci.csv` |
| Table 4 — per-category recall against human consensus | `analysis/run_bootstrap.py` | `recall_with_ci.csv` |

Table 2 is the only fragment the manuscript `\input`s from `outputs/tables/`, so
no number in it is hand-typed. Tables 3 and 4 are typed into the manuscript from
the CSVs named beside them. `make_tables.py` also writes two fragments the paper
does not use; see below.

## Reported numbers that are not in a table or a figure

| Result | Produced by | Writes |
|---|---|---|
| Exclusions and denominators | `analysis/run_bootstrap.py` | `kappa_with_ci.csv` |
| Typed coder vs the humans, paired CIs | `analysis/run_typesafe_bootstrap.py` | `typesafe_kappa_with_ci.csv` |
| Per-category agreement among the humans | `analysis/run_per_category_human.py` | `per_category_human_agreement.csv` |
| Human tie rate by time condition | `analysis/run_per_category_human.py` | `human_ties_by_condition.csv` |
| Condition tests (χ², Cramér's *V*, one-sided 95% upper bound on *V*) | `analysis/make_fig_condition.py` | `condition_tests.csv` |
| Triage curves, every review fraction, with the share of human ties reviewed (typed-decision coder; open-weight model) | `analysis/make_fig_triage.py` | `triage_curve.csv`, `triage_curve_gemma.csv` |
| Run-to-run stability, per coder and per response | `analysis/run_stability_analysis.py` | `stability_by_coder.csv`, `stability_by_response.csv` |
| The typed-decision coder's label changes against its own confidence (single-question row) | `analysis/run_predicate_calibration.py` | `predicate_calibration.csv` |
| Box 1 route A — can a sample set the review fraction | `analysis/run_review_fraction.py` | `review_fraction_simulation.csv` |
| Encoder robustness, MiniLM vs mpnet | `analysis/run_encoder_robustness.py` | `encoder_robustness.csv` |
| Calibration statistics (ρ, AUC, dynamic range) for the three signals | `analysis/run_calibration.py` | `calibration_vs_human_disagreement.csv`, `calibration_by_agreement_level.csv` |
| Supervised embedding probabilities | `analysis/run_embed_logreg_proba.py` | `embed_logreg_proba.csv` |


## Analyses kept but not reported in the paper

The decomposed-predicate condition (TypeSafe Jev given the codebook as seven
yes/no questions, column `typesafe_jev_predicates`) was dropped from the paper.
Its run log, the predicate sweep (`predicate_sweep.csv` and the fragment
`outputs/tables/table_predicate_sweep.tex`) and the decomposed half of
`run_predicate_calibration.py` stay here so the condition can still be
inspected. `common.NOT_REPORTED` names the column, and the agreement figure, the
stability analysis and the clustering figure leave it out, so the run-to-run
numbers are over the nine reported automated coders.

Cost and latency are not reported in the paper either. The measurements
(`outputs/cost_latency_sample*.csv`) and the table `make_tables.py` builds from
them (`outputs/tables/table_cost_latency.tex`) stay here as a record.

## Checks rather than results

These produce no file. They run first in the pipeline and stop it if the data
has moved underneath the analysis.

| Check | What it would catch |
|---|---|
| `analysis/check_coders_construct.py` | a coder in `models.py` that no longer builds, which a pipeline reproducing the paper from committed CSVs never constructs and so never notices |
| `analysis/check_human_labels.py` | the coding matrix drifting from the human coders' files in `data/human-coding-results/` |

`analysis/rebuild_embedding_coders.py` is deliberately **not** in the pipeline:
it rewrites two columns of the coding matrix, which every other script treats as
data. It reports by default and writes only with `--write`. Run it if the human
labels ever change, because those two columns are trained on them.

## Inputs that are committed rather than computed

- `outputs/stability_runs.csv` — the 15,000 repeat-coding calls behind the
  stability and clustering results. Regenerating it costs 15,000 API calls;
  `src/run_stability.py` does it if you want to.
- `outputs/gemma_logprobs.csv` — Gemma-4-26B-A4B's probability for each
  category, read from its log probabilities in a bare-label run on our
  lab-internal host. `run_calibration.py` and `make_fig_triage.py` read it.
- `outputs/cost_latency_sample*.csv` — measured on a sample during the coding
  runs, not computed from anything here, and not reported in the paper.
- `data/automated-coding-results/*.csv` — every coder's per-response labels, and
  the raw response behind each one.

## Regenerating the labels themselves

Optional, and needed for nothing above. `src/run_coder.py` drives the coders
in `src/models.py` over the corpus; credentials as documented in the repository
README. The two open-weight Gemma coders were served on a lab-internal vLLM host
and cannot be re-run as published.
