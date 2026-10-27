# Automated-Verbal-Response-Coding

Code, codebook, transcribed responses, and per-response labels for a study
comparing trained human coders, large language models, a non-generative
typed-decision model, and sentence-embedding baselines on the same corpus of
open-ended verbal responses.

Sixty people watched short video clips of someone reaching towards a table and
said aloud what they thought that person meant to do. Four trained humans and
twelve automated coders then sorted all 4,320 of those responses into the same
eight categories, working from the same written codebook. The question the paper
asks is not only whether the automated coders agree with the humans, but which
of them can tell you where they are likely to be wrong.

**Alhasan, A., Diaz Monfort, M. P., & Richardson, M. J.** *Knowing which
responses to check: a policy for automated coding of open-ended verbal
responses.* (working title; in preparation)

---

> **Private and pre-publication.** Becomes public at acceptance. Table and
> figure numbering in [`reproduction.md`](reproduction.md) tracks the current
> manuscript and has changed more than once; the script-to-output pairings are
> the durable part.

---

## Reproducing the paper needs no credentials

Every table and every figure comes from files already committed here. No account
with any model provider is required and it costs nothing to run.

```bash
git clone https://github.com/xkiwilabs/Automated-Verbal-Response-Coding.git
cd Automated-Verbal-Response-Coding
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python analysis/run_all.py
```

Twenty-one steps, a few minutes, most of it the bootstrap resampling the corpus
10,000 times. The first run downloads two sentence-transformer models, about
90 MB and about 420 MB, for the two steps that need them; nothing else reaches
the network. Everything is
rewritten into `outputs/` and `figures/`, so you can delete both directories
first and watch them come back.

If a step fails the run stops there and prints the error rather than carrying on
and leaving you a half-rebuilt set of results with no way to tell which are
stale.

See [`reproduction.md`](reproduction.md) for the mapping from each table and
figure to the script and output file behind it.

## Re-running the coding pass is optional, and needs your own keys

The step above analyses labels that are already published here. Regenerating
those labels — sending all 4,320 responses back through the coders — is a
separate and entirely optional operation. Copy `.env.example` to `.env` and fill
in only the providers you want to re-run; coders whose credentials are absent
are skipped. A full pass is 4,320 API calls per model.

Nothing in `analysis/` reads those credentials. The only scripts that make live
calls are in `src/`.

One exception is worth naming plainly. The two open-weight Gemma coders were
served with vLLM behind a lab-internal host and **cannot be re-run from outside
the lab**. Their per-response labels are published here and every result that
depends on them reproduces from those labels. The model weights are open, so an
equivalent run is possible on your own vLLM deployment, but it will not return
these labels.

## Model availability changes, and this repository will outlive some of it

The main coding runs were carried out in April 2026 for the language models and
on 19 September 2026 for the typed-decision coder, and the repeat runs behind the
stability analysis in September 2026. Both the models and the libraries that
reach them move:

- **The six proprietary coders were called by family identifier, not by a dated
  API snapshot.** A rerun today may reach a different build than the published
  one, and at some point will reach none at all — providers retire and replace
  model versions on their own schedule and without notice. Every individual
  judgment remains auditable here, because the raw response behind each label is
  published; what cannot be promised is regeneration.
- **The two open-weight coders name their models**, `google/gemma-4-26B-A4B-it`
  and `google/gemma-4-E4B-it`, served through our own open stack at
  [llm-inference-hub](https://github.com/xkiwilabs/llm-inference-hub).
  They stay regenerable
  for as long as those weights are distributed, which is the reason for
  including open-weight models in the study at all and the part of the pipeline
  most likely to still run in five years. We did not pin a HuggingFace revision,
  so an exact bit-for-bit rerun is not promised; the model is identified, which
  is more than the proprietary coders can offer.
- **The client libraries move too.** `models.py` was written against an
  `anthropic` SDK release that later removed the `temperature` parameter, so
  code matching the published runs does not run unmodified against a current
  install. It detects this, warns, and runs at the API default rather than
  failing.

The durable artefact here is therefore `outputs/` — the labels, not the means of
regenerating them. Every result in the paper reproduces from those files and
will continue to, whatever any provider does next. Readers who find a coder
unreachable have not lost access to any finding; they have lost the ability to
recreate one input, which is the distinction the paper itself argues for.

## Layout

| Path | Contents |
|---|---|
| `data/` | The 4,320 responses, every coder's labels, and the matrix joining them. Nothing here is computed. |
| `codebook/` | The coding manual, verbatim as supplied to every coder, human and machine. |
| `analysis/` | Everything turning labels into the paper's numbers and figures. No credentials needed. |
| `outputs/` | Computed results as CSV, tables as LaTeX. |
| `figures/` | Generated figures, PNG to read and PDF for the typesetter. |
| `src/` | The code that produced the automated labels. The only part that talks to an external service. |

Each folder has its own README covering what is in it and what will trip you up.
Start with `data/` to understand the study and `analysis/` to check the results.

## If you are checking our work

Some things are easier to find if someone points at them.

- **The four human coders' files and the coding matrix agree row for row.**
  `analysis/check_human_labels.py` checks that before anything else reads the
  matrix.
- **Two columns in the coding matrix are trained on the human labels**, so they
  are not raw data and must be rebuilt whenever those labels change.
  `analysis/rebuild_embedding_coders.py` does that, and checks itself against
  the one embedding column that uses no labels at all.
- **`outputs/environment.txt`** records the exact library versions that produced
  the committed results, written by the pipeline rather than by hand. If it
  disagrees with `requirements.txt`, believe it.
- **`analysis/check_coders_construct.py`** builds every coder without calling
  anything, because a pipeline that reproduces the paper from committed CSVs
  never constructs a coder and so cannot notice when one is unbuildable.

## What is deliberately not here

- **Audio.** The corpus carries transcribed text only. Participants are
  identified by an arbitrary `SubjectID` and no recording is distributed.
- **API keys.** `.env.example` documents which variables exist; the filled-in
  `.env` is never committed.
- **Superseded analyses.** This repository was initialised fresh rather than
  filtered from the working analysis repository, so it carries no history of
  abandoned runs or intermediate states. The published record is the record.

## Licence

Code is MIT ([`LICENSE`](LICENSE)). Data and outputs are CC BY 4.0
([`LICENSE-DATA`](LICENSE-DATA)).

## Citation

See [`CITATION.cff`](CITATION.cff). Please cite the paper rather than this
repository where the claim being cited is a finding rather than an artefact.
