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

**Alhasan, A., Diaz Monfort, M. P., Varlet, M., & Richardson, M. J.** *Accuracy
is not enough: AI coding of open-ended responses needs confidence to direct
human review.* (under review)

## Main results

The four human coders agreed with one another at a mean Cohen's κ of .78, and
the paper treats that as the reliability ceiling. All eight language models and
the typed-decision coder reached or exceeded it, with κ from .78 to .84. The
embedding classifier trained on the human labels came within .02 of the ceiling,
while the zero-shot and nearest-centroid embedding coders reached only .55. The
embedding coders fell furthest behind on the categories the codebook defines by
the structure of a response rather than by its wording.

![Pairwise agreement between all coders, and each automated coder's mean agreement with the four human coders](figures/fig2_agreement.png)

*Fig. 2. (a) Pairwise κ between all 16 coders. (b) Each automated coder's mean κ
with the four human coders, against the human ceiling (.78) and the agreement
among the language models (.86).*

Six of the eight language models return no probability with their labels, so
they cannot indicate which of their labels a human should check. The
typed-decision coder's confidence was lowest where the four humans disagreed. It
fell from .95 on responses all four labelled the same to .59 on responses all
four labelled differently. Ranking the responses by that confidence and sending
the least-confident 20% to a human reviewer caught 78.8% of the coder's errors,
and raised its agreement with the human consensus on the remaining responses from
91.9% to 98.0%. Gemma-4-26B-A4B's probabilities, 93.8% of which lay above .99,
caught 69.0% of its errors at the same review fraction.

![Errors caught and agreement on the unreviewed responses as more responses are sent to a human reviewer](figures/fig6_triage.png)

*Fig. 6. Errors caught (top) and agreement on the unreviewed responses (bottom)
as the share sent to a human reviewer grows, least confident first, for the
typed-decision coder and Gemma-4-26B-A4B.*

### Box 1. Recommended policy for automated coding of open-ended responses

The procedure the paper derives from these results, reproduced from its Box 1.

```mermaid
flowchart LR
    cb["<b>Codebook</b><br/>written for humans"] --> auto["<b>Automated</b><br/><b>coding</b>"] --> lr["<b>Label</b><br/><b>and rank</b>"]
    lr -->|"A: route A not yet run on this scheme"| a1["<b>Human coding</b><br/>5–10% random"] --> a2["<b>Set f</b>, code<br/>hardest f"] --> rep["<b>Report</b>"]
    lr -->|"B: route A already run on this scheme"| b1["<b>Flag</b><br/>the disputed"] --> b2["<b>Sensitivity</b><br/>with and without"] --> rep
    classDef automated fill:#e3ecf7,stroke:#1f4e8c,color:#111
    classDef human fill:#fbeadb,stroke:#c8641e,color:#111
    class auto,lr,b1,b2 automated
    class a1,a2 human
```

**1. Codebook.** Develop the coding scheme for human coders, as for a study
coded entirely by hand. Do not write it for a model.

**2. Automated coding.** Give every automated coder that codebook verbatim and
zero-shot. Run three or more automated coders over the whole corpus. Run each
coder at least twice. Include at least one coder that returns a probability with
its label. Prefer open-weight models pinned to an exact checkpoint.

**3. Label and rank.** Take the modal label across coders as the label of
record. Score every response on three indicators: disagreement between coders,
label changes across repeat runs, and the reported probability. Discard any
probability packed so close to 1 that no threshold can be placed on it. Rank the
corpus hardest first on these indicators. Only a ranking on the reported
probability was tested here (Fig. 6), so report how the indicators were combined.

**4. Take route A or route B.** Take route A unless route A has already been run
on this scheme. Route B is available only where it has: where the same codebook
has been through route A on a comparable corpus, in published peer-reviewed work
that reported per-category human agreement and the automated coders' agreement
with it. Agreement among the automated coders does not substitute for it, since
they agree with one another more than they agree with human coders.

- **A1. Human coding, random sample.** Have two or more humans independently
  code a random sample of 5 to 10% of the corpus from the same codebook.
- **A2. Set *f* and code the hardest *f*.** From the sample, estimate how often
  the automated label differs from the human one at each position in the
  ranking. Find the smallest fraction whose estimated residual falls within the
  study's tolerance, then add .05 to it. That sum is *f*. Where *f* exceeds the
  human effort available, set it to what the budget allows and report the
  residual left at that value. Have two or more humans independently code the
  hardest *f*, resolve their disagreements by discussion or by a further coder,
  and take the resolved human label wherever it differs from the automated one.
- **B1. Flag the disputed.** Flag every response on which the coders did not
  agree, or on which any coder changed label between runs. Do not resolve them,
  and keep them in the main analysis.
- **B2. Sensitivity.** Repeat the study's main analysis twice, once on the full
  corpus and once with the flagged responses excluded. Where the two disagree,
  the result rests on responses no coder could settle, and the scheme needs
  route A.

**5. Report.** Give the number of automated coders and runs, and their agreement
with one another as κ and as a multi-coder α. Log the prompts, the exact model
versions and the decoding settings, and, on route A, retain the human-coded
sample. On route A, give the sample size, *f*, what human coding changed in
each, the residual rate with its upper bound, and the agreement between the
human coders. On route B, give the flagged
proportion overall and per category, both versions of the main analysis, and a
statement that no human standard was measured here and that the agreement
reported is reliability among automated coders, not accuracy.

## Reproducing the paper needs no credentials

Every table and every figure comes from files already committed here. No account
with any model provider is required and it costs nothing to run. You need Python
3.12 or later, because the pinned libraries do not install on older versions.
The committed results were produced with Python 3.13 on macOS (Apple silicon).

```bash
git clone https://github.com/xkiwilabs/Automated-Verbal-Response-Coding.git
cd Automated-Verbal-Response-Coding
python3.13 -m venv .venv && source .venv/bin/activate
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
- **Superseded analyses.** The repository holds the analyses behind the paper,
  and the few kept beside them that the paper does not report, which
  `reproduction.md` lists. Abandoned runs and intermediate states are not here.

## Licence

Code is MIT ([`LICENSE`](LICENSE)). The codebook, data and outputs are CC BY 4.0
([`LICENSE-DATA`](LICENSE-DATA)).

## Citation

See [`CITATION.cff`](CITATION.cff). Please cite the paper rather than this
repository where the claim being cited is a finding rather than an artefact.
