# src

The code that produced the labels. This is the only part of the repository that
talks to an external service, and the only part that needs credentials.

If you want to reproduce the paper, you do not need anything in this folder. The
labels these scripts produced are already committed in `data/`, and every table
and figure is built from those. Come here if you want to run the coders yourself,
code a different corpus, or add a model.

## What is in this folder

**`models.py`** — one class per provider, all of them answering the same
question: given the codebook and one participant response, which category is
this? `get_model()` picks the class from a provider name.

| Provider | Class | Used in the paper |
|---|---|---|
| `openai` | `OpenAIModel` | GPT-5, GPT-5-mini, GPT-5-nano |
| `anthropic` | `AnthropicModel` | Claude Opus 4.6, Sonnet 4.6, Haiku 4.5 |
| `vllm` | `VLLMModel` | Gemma-4-26B-A4B, Gemma-4-E4B |
| `typesafe` | `TypeSafeModel` | TypeSafe Jev, single question |
| `typesafe-pred` | `TypeSafePredicateModel` | No (TypeSafe Jev, decomposed questions; run, not reported) |
| `google` | `GoogleModel` | No |
| `ollama` | `OllamaModel` | No |

**`run_coder.py`** — runs one coder over the corpus and writes a CSV. It saves
after every response, so a run that dies can be resumed with `--resume-csv`
without being started again.

**`run_stability.py`** — codes one shared sample of responses three times with
every coder, to measure whether a coder reproduces its own labels. The sample is
drawn from a fixed seed written into the script, so the same responses come back
on any machine, and it is the same sample for all ten coders (the paper reports
nine; the decomposed condition is left out), which is what lets you ask whether the coders fail on the *same* responses rather than merely at
the same rate. Start small:

```bash
python src/run_stability.py --n 6 --runs 2 --coders gpt-5-nano
python src/run_stability.py --dry-run          # print the plan, call nothing
```

The full design is 15,000 calls. It saves after each one and skips work already
recorded, so an interrupted run resumes by being started again.

## Running a coder

```bash
python src/run_coder.py \
  --model_name gpt-5 --model_provider openai --model_version gpt-5 \
  --input-csv data/response-corpus.csv
```

Start with five responses before committing to 4,320:

```bash
python src/run_coder.py ... --num-response-to-code 5
```

Credentials are read from a file named `.env` in the repository root. That file
is listed in `.gitignore` and is not distributed, so you create your own. You
need only the providers you intend to use:

```
OPENAI_API_KEY=         # GPT-5, GPT-5-mini, GPT-5-nano
ANTHROPIC_API_KEY=      # Claude Opus 4.6, Sonnet 4.6, Haiku 4.5
TYPESAFE_API_KEY=       # TypeSafe Jev, both conditions
GOOGLE_API_KEY=         # Gemini; present in models.py, unused in the paper
INFERENCE_HUB_URL=      # your own OpenAI-compatible server, for the Gemma coders
INFERENCE_HUB_KEY=
```

Nothing in `analysis/` reads this file. Reproducing every table and figure in
the paper needs no keys and costs nothing.

## Things worth knowing before you run anything

**The two Gemma coders cannot be reproduced as published, but the models are
named.** They ran on a vLLM host inside our lab, addressed by the aliases
`large` and `small`. Those aliases resolve to published open weights:

| alias | model | in the paper |
|---|---|---|
| `large` | `google/gemma-4-26B-A4B-it` | Gemma-4-26B-A4B |
| `small` | `google/gemma-4-E4B-it` | Gemma-4-E4B |

The serving stack is open too —
[llm-inference-hub](https://github.com/xkiwilabs/llm-inference-hub) — and that
is where the mapping is defined. So you can stand up the same models on your own
hardware and run an equivalent coder. What you cannot do is reproduce these labels exactly: no HuggingFace
revision was pinned at run time, and sampling on different hardware will differ
regardless.

**The Anthropic coders need an old SDK to reproduce exactly.** The published runs
used `anthropic` 0.x and set `temperature=0.0`. Version 1.x removed that
parameter. The code detects this and prints a warning, then runs at the API
default rather than failing, so a modern install works but samples differently.
Pin `anthropic<1.0` if you need the published configuration. We did not record
which 0.x version was used.

**Google and Ollama were never used for anything reported.** Both classes work,
and they are here so that you can substitute Gemini as a provider or serve the
open Gemma weights locally instead of reaching a host you have no access to.
Neither has been exercised since the study. Treat a run through either as a new
configuration, not as a replication.

**The two TypeSafe coders are different from each other.** `typesafe` asks one
question with eight options. `typesafe-pred` asks seven yes/no questions in a
single call and composes the label in Python from the codebook's precedence
rules. The composition function is `compose_label()` in `models.py`, and it is
worth reading before you interpret anything that condition produced.

**Prompt caching is off by default and worth turning on.** Every call sends the
same codebook, about 1,300 of some 1,500 input tokens. `enable_prompt_cache()`
in `models.py` sets a cache breakpoint on it, which removed about 82% of the
input tokens in our own measurements. It is off by default because the published
runs did not use it and a reproduction should send what they sent.

If you are measuring anything about run-to-run variation, do not simply assume
caching is neutral. `run_stability.py` documents how its own design tests that.

**Costs are real.** A full run is 4,320 API calls. GPT-5 takes about 4-5 hours
serially and spends most of its output budget on reasoning tokens you never see.
Check the current pricing before starting one.
