"""Re-code one shared sample of responses three times with every coder.

The question is whether a coder reproduces its own labels. That cannot be
answered from the study's main runs, which coded each response once, and the
earlier attempt at it could not be compared across coders: the typed coder got
300 responses stratified by its own confidence, three of the eight language
models got 50 responses twice, and five coders were never tested. A design only
one coder can follow is not a shared design, and six of the eight language
models return no probability to stratify on.

So: one simple random sample of responses, the same responses for every coder,
three runs each, no stratification.

    python src/run_stability.py                    # the full design
    python src/run_stability.py --n 20 --coders gpt-5-nano    # a pilot first

Writes two files. outputs/stability_runs.csv carries one row per coder per run
per response, with the label, timings and token counts. outputs/stability_raw/
carries the full raw response behind every label, so a flip can be read rather
than guessed at; it is gitignored, because 15,000 chain-of-thought traces do not
belong in a repository.

Saves after every call and skips work already recorded, so an interrupted run
resumes by being started again.

WHY THE SAMPLE IS SHARED. The per-coder flip rates are the smaller half of this.
Because every coder sees the same responses, the labels can be asked whether the
SAME responses flip across coders, and whether those are the responses the human
coders disagreed about. If they are, then run-to-run instability is itself an
uncertainty signal, which is the paper's central claim reached from a third
direction. That costs nothing beyond fixing the sample.

ON PROMPT CACHING. Every call sends the same codebook, about 1,300 of roughly
1,500 input tokens, so caching it saves most of the input spend across 15,000
calls. It is on here and off in the published coders, which matters for a
measurement of run-to-run variation: caching is meant to be an inference-layer
optimisation that does not alter sampling, and that is an assumption, not
something this script can prove.

The design checks it anyway, for free. Within each coder, run 1 is a cache miss
and runs 2 and 3 are hits. If caching changed behaviour, run 1 would disagree
with runs 2 and 3 more often than they disagree with each other, and the
analysis reports exactly that split. A clean result there is evidence the
assumption holds for these models; a skewed one would invalidate the run, and is
worth knowing either way.
"""
import argparse
import csv
import hashlib
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import pandas as pd
from dotenv import load_dotenv

load_dotenv(REPO / ".env")
import models

CORPUS = REPO / "data" / "response-corpus.csv"
CODEBOOK = REPO / "codebook" / "coder_instructions.md"
OUT = REPO / "outputs" / "stability_runs.csv"
RAW_DIR = REPO / "outputs" / "stability_raw"

CLASSES = "Drink, Pour, Clear, Eat, Object-Action, Actor-Movement, Multiple, Other"
CLASS_LIST = [c.strip() for c in CLASSES.split(",")]

N_DEFAULT = 500
RUNS = 3
SEED = 20260920          # fixed, so the sample is recoverable from this file alone

# Provider and model id exactly as the published runs used them, from
# data/automated-coding-results/coder-runs.json. The stability of a coder is a
# property of that coder, so a different model id measures something else.
CODERS = [
    ("gpt-5",           "openai",        "gpt-5"),
    ("gpt-5-mini",      "openai",        "gpt-5-mini"),
    ("gpt-5-nano",      "openai",        "gpt-5-nano"),
    ("claude-opus",     "anthropic",     "claude-opus-4-6"),
    ("claude-sonnet",   "anthropic",     "claude-sonnet-4-6"),
    ("claude-haiku",    "anthropic",     "claude-haiku-4-5"),
    ("Gemma-4-26B-MoE", "vllm",          "large"),
    ("Gemma4-EB4",      "vllm",          "small"),
    ("typesafe_jev",            "typesafe",      "jev-latest"),
    ("typesafe_jev_predicates", "typesafe-pred", "jev-latest"),
]

FIELDS = ["coder", "provider", "model_version", "run", "SubjectID", "TrialNumber",
          "Class", "latency_s", "input_tokens", "output_tokens", "cached_tokens",
          "raw_sha1", "error", "timestamp"]


def sample_responses(n):
    """The shared sample. Sorted then seeded, so it does not depend on row order."""
    d = pd.read_csv(CORPUS)[["SubjectID", "TrialNumber", "Transcription"]]
    d = d.sort_values(["SubjectID", "TrialNumber"]).reset_index(drop=True)
    idx = random.Random(SEED).sample(range(len(d)), n)
    return d.iloc[sorted(idx)].reset_index(drop=True)


def load_done():
    """(coder, run, SubjectID, TrialNumber) already recorded, so a restart resumes."""
    if not OUT.exists():
        return set()
    d = pd.read_csv(OUT)
    d = d[d.Class.notna() & (d.Class != "")]
    return {(r.coder, int(r.run), int(r.SubjectID), int(r.TrialNumber))
            for r in d.itertuples()}


def usage_from(model, raw):
    """Token counts, wherever the provider left them.

    The generative coders expose usage on the SDK response, which this wrapper
    stashes on the model object. TypeSafe returns it inside its JSON payload.
    Missing counts are not an error; they are reported as blank.
    """
    u = getattr(model, "_last_usage", None)
    if u:
        return u
    try:
        rec = json.loads(raw.split("\nAnswer:")[0])
        usage = rec.get("usage", {})
        return {"input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"), "cached_tokens": None}
    except Exception:
        return {"input_tokens": None, "output_tokens": None, "cached_tokens": None}


class ModelPool:
    """One model object per worker thread.

    The model records the token counts from its most recent call on itself, so a
    single object shared across a thread pool hands a worker whatever another
    worker set a moment earlier. The labels would survive that, since the raw
    response is a local, but every token count would be attributed to the wrong
    call. A per-thread instance costs one client construction per worker and
    removes the shared state entirely.
    """

    def __init__(self, provider, version, instructions, cache):
        self._args = (provider, version, instructions, cache)
        self._local = threading.local()

    def get(self):
        m = getattr(self._local, "model", None)
        if m is None:
            provider, version, instructions, cache = self._args
            m = models.get_model(provider=provider, model_version=version,
                                 instructions=instructions)
            if cache:
                models.enable_prompt_cache(m)
            self._local.model = m
        return m


def call_one(pool, coder, provider, version, run, row, retries=4):
    """One classification, with backoff. Returns a row dict and the raw text."""
    model = pool.get()
    last = None
    for attempt in range(retries):
        try:
            t0 = time.time()
            raw = model.classify_intent(classes_string=CLASSES,
                                        transcription=str(row.Transcription))
            dt = time.time() - t0
            u = usage_from(model, raw)
            return {
                "coder": coder, "provider": provider, "model_version": version,
                "run": run, "SubjectID": int(row.SubjectID),
                "TrialNumber": int(row.TrialNumber),
                "Class": models.extract_label(raw, CLASS_LIST),
                "latency_s": round(dt, 4),
                "input_tokens": u.get("input_tokens"),
                "output_tokens": u.get("output_tokens"),
                "cached_tokens": u.get("cached_tokens"),
                "raw_sha1": hashlib.sha1(raw.encode("utf-8")).hexdigest(),
                "error": "", "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }, raw
        except Exception as e:                       # noqa: BLE001 - reported, not swallowed
            last = f"{type(e).__name__}: {e}"
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return {"coder": coder, "provider": provider, "model_version": version, "run": run,
            "SubjectID": int(row.SubjectID), "TrialNumber": int(row.TrialNumber),
            "Class": "", "latency_s": None, "input_tokens": None, "output_tokens": None,
            "cached_tokens": None, "raw_sha1": "", "error": last,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}, ""


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=N_DEFAULT, help="responses in the shared sample")
    ap.add_argument("--runs", type=int, default=RUNS)
    ap.add_argument("--coders", nargs="*", help="subset by name; default is all ten")
    ap.add_argument("--workers", type=int, default=6, help="concurrent calls per coder")
    ap.add_argument("--no-cache", action="store_true", help="disable prompt caching")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    args = ap.parse_args()

    instructions = CODEBOOK.read_text(encoding="utf-8")
    sample = sample_responses(args.n)
    coders = [c for c in CODERS if not args.coders or c[0] in args.coders]
    if args.coders:
        unknown = set(args.coders) - {c[0] for c in CODERS}
        if unknown:
            raise SystemExit(f"unknown coder(s): {', '.join(sorted(unknown))}")

    total = len(sample) * args.runs * len(coders)
    print(f"sample {len(sample)} responses, seed {SEED}, {args.runs} runs, "
          f"{len(coders)} coders = {total:,} calls")
    print(f"first five: {[tuple(r) for r in sample[['SubjectID','TrialNumber']].head().values]}")
    print(f"prompt caching: {'off' if args.no_cache else 'on'}")
    if args.dry_run:
        return 0

    done = load_done()
    if done:
        print(f"resuming: {len(done):,} calls already recorded")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not OUT.exists()
    fh = OUT.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    for coder, provider, version in coders:
        pool = ModelPool(provider, version, instructions, not args.no_cache)
        try:
            pool.get()                                # fail here, not 500 times inside the pool
        except Exception as e:                        # noqa: BLE001
            print(f"[SKIP] {coder}: {type(e).__name__}: {e}")
            continue

        for run in range(1, args.runs + 1):
            todo = [r for r in sample.itertuples()
                    if (coder, run, int(r.SubjectID), int(r.TrialNumber)) not in done]
            if not todo:
                print(f"  {coder} run {run}: already complete")
                continue
            t0 = time.time()
            errors = 0
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futures = [ex.submit(call_one, pool, coder, provider, version, run, r)
                           for r in todo]
                for i, fut in enumerate(futures, 1):
                    rec, raw = fut.result()
                    writer.writerow(rec)
                    fh.flush()
                    if raw:
                        (RAW_DIR / f"{rec['raw_sha1']}.txt").write_text(raw, encoding="utf-8")
                    if rec["error"]:
                        errors += 1
                    if i % 100 == 0 or i == len(todo):
                        print(f"  {coder} run {run}: {i}/{len(todo)}  "
                              f"{time.time() - t0:.0f}s  errors {errors}", flush=True)
            print(f"  {coder} run {run}: done in {time.time() - t0:.0f}s, {errors} errors")

    fh.close()
    print(f"\nwrote {OUT}")
    print("next: python analysis/run_stability_analysis.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
