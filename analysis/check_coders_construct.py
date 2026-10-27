"""Every coder in models.py can still be built. No credentials, no calls.

This exists because of a bug it would have caught immediately. models.py looked
for the codebook under a name and a directory from an earlier layout, so both
TypeSafe coders raised FileNotFoundError the moment anything tried to construct
them. The other five providers were unaffected. It survived four full passes of
run_all.py, because run_all.py reproduces the paper from committed CSVs and
therefore never imports models.py at all: an acceptance test that never builds a
coder cannot notice that a coder cannot be built.

So this builds all seven providers and checks only that construction succeeds
and that the codebook resolves and parses. It makes no API call and needs no
real key: the provider SDKs accept a placeholder at construction time, and a
placeholder is what they get. Nothing here can cost money.

What it does NOT check is whether a coder returns sensible labels, which needs
credentials and a budget. For that, run a handful of responses by hand:

    python src/run_coder.py --model_provider openai --model_version gpt-5-nano \\
        --model_name smoke --num-response-to-code 5
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

# Placeholders, set before models is imported so _require_env is satisfied.
# These are not credentials and cannot authenticate anything.
for _var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY",
             "INFERENCE_HUB_KEY", "TYPESAFE_API_KEY"):
    os.environ.setdefault(_var, "not-a-real-key-construction-check-only")
os.environ.setdefault("INFERENCE_HUB_URL", "http://localhost:0/v1")

import models                                                    # noqa: E402

# Every provider get_model() knows about, with a model id of the right shape.
PROVIDERS = [
    ("openai", "gpt-5-nano"),
    ("anthropic", "claude-haiku-4-5"),
    ("google", "gemini-2.5-flash"),
    ("vllm", "small"),
    ("ollama", "gemma3"),
    ("typesafe", "jev-latest"),
    ("typesafe-pred", "jev-latest"),
]


def main():
    codebook = REPO / "codebook" / "coder_instructions.md"
    assert codebook.exists(), f"codebook missing at {codebook}"
    assert models.CODEBOOK_PATH == str(codebook), (
        f"models.CODEBOOK_PATH is {models.CODEBOOK_PATH}, expected {codebook}")
    instructions = codebook.read_text(encoding="utf-8")

    # The TypeSafe coders parse the codebook rather than sending it as one
    # string, so a codebook that resolves but does not parse breaks only them.
    preamble, categories = models.parse_codebook()
    assert len(categories) == 8, f"parsed {len(categories)} categories, expected 8"
    assert preamble.strip(), "codebook preamble parsed as empty"
    detail = models.parse_codebook_detail()
    assert len(detail) == 8, f"parsed detail for {len(detail)} categories, expected 8"
    print(f"codebook resolves and parses: {len(categories)} categories")

    failures, skipped = [], []
    for provider, version in PROVIDERS:
        try:
            m = models.get_model(provider=provider, model_version=version,
                                 instructions=instructions)
            assert isinstance(m, models.LLMModel)
            assert m.cache_prompt is False, (
                f"{provider} constructs with prompt caching already on; the "
                "published runs did not use it")
            models.enable_prompt_cache(m)
            assert m.cache_prompt is True
            m.cache_prompt = False
            print(f"  {provider:<16} builds")
        except Exception as e:                                   # noqa: BLE001
            # An uninstalled optional backend is not a defect. Google and Ollama
            # were never used for anything reported, their SDKs are not in
            # requirements.txt, and both raise a message that says so. Anything
            # else means a coder that should work does not.
            if isinstance(e, RuntimeError) and "pip install" in str(e):
                print(f"  {provider:<16} not installed (optional): {e}")
                skipped.append(provider)
                continue
            failures.append(f"{provider}: {type(e).__name__}: {e}")
            print(f"  {provider:<16} FAILED  {type(e).__name__}: {e}")

    # extract_label is the other thing every coder depends on and nothing else
    # exercises offline. Its fallback chain is what lets visible-reasoning
    # models work, so a change to it is a change to every label in data/.
    classes = [c.strip() for c in
               "Drink, Pour, Clear, Eat, Object-Action, Actor-Movement, Multiple, Other".split(",")]
    cases = [
        ("Drink", "Drink"),
        ("Answer: Object-Action", "Object-Action"),
        ("...so this is not a drink. Answer: Multiple", "Multiple"),
        ("The person reaches, then pours. Answer: Pour", "Pour"),
        ("nothing resembling a category here", "Unparseable"),
    ]
    for raw, want in cases:
        got = models.extract_label(raw, classes)
        assert got == want, f"extract_label({raw!r}) gave {got!r}, expected {want!r}"
    print(f"extract_label: {len(cases)} cases pass")

    if failures:
        print(f"\n{len(failures)} provider(s) cannot be constructed:")
        for f in failures:
            print(f"  {f}")
        return 1
    built = len(PROVIDERS) - len(skipped)
    print(f"\nall {built} installed providers construct"
          + (f"; {len(skipped)} optional backend(s) not installed: "
             f"{', '.join(skipped)}" if skipped else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
