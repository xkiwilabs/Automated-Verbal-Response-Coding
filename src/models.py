import inspect
import os
import re
import subprocess
import json
import pathlib
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import List

# Neither of these is needed to reproduce the paper, and requirements.txt does
# not install them, so importing this module must not depend on them. Every
# other provider SDK here is already imported lazily inside the class that uses
# it; these two were the exceptions, and they broke a fresh install at the first
# step of run_all.py, which imports this module only to check that the coders
# can still be built.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:                    # no local config support; the environment still works
    def load_dotenv(*_a, **_k):
        return False


def _openai_client(**kwargs):
    """The OpenAI SDK, imported when a coder that needs it is constructed.

    Used by both OpenAIModel and VLLMModel, since a vLLM server speaks the same
    protocol. Raises with an instruction rather than an ImportError traceback,
    which is what every other provider in this module already does.
    """
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError(
            "This coder needs the OpenAI client library, which this project does "
            "not install because reproducing the paper does not require it: "
            "pip install openai"
        ) from e
    return OpenAI(**kwargs)

# CoT is always enabled. For hidden-reasoning API models (gpt-5, o-series,
# Opus with extended thinking) the reasoning happens in a private channel and
# we just see the final answer. For visible-reasoning models (Gemma, Qwen,
# DeepSeek-R1 on vLLM) the reasoning trace arrives in the token stream and we
# parse the final label out of it. Either way, Class is extracted from the raw
# response the same way.
MAX_TOKENS = 2000


def _require_env(var: str) -> str:
    val = os.environ.get(var)
    if not val:
        raise RuntimeError(
            f"Environment variable {var} is not set. Add it to your .env file."
        )
    return val


def _user_prompt(classes_string: str, transcription: str) -> str:
    return (
        f'Participant response to code: "{transcription}"\n'
        f'Allowed categories: {classes_string}\n\n'
        "Think step-by-step. Consider which category best matches the response "
        "based on the coding manual's include/exclude criteria.\n"
        "On the final line of your response, write exactly:\n"
        "Answer: <one of the allowed categories>"
    )


def _is_openai_reasoning_model(name: str) -> bool:
    # OpenAI reasoning models (o1/o3/o4, gpt-5 family) require
    # `max_completion_tokens` and reject non-default `temperature`.
    # Their internal reasoning tokens also count against the output budget.
    n = name.lower()
    return n.startswith(("o1", "o3", "o4", "gpt-5"))


def extract_label(raw: str, classes: List[str]) -> str:
    """Extract the best-matching class label from a model's raw response.

    Strategy:
      1. Exact match (stripped) to a class name.
      2. 'Answer: X' / 'Category: X' / 'Classification: X' pattern.
      3. Last whole-word mention of any class (CoT often enumerates then concludes).
      4. 'Unparseable' if nothing matches.
    """
    if raw is None:
        return "Unparseable"
    text = raw.strip().strip("*").strip('"').strip("'").strip(".")

    for c in classes:
        if text.lower() == c.lower():
            return c

    m = re.search(
        r"(?im)^\s*(?:answer|category|classification|label|final answer)\s*[:=]\s*\**\s*([A-Za-z\-]+)",
        raw,
    )
    if m:
        candidate = m.group(1).strip()
        for c in classes:
            if candidate.lower() == c.lower():
                return c

    last_pos = -1
    last_class = None
    for c in classes:
        for match in re.finditer(rf"\b{re.escape(c)}\b", raw, re.IGNORECASE):
            if match.start() > last_pos:
                last_pos = match.start()
                last_class = c
    if last_class:
        return last_class

    return "Unparseable"


def _openai_usage(resp):
    """Token counts from an OpenAI-shaped response, cached prefix included.

    OpenAI caches long identical prefixes automatically rather than on request,
    so there is nothing to switch on; this only reports what it did.
    """
    u = getattr(resp, "usage", None)
    if not u:
        return None
    details = getattr(u, "prompt_tokens_details", None)
    return {
        "input_tokens": getattr(u, "prompt_tokens", None),
        "output_tokens": getattr(u, "completion_tokens", None),
        "cached_tokens": getattr(details, "cached_tokens", None) if details else None,
    }


class LLMModel(ABC):
    def __init__(self, instructions: str, rate_limit_delay: float = 1.0):
        self.instructions = instructions
        self.rate_limit_delay = rate_limit_delay
        # Token counts from the most recent call, for callers that want them.
        # Populated as a side effect; None until the first call.
        self._last_usage = None
        # Off by default, so the published runs reproduce exactly. See
        # enable_prompt_cache() at the foot of this module.
        self.cache_prompt = False

    @abstractmethod
    def classify_intent(self, classes_string: str, transcription: str) -> str:
        """Return the raw model response. Caller is responsible for label extraction."""
        pass


class OpenAIModel(LLMModel):
    def __init__(self, instructions: str, model_name: str, **kwargs):
        super().__init__(instructions, **kwargs)
        self.model_name = model_name
        self.client = _openai_client(api_key=_require_env("OPENAI_API_KEY"))

    def classify_intent(self, classes_string: str, transcription: str) -> str:
        is_reasoning = _is_openai_reasoning_model(self.model_name)
        # Reasoning models spend budget on hidden reasoning tokens before any
        # visible output, so they need plenty of headroom.
        max_out = 8000 if is_reasoning else MAX_TOKENS
        kwargs = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": self.instructions},
                {"role": "user", "content": _user_prompt(classes_string, transcription)},
            ],
            "max_completion_tokens": max_out,
        }
        if not is_reasoning:
            kwargs["temperature"] = 0.0
        resp = self.client.chat.completions.create(**kwargs)
        self._last_usage = _openai_usage(resp)
        return resp.choices[0].message.content or ""


class VLLMModel(LLMModel):
    """OpenAI-compatible client pointed at a local vLLM / inference-hub server."""

    def __init__(self, instructions: str, model_name: str, **kwargs):
        kwargs.setdefault("rate_limit_delay", 0.0)
        super().__init__(instructions, **kwargs)
        self.model_name = model_name
        self.client = _openai_client(
            base_url=_require_env("INFERENCE_HUB_URL"),
            api_key=_require_env("INFERENCE_HUB_KEY"),
        )

    def classify_intent(self, classes_string: str, transcription: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": self.instructions},
                {"role": "user", "content": _user_prompt(classes_string, transcription)},
            ],
            temperature=0.0,
            max_tokens=MAX_TOKENS,
        )
        self._last_usage = _openai_usage(resp)
        return resp.choices[0].message.content or ""


class AnthropicModel(LLMModel):
    """Claude coder.

    The published runs used anthropic 0.x, which accepted `temperature`.
    The 1.x SDKs removed it from messages.create(), so passing it unconditionally
    raises TypeError and every Claude run dies on a fresh install. The parameter
    is sent only when the installed SDK still accepts it, and its absence is
    reported once, because dropping it means sampling no longer matches the
    original runs -- pin anthropic<1.0 to reproduce those exactly.
    """

    _warned = False

    def __init__(self, instructions: str, model_name: str, **kwargs):
        super().__init__(instructions, **kwargs)
        try:
            import anthropic
        except ImportError as e:
            # Same shape as the Google backend's message. A bare
            # ModuleNotFoundError here reads as a broken repository rather than
            # as a package this project deliberately does not install, and it is
            # what a fresh clone hits first.
            raise RuntimeError(
                "The Anthropic backend needs a package that this project does "
                "not install, because reproducing the paper does not require "
                "it: pip install 'anthropic<1.0'. The version bound reproduces "
                "the published sampling; see src/README.md."
            ) from e
        self.model_name = model_name
        self.client = anthropic.Anthropic(api_key=_require_env("ANTHROPIC_API_KEY"))
        self.supports_temperature = "temperature" in inspect.signature(
            self.client.messages.create).parameters
        if not self.supports_temperature and not AnthropicModel._warned:
            AnthropicModel._warned = True
            print(f"[WARN] anthropic {anthropic.__version__} does not accept "
                  "temperature; running at the API default. The published runs "
                  "used temperature=0.0 on anthropic<1.0 -- pin that version to "
                  "reproduce them exactly.")

    def classify_intent(self, classes_string: str, transcription: str) -> str:
        # The system prompt is the whole codebook and is byte-identical on every
        # call, so a cache breakpoint on it is worth roughly 85% of the input
        # spend over a long run. Sent as a content block only when caching is
        # asked for, because the plain string is what the published runs sent.
        system = ([{"type": "text", "text": self.instructions,
                    "cache_control": {"type": "ephemeral"}}]
                  if self.cache_prompt else self.instructions)
        kwargs = {
            "model": self.model_name,
            "max_tokens": MAX_TOKENS,
            "system": system,
            "messages": [
                {"role": "user", "content": _user_prompt(classes_string, transcription)},
            ],
        }
        if self.supports_temperature:
            kwargs["temperature"] = 0.0
        resp = self.client.messages.create(**kwargs)
        u = getattr(resp, "usage", None)
        self._last_usage = {
            "input_tokens": getattr(u, "input_tokens", None),
            "output_tokens": getattr(u, "output_tokens", None),
            "cached_tokens": getattr(u, "cache_read_input_tokens", None),
        } if u else None
        return resp.content[0].text if resp.content else ""


class GoogleModel(LLMModel):
    def __init__(self, instructions: str, model_name: str, **kwargs):
        super().__init__(instructions, **kwargs)
        try:
            import google.generativeai as genai
        except ImportError as e:
            # Not a dependency of this project: no published result used this
            # backend. Say so, rather than surfacing a bare ModuleNotFoundError.
            raise RuntimeError(
                "The Google backend needs an extra package that this project "
                "does not install: pip install google-generativeai. No result "
                "in the paper used this provider."
            ) from e
        self.model_name = model_name
        genai.configure(api_key=_require_env("GOOGLE_API_KEY"))
        self.model = genai.GenerativeModel(
            model_name=self.model_name,
            generation_config={
                "temperature": 0.0,
                "max_output_tokens": MAX_TOKENS,
            },
        )

    def classify_intent(self, classes_string: str, transcription: str) -> str:
        prompt = f"{self.instructions}\n\n{_user_prompt(classes_string, transcription)}"
        resp = self.model.generate_content(prompt)
        return resp.text or ""


class OllamaModel(LLMModel):
    def __init__(self, instructions: str, model_name: str, host: str = None, **kwargs):
        super().__init__(instructions, **kwargs)
        self.model_name = model_name
        self.host = host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

    def classify_intent(self, classes_string: str, transcription: str) -> str:
        prompt = f"{self.instructions}\n\n{_user_prompt(classes_string, transcription)}"
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": MAX_TOKENS,
            },
        }
        cmd = ["curl", "-s", "--fail-with-body", f"{self.host}/api/generate",
               "-d", json.dumps(payload)]
        # Not check=True: CalledProcessError stringifies the whole command, which
        # embeds the entire codebook prompt and buries the actual cause.
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"Could not reach an Ollama server at {self.host} "
                f"(curl exit {result.returncode}). Set OLLAMA_HOST, or start "
                "one with `ollama serve`. No result in the paper used this "
                "provider; the published Gemma runs were served with vLLM."
            )
        try:
            return json.loads(result.stdout).get("response", "")
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"Ollama at {self.host} returned a non-JSON response: "
                f"{result.stdout[:200]!r}"
            ) from e


# --- TypeSafe System One (Jev) -------------------------------------------
# A different class of coder from the eight generative LLMs above. Jev does not
# generate text or a reasoning trace: it returns a typed judgment plus a
# calibrated probability for every option. That makes it a non-reasoning
# structured-decision baseline, sitting between the embedding coders and the
# CoT LLMs -- NOT a ninth LLM. Keep it out of the LLMS list in analysis/common.py.
#
# The codebook is mapped onto the API's shape without rewriting any of it:
#   preamble (before "### Category Definitions")  -> question `instructions`
#   each category bullet, verbatim                -> one entry in `criteria`
#   the participant's transcription               -> `state`
# Nothing is invented, so the model sees the same codebook text the humans and
# the LLMs saw, restructured only as far as the API requires.

TYPESAFE_URL = "https://api.typesafe.ai/v1/systemone"
# The codebook, from the repository layout rather than from beside this file.
# The TypeSafe coders parse it directly (they need each category's criteria as
# separate fields, not one prompt string), so a wrong path here means those two
# coders cannot be constructed at all, while the other five providers carry on
# working. Asserted at import for that reason: a missing codebook is not a
# condition any coder can do anything sensible about.
CODEBOOK_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "codebook", "coder_instructions.md")
if not os.path.exists(CODEBOOK_PATH):
    raise FileNotFoundError(
        f"codebook not found at {CODEBOOK_PATH}. models.py expects the "
        "repository layout, with the codebook in codebook/coder_instructions.md")


def parse_codebook(path: str = CODEBOOK_PATH):
    """Split the codebook into (preamble, {category: verbatim definition}).

    Raises if the file's structure has drifted, rather than silently sending a
    truncated codebook to the model.
    """
    text = pathlib.Path(path).read_text(encoding="utf-8")
    try:
        preamble, rest = text.split("### Category Definitions", 1)
    except ValueError:
        raise RuntimeError(f"{path}: '### Category Definitions' heading not found")
    body = rest.split("### Instructions", 1)[0]

    parts = re.split(r"(?m)^\*\s+\*\*(.+?)\*\*\s*$", body)
    if len(parts) < 3:
        raise RuntimeError(f"{path}: no '* **Category**' bullets found")
    crit = {}
    for i in range(1, len(parts) - 1, 2):
        crit[parts[i].strip()] = parts[i + 1].strip()
    return preamble.strip(), crit


class TypeSafeModel(LLMModel):
    """TypeSafe System One coder. Returns a full probability distribution.

    classify_intent returns a JSON blob describing the answer, terminated by an
    'Answer: <Category>' line so the existing extract_label() picks up the label
    by its documented path. The JSON is kept in Raw_Response, which is where the
    per-response probabilities, confidence, token usage and latency live for the
    cost/speed comparison.
    """

    def __init__(self, instructions: str, model_name: str = "jev-latest",
                 max_retries: int = 4, timeout: float = 60.0, **kwargs):
        kwargs.setdefault("rate_limit_delay", 0.0)
        super().__init__(instructions, **kwargs)
        self.model_name = model_name
        self.api_key = _require_env("TYPESAFE_API_KEY")
        self.max_retries = max_retries
        self.timeout = timeout
        self.preamble, self.criteria = parse_codebook()

    def _post(self, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        last = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                TYPESAFE_URL, data=data, method="POST",
                headers={"Authorization": f"Bearer {self.api_key}",
                         "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:300]
                last = f"HTTP {e.code}: {body}"
                # 4xx other than rate-limit are not worth retrying.
                if e.code not in (408, 409, 429) and e.code < 500:
                    raise RuntimeError(f"TypeSafe API {last}")
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last = f"{type(e).__name__}: {e}"
            time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"TypeSafe API failed after {self.max_retries} attempts: {last}")

    def classify_intent(self, classes_string: str, transcription: str) -> str:
        allowed = [c.strip() for c in classes_string.split(",") if c.strip()]
        # Send only the categories this run allows, keyed by the caller's spelling
        # so the label that comes back needs no remapping.
        by_lower = {k.lower(): v for k, v in self.criteria.items()}
        missing = [c for c in allowed if c.lower() not in by_lower]
        if missing:
            raise RuntimeError(f"No codebook definition for: {missing}")
        criteria = {c: by_lower[c.lower()] for c in allowed}

        payload = {
            "state": {"participant_response": transcription},
            "model": self.model_name,
            "questions": {"intent": {
                "type": "choice",
                "instructions": self.preamble,
                "criteria": criteria,
            }},
        }
        t0 = time.perf_counter()
        resp = self._post(payload)
        elapsed = time.perf_counter() - t0

        ans = resp.get("answers", {}).get("intent", {})
        choice = ans.get("choice")
        record = {
            "model": resp.get("model"),
            "choice": choice,
            "confidence": ans.get("confidence"),
            "probabilities": ans.get("probabilities"),
            "usage": resp.get("usage"),
            "latency_s": round(elapsed, 4),
        }
        # extract_label() reads the trailing Answer: line (its step 2), which runs
        # before the last-whole-word fallback -- important here, because the
        # probabilities dict mentions every category name.
        return json.dumps(record, ensure_ascii=False) + f"\nAnswer: {choice}"


# --- TypeSafe, decomposed-predicate condition ----------------------------
# Second experimental condition for the TypeSafe coder. Instead of one 8-way
# Choice, ask seven yes/no (Noul) questions in a single call -- they evaluate in
# parallel server-side, so extra questions cost tokens but not latency -- and
# let Python compose the label from explicit precedence rules.
#
# This tests the manuscript's mechanistic claim directly: if the rule-based
# categories are hard because of the structural conditions the codebook names,
# asking those conditions outright should recover them better than asking which
# of eight categories applies.
#
# FIDELITY: every question is built from the codebook verbatim. The category's
# definition line becomes the Noul `instructions`; its Include and Exclude
# example lists become the `criteria` true/false descriptions, which is exactly
# what those fields mean. No prose is invented.
#
# KNOWN LIMITATION, must be reported with any result: predicates discard word
# order. The codebook resolves "drink then eat" to Drink because the ordered
# first action wins, but a set of independent yes/no answers cannot see order,
# so compose_label() falls back to the highest-probability content category.
# The 8-way Choice condition sees the whole sentence and does not have this
# handicap, so any underperformance here may be order-blindness rather than a
# failure of decomposition.

PREDICATES = [
    # (question id, codebook category it is derived from, phrasing)
    ("drink",        "Drink",          "The response expresses an intention to drink."),
    ("pour",         "Pour",           "The response expresses an intention to pour."),
    ("clear",        "Clear",          "The response expresses an intention to clear something away."),
    ("eat",          "Eat",            "The response expresses an intention to eat."),
    ("table_object", "Object-Action",  "The response refers to acting on an object on the table."),
    ("multiple",     "Multiple",       "The response expresses two or more intentions without a clear order."),
    ("ill_defined",  "Other",          "The response is ill-defined, incomprehensible, or out of scope."),
]

CONTENT = ["drink", "pour", "clear", "eat"]


def parse_codebook_detail(path: str = CODEBOOK_PATH):
    """Per category: definition, Include examples, Exclude examples, Important Note."""
    text = pathlib.Path(path).read_text(encoding="utf-8")
    body = text.split("### Category Definitions", 1)[1].split("### Instructions", 1)[0]
    parts = re.split(r"(?m)^\*\s+\*\*(.+?)\*\*\s*$", body)
    out = {}
    for i in range(1, len(parts) - 1, 2):
        cat, blk = parts[i].strip(), parts[i + 1]
        def grab(pat):
            m = re.search(pat, blk, re.S)
            return m.group(1).strip() if m else None
        out[cat] = {
            "definition": grab(r"^\s*-\s*(.+?)(?=\n\s*\*\*|\Z)"),
            "include": grab(r"\*\*Include examples\*\*:\s*(.+?)(?=\n\s*\*\*|\Z)"),
            "exclude": grab(r"\*\*Exclude examples\*\*:\s*(.+?)(?=\n\s*\*\*|\Z)"),
            "note": grab(r"\*\*Important Note\*\*:\s*(.+)"),
        }
    return out


def compose_label(probs: dict, threshold: float = 0.5) -> str:
    """Codebook precedence rules, applied to thresholded predicate probabilities.

    Order follows the codebook: Other is decided first because it is defined as
    the residual for ill-defined input; Multiple next, because the codebook
    defines it by unclear ordering, which overrides the individual intentions it
    contains; then the four content categories, which the Important Note gives
    precedence over Object-Action and Actor-Movement whenever both are present;
    then the object test that separates the two structural categories.
    """
    if probs["ill_defined"] >= threshold:
        return "Other"
    if probs["multiple"] >= threshold:
        return "Multiple"
    hits = {c: probs[c] for c in CONTENT if probs[c] >= threshold}
    if hits:
        return max(hits, key=hits.get).capitalize()
    if probs["table_object"] >= threshold:
        return "Object-Action"
    return "Actor-Movement"


class TypeSafePredicateModel(TypeSafeModel):
    """Seven Nouls in one call, label composed in code. See PREDICATES notes."""

    def __init__(self, instructions: str, model_name: str = "jev-latest",
                 threshold: float = 0.5, **kwargs):
        super().__init__(instructions, model_name=model_name, **kwargs)
        self.threshold = threshold
        self.detail = parse_codebook_detail()
        missing = [c for _, c, _ in PREDICATES if c not in self.detail]
        if missing:
            raise RuntimeError(f"codebook has no entry for: {missing}")

    def _questions(self):
        qs = {}
        for qid, cat, phrasing in PREDICATES:
            d = self.detail[cat]
            q = {"type": "noul",
                 "instructions": f"{phrasing}\n\nCodebook definition: {d['definition']}"}
            crit = {}
            if d["include"]:
                crit["true"] = d["include"]
            if d["exclude"]:
                crit["false"] = d["exclude"]
            if d["note"]:
                q["instructions"] += f"\n\nImportant note: {d['note']}"
            if crit:
                q["criteria"] = crit
            qs[qid] = q
        return qs

    def classify_intent(self, classes_string: str, transcription: str) -> str:
        payload = {
            "state": {"participant_response": transcription},
            "model": self.model_name,
            "questions": self._questions(),
        }
        t0 = time.perf_counter()
        resp = self._post(payload)
        elapsed = time.perf_counter() - t0

        answers = resp.get("answers", {})
        probs = {qid: float(answers.get(qid, {}).get("noul", 0.0))
                 for qid, _, _ in PREDICATES}
        label = compose_label(probs, self.threshold)
        record = {
            "model": resp.get("model"),
            "condition": "predicates",
            "choice": label,
            "threshold": self.threshold,
            "predicates": probs,
            "usage": resp.get("usage"),
            "latency_s": round(elapsed, 4),
        }
        return json.dumps(record, ensure_ascii=False) + f"\nAnswer: {label}"


def get_model(
    provider: str,
    model_version: str,
    instructions: str,
    ollama_host: str = None,
) -> LLMModel:
    """Factory to instantiate the requested model.

    provider: one of 'openai', 'anthropic', 'google', 'vllm', 'ollama', 'typesafe', 'typesafe-pred'
    model_version: concrete model id passed to the provider
    """
    p = provider.lower()
    if p == "openai":
        print(f"[INFO] Using OpenAI model: {model_version}")
        return OpenAIModel(instructions=instructions, model_name=model_version)
    if p == "anthropic":
        print(f"[INFO] Using Anthropic model: {model_version}")
        return AnthropicModel(instructions=instructions, model_name=model_version)
    if p == "google":
        print(f"[INFO] Using Google Gemini model: {model_version}")
        return GoogleModel(instructions=instructions, model_name=model_version)
    if p == "vllm":
        print(f"[INFO] Using vLLM/inference-hub model: {model_version}")
        return VLLMModel(instructions=instructions, model_name=model_version)
    if p == "typesafe":
        print(f"[INFO] Using TypeSafe System One model: {model_version}")
        return TypeSafeModel(instructions=instructions, model_name=model_version)
    if p == "typesafe-pred":
        print(f"[INFO] Using TypeSafe predicate decomposition: {model_version}")
        return TypeSafePredicateModel(instructions=instructions, model_name=model_version)
    if p == "ollama":
        print(f"[INFO] Using Ollama model: {model_version} at host {ollama_host or 'default'}")
        return OllamaModel(instructions=instructions, model_name=model_version, host=ollama_host)
    raise ValueError(f"Unknown provider: {provider}")


def enable_prompt_cache(model: LLMModel) -> LLMModel:
    """Ask a coder to cache the codebook prefix, where its provider allows it.

    Every call sends the same codebook, about 1,300 of some 1,500 input tokens,
    so caching it removes most of the input cost of a long run. Off by default:
    the published runs did not use it, and a reproduction should send what they
    sent.

    Anthropic needs an explicit cache breakpoint, which this sets. OpenAI and
    vLLM cache long identical prefixes on their own, so there is nothing to
    switch on and this is a no-op for them beyond recording what was cached.
    TypeSafe exposes no cache control.

    Caching is documented as an inference-layer optimisation that does not
    change sampling. Nothing here verifies that, so if you are measuring
    run-to-run variation, check it rather than assume it: with caching on, the
    first pass misses and later passes hit, so a first pass that disagrees with
    later ones more than they disagree with each other is the signature of
    caching mattering.
    """
    model.cache_prompt = True
    return model
