"""EmoBench — the shared harness of the 10% sample rerun (`.claude/references/sample10-plan.md`, WP5).

EmoBench's full runs have no shared core: each legacy runner (`EMO_<Model>/*_emo_eval.py`) is
self-contained, and **none of them imports this file** — they and their `results/` are untouched. This
module exists for the four sample runners (`*_emo_sample.py`), so that they share ONE scorer, one prompt
construction and one harness rather than four copies of each.

What a sample run is: the 41 English items of `sample10.json` (strata `EA/<category>` and
`EU/<coarse_category>`, ids = `qid`, which repeats across EA and EU); upstream's prompt exactly as every
legacy runner builds it — system = `prompts.yaml` `sys` + `response.yaml`'s format block, user = the
task's template — with visible reasoning resolved from upstream's README at run time
(`reasoning_visibility.py`); output in `<model folder>/results_sample10/<EU|EA>/` (a `--limit` smoke in
`smoke_sample10/`) and never `results/`; every row carrying the per-row usage fields and the billed
ledger of `evaluation-criteria.md` § Per-row fields, under the names the bbh/MMLU/DocVQA cores use.

**One call per item, on both tasks.** An EU item's two questions (emotion, cause) are one prompt and come
back as one JSON object with `answer_q1` and `answer_q2` — upstream's design, kept by every legacy
runner. 41 items are 41 rows and, without retries, 41 calls (CutRetry adds calls only to a row cut at
its output cap).

The harness — `call_with_retries`, `openai_meta`, the billed ledger, `halt_on_billing`,
`negotiate_pinned`, `CutRetry` — is `Tasks_benchmarks/mmlu/mmlu_eval_core.py`'s sample section (itself
from `LLMs-Planning_bench/plan_eval_core.py`), where each piece is explained by the incident that added
it. Copied, not imported: a core travels to Quest with its own benchmark. What differs:
  * `CutRetry` puts the ceiling AFTER the shared system message, before the user turn — PlanBench's
    placement, since EmoBench, like PlanBench and unlike MMLU, has a system message of its own.
  * rows are keyed by (task, `qid`); there is no sharding — 41 items are one serial job.
  * the answering call's reasoning text is kept on the row as `reasoning`, as the GPT runner keeps it.
"""
import collections
import csv
import hashlib
import json
import os
import random
import re
import signal
import socket
import string
import sys
import threading
import time

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
ENV_PATH = os.path.join(ROOT, ".env")

sys.path.insert(0, ROOT)
import reasoning_visibility  # noqa: E402 — the benchmark decides whether reasoning is shown

TASKS = ("EU", "EA")                       # the order every legacy runner runs them in
STRATUM_KEY = {"EA": "category", "EU": "coarse_category"}
LETTERS = string.ascii_uppercase
SAMPLES = {"sample10": os.path.join(ROOT, "sample10.json")}
SCORER_VERSION = "emo_strip_upper_eq_v1"


def model_slug(model_id):
    """The legacy runners' `model_name`, so file names line up with theirs."""
    return model_id.replace(".", "_").replace("/", "-")


def load_task(task):
    """data/<task>.jsonl, English rows only, in file order. Each file holds 400 lines and half are
    Chinese; every runner filters to language == "en" (emobench.md § Expected counts)."""
    with open(os.path.join(DATA_DIR, f"{task}.jsonl"), encoding="utf-8") as fh:
        return [r for r in (json.loads(line) for line in fh if line.strip()) if r["language"] == "en"]


def stratum_of(task, item):
    return f"{task}/{item[STRATUM_KEY[task]]}"


def load_sample(name):
    """({task: [qid, …] in data-file order}, {stratum: {"N", "n"}}, sha1 of the file) — checked against
    the data first: a sample whose counts or ids disagree with the data would scale the wrong items."""
    if name not in SAMPLES:
        raise SystemExit(f"unknown sample {name!r}; known: {sorted(SAMPLES)}")
    with open(SAMPLES[name], "rb") as fh:
        raw = fh.read()
    spec = json.loads(raw)
    strata = spec.get("strata") or {}
    data = {task: load_task(task) for task in TASKS}
    problems = []
    if spec.get("benchmark") != "EmoBench":
        problems.append(f"benchmark is {spec.get('benchmark')!r}, not 'EmoBench'")
    expected = {stratum_of(t, r) for t in TASKS for r in data[t]}
    if set(strata) != expected:
        problems.append(f"strata {sorted(set(strata) ^ expected)} differ from the data's")
    total, wanted = 0, {t: set() for t in TASKS}
    for stratum in sorted(set(strata) & expected):
        st = strata[stratum]
        task = stratum.split("/", 1)[0]
        members = {r["qid"] for r in data[task] if stratum_of(task, r) == stratum}
        ids = list(st.get("ids") or [])
        total += len(ids)
        if st.get("N") != len(members):
            problems.append(f"{stratum}: N={st.get('N')} but the data has {len(members)}")
        if len(ids) != st.get("n") or len(set(ids)) != len(ids) or ids != sorted(ids):
            problems.append(f"{stratum}: ids are not n={st.get('n')} unique sorted values")
        stray = [q for q in ids if q not in members]
        if stray:
            problems.append(f"{stratum}: ids not in this stratum of the data: {stray[:5]}")
        wanted[task].update(ids)
    if total != spec.get("total_n"):
        problems.append(f"{total} ids but total_n={spec.get('total_n')}")
    if problems:
        raise SystemExit(f"{SAMPLES[name]} does not match the data:\n  " + "\n  ".join(problems))
    by_task = {t: [r["qid"] for r in data[t] if r["qid"] in wanted[t]] for t in TASKS}
    sizes = {s: {"N": strata[s]["N"], "n": strata[s]["n"]} for s in strata}
    return by_task, sizes, hashlib.sha1(raw).hexdigest()[:12]


# ---------------------------------------------------------------- upstream's prompt

def load_yaml(rel_path):
    with open(os.path.join(ROOT, rel_path)) as f:
        return yaml.safe_load(f)


def rank_choices(choices):
    return "\n".join(f"{LETTERS[i]}) {c}" for i, c in enumerate(choices))


def build_system_prompt(task, use_cot):
    """Upstream's own construction, both branches — src/utils.py::get_response_format. With use_cot
    False it renders what every legacy runner sends (test_emo_sample10.py checks it item by item)."""
    prompts = load_yaml("src/configs/prompts.yaml")
    response = load_yaml("src/configs/response.yaml")
    statement = response["cot"]["en"] if use_cot else response["base"]["en"]
    conditions = response[task]["en"]
    if use_cot:
        conditions = response["reasoning"]["en"] + ",\n" + conditions
    fmt = f"\n{statement}\n```json\n    {{\n    {conditions}\n    }}\n```"
    return prompts["sys"]["en"] + fmt


def build_user_prompt(task, sample):
    template = load_yaml("src/configs/prompts.yaml")[task]["en"]
    if task == "EU":
        return template.format(
            scenario=sample["scenario"],
            subject=sample["subject"],
            emo_choices=rank_choices(sample["emotion_choices"]),
            cause_choices=rank_choices(sample["cause_choices"]),
        )
    return template.format(
        scenario=sample["scenario"],
        subject=sample["subject"],
        choices=rank_choices(sample["choices"]),
        q_type=sample["question type"],
    )


def build_messages(task, sample, use_cot):
    """What every model is sent: the legacy runners' two messages. A model's own addition (a prompt
    ceiling) is a system message its runner adds through CutRetry, never a change here."""
    return [{"role": "system", "content": build_system_prompt(task, use_cot)},
            {"role": "user", "content": build_user_prompt(task, sample)}]


def prompt_fingerprint(use_cot):
    """md5 of everything a call sends apart from the item: both system prompts, both user templates."""
    prompts = load_yaml("src/configs/prompts.yaml")
    parts = [build_system_prompt(t, use_cot) for t in TASKS] + [prompts[t]["en"] for t in TASKS]
    return hashlib.md5(json.dumps(parts).encode()).hexdigest()


# ---------------------------------------------------------------- parse and THE scorer

def parse_json(text):
    """Byte-identical to every legacy runner's: a ```json fence if there is one, else the whole text."""
    try:
        if "```json" in text:
            text = re.search(r"```json\s*([\s\S]*?)```", text).group(1)
        return json.loads(text.strip())
    except Exception:
        return None


def _is_answer(value):
    """parse_ok's test. A null, list or number is no prediction (evaluation-criteria.md § Traps)."""
    return isinstance(value, str) and bool(value.strip())


def _norm(value):
    return str(value).strip().upper()


def score(task, row):
    """THE scorer for every model in the sample. It is the legacy runners' own rule — evaluate()'s
    `astype(str).str.strip().str.upper()` then `==` — which reproduces, from the stored rows, every
    EmoBench number both workbooks carry for gemini, gpt, qwen, gemma and deepseek (EU, EA and each
    category; test_emo_sample10.py rescores the legacy `_en_overall.csv` files with it).
    EA: the answer letter is the gold letter. EU: emotion AND cause both right — one right is 0, as
    upstream scores it. Gold letters are never rewritten."""
    if task == "EA":
        return int(_norm(row["label"]) == _norm(row["answer"]))
    return int(_norm(row["emo_label"]) == _norm(row["emo_answer"])
               and _norm(row["cause_label"]) == _norm(row["cause_answer"]))


def _choice_text(choices, letter):
    """The option a predicted letter points at, or None (the GPT runner's)."""
    if not _is_answer(letter):
        return None
    index = LETTERS.find(letter.strip().upper())
    return choices[index] if len(letter.strip()) == 1 and 0 <= index < len(choices) else None


def item_fields(task, sample, parsed):
    """The legacy row's item and answer columns, plus parse_ok and the chosen option's text."""
    p = parsed if isinstance(parsed, dict) else {}       # a JSON list or number is no answer object
    if task == "EU":
        res = {"coarse_category": sample["coarse_category"],
               "finegrained_category": sample["finegrained_category"],
               "emo_label": LETTERS[sample["emotion_choices"].index(sample["emotion_label"])],
               "emo_answer": p.get("answer_q1", ""),
               "cause_label": LETTERS[sample["cause_choices"].index(sample["cause_label"])],
               "cause_answer": p.get("answer_q2", "")}
        # A prediction is both answers: the scorer needs q1 and q2, so one alone is not parsed.
        res["parse_ok"] = _is_answer(res["emo_answer"]) and _is_answer(res["cause_answer"])
        res["emo_answer_text"] = _choice_text(sample["emotion_choices"], res["emo_answer"])
        res["cause_answer_text"] = _choice_text(sample["cause_choices"], res["cause_answer"])
    else:
        res = {"category": sample["category"],
               "question_type": sample["question type"],
               "label": LETTERS[sample["choices"].index(sample["label"])],
               "answer": p.get("answer", "")}
        res["parse_ok"] = _is_answer(res["answer"])
        res["answer_text"] = _choice_text(sample["choices"], res["answer"])
    res["reasoning_visible"] = p.get("reasoning", "")
    return res


# ---------------------------------------------------------------- refusals that must stop a run
# mmlu_eval_core.py's, unchanged in content; only wordings that unambiguously mean money.

BILLING_SIGNATURES = (
    "insufficient_quota", "insufficient balance", "insufficient credits", "out of credits",
    "monthly budget", "used all available credits", "spending limit", "credit balance",
    "payment required", "arrears",
    # OpenRouter's out-of-credit 402 (MMLU's own Gemini run died on it, 2026-08-30)
    "requires more credits", "can only afford", "openrouter_credits",
    # DeepInfra's out-of-balance 402 (PlanBench Qwen, 2026-11-15)
    "positive balance",
)
# A backend that cut the answer off: a failed attempt, never an answer. "length" is not here — that
# is our own cap, and it is measured, not retried.
INTERRUPTED_FINISH = ("error", "insufficient_system_resource")
DAILY_QUOTA_SIGNATURES = ("per_model_per_day", "requests per day", "requests_per_day", "per day",
                          "daily limit", "daily quota")
DAILY_HALT_THRESHOLD_SECONDS = 600
FATAL_SIGNATURES = ("invalid_argument", "extra inputs are not permitted", "validationerror",
                    "unsupported parameter", "unsupported value", "unrecognized request argument",
                    "unexpected keyword argument")
AUTH_MARKERS = ("authentication", "api key", "invalid_api_key", "incorrect api key", "401")

_RETRY_PHRASE = re.compile(r"(?:try again|retry|available again)\s+in\s+([0-9hms.\s]+)", re.I)
_DURATION_TOKEN = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", re.I)
_UNIT_SECONDS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def retry_after_seconds(error):
    match = _RETRY_PHRASE.search(str(error))
    if not match:
        return None
    total, found = 0.0, False
    for value, unit in _DURATION_TOKEN.findall(match.group(1)):
        total += float(value) * _UNIT_SECONDS[unit.lower()]
        found = True
    return total if found else None


def mentions(text, markers):
    """Whether `text` contains any marker. A numeric marker (a status code) must stand as a word —
    `\b401\b` — or "401" inside a hex request id of a 500 error would read as an auth failure."""
    text = str(text).lower()
    return any(re.search(r"\b" + re.escape(m) + r"\b", text) if m.isdigit() else m in text
               for m in markers)


def is_daily_quota_failure(error):
    if not mentions(error, DAILY_QUOTA_SIGNATURES):
        return False
    wait = retry_after_seconds(error)
    return True if wait is None else wait >= DAILY_HALT_THRESHOLD_SECONDS


def is_billing_failure(error):
    return mentions(error, BILLING_SIGNATURES)


def is_fatal_request(error):
    text = f"{type(error).__name__}: {error}"
    return mentions(text, FATAL_SIGNATURES) or mentions(text, AUTH_MARKERS)


STATS = {"ok": 0, "empty": 0, "interrupted": 0, "errors": 0, "timeouts": 0, "failed_rows": 0}
_STATS_LOCK = threading.Lock()
HALT_MARKERS = ("BILLING_HALT.txt", "QUOTA_HALT.txt", "FAILURE_HALT.txt", "THINKING_HALT.txt")
# Set by run_sample: `sample10_` for a run, `smoke_sample10_` for a --limit smoke. Each run clears only
# markers with exactly its own prefix, so a smoke never clears a real run's marker.
MARKER_PREFIX = ""


def _count(key):
    with _STATS_LOCK:
        STATS[key] += 1


def _halt(kind, marker_name, detail, model, model_dir):
    """Write a marker an agent can find without reading logs, say why on both streams, exit."""
    marker = os.path.join(model_dir, MARKER_PREFIX + marker_name)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    advice = ("Rows written failed (empty) are retried on resume — load_sample_checkpoint skips only "
              "answered rows — so a plain resubmit is safe once the cause is fixed.")
    try:
        with open(marker, "w") as fh:
            fh.write(f"{stamp}  model={model}  reason={kind}\n{detail}\n\n{advice}\n")
    except OSError as error:
        print(f"[{model}] could not write {marker}: {error}", flush=True)
    print(f"\n!!! {kind} HALT [{model}] {stamp}\n{detail}\n", file=sys.stderr, flush=True)
    raise SystemExit(f"aborting: {model} stopped on {kind.lower()}. {advice}")


def halt_on_thinking(row, model, model_dir):
    """A model run with thinking off (Qwen, Gemma) answered with reasoning: the config is known to be
    wrong, so the run stops at this row — marker, then exit 3. The row is saved, as evidence."""
    marker = os.path.join(model_dir, MARKER_PREFIX + "THINKING_HALT.txt")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    detail = (f"{row.get('task')}#{row.get('qid')}: reasoning_chars={row.get('reasoning_chars')}, "
              f"reasoning_tokens={row.get('reasoning_tokens')}, "
              f"billed_reasoning_tokens={row.get('billed_reasoning_tokens')}")
    try:
        with open(marker, "w") as fh:
            fh.write(f"{stamp}  model={model}  reason=THINKING CAME BACK ON\n{detail}\n\n"
                     f"The model is run with thinking off and answered with reasoning: the request "
                     f"or the provider's default changed. Fix the config; the rows already written "
                     f"ran under it and must be archived, not resumed.\n")
    except OSError as error:
        print(f"[{model}] could not write {marker}: {error}", flush=True)
    print(f"\n!!! THINKING CAME BACK ON — HALT [{model}] {stamp}\n{detail}\n", file=sys.stderr,
          flush=True)
    print(f"STOP: THINKING CAME BACK ON at {detail}", flush=True)
    raise SystemExit(3)


def halt_on_billing(error, model, model_dir):
    """Called first in every except block. Billing and an exhausted daily cap stop the run."""
    detail = f"{type(error).__name__}: {error}"
    if is_daily_quota_failure(error):
        _halt("DAILY QUOTA", "QUOTA_HALT.txt", detail, model, model_dir)
    if is_billing_failure(error):
        _halt("BILLING", "BILLING_HALT.txt", detail, model, model_dir)


def clear_stale_halt_markers(model_dir):
    for name in HALT_MARKERS:
        path = os.path.join(model_dir, MARKER_PREFIX + name)
        if os.path.exists(path):
            os.remove(path)
            print(f"[startup] cleared stale {MARKER_PREFIX + name}", flush=True)


CONSECUTIVE_FAILURE_LIMIT = 10
FAILURE_WINDOW = 50
FAILURE_WINDOW_LIMIT = 0.5
_recent = collections.deque(maxlen=FAILURE_WINDOW)
_consecutive = [0]


def note_outcome(ok, model, model_dir):
    with _STATS_LOCK:
        _recent.append(bool(ok))
        _consecutive[0] = 0 if ok else _consecutive[0] + 1
        run, window = _consecutive[0], list(_recent)
    if run >= CONSECUTIVE_FAILURE_LIMIT:
        _halt("FAILURE", "FAILURE_HALT.txt", f"{run} consecutive rows failed every attempt",
              model, model_dir)
    if len(window) == FAILURE_WINDOW and window.count(False) / FAILURE_WINDOW >= FAILURE_WINDOW_LIMIT:
        _halt("FAILURE", "FAILURE_HALT.txt",
              f"{window.count(False)} of the last {FAILURE_WINDOW} rows failed", model, model_dir)


# ---------------------------------------------------------------- one call, guarded


class CallTimeout(BaseException):
    """BaseException on purpose: an `except Exception` anywhere below would otherwise swallow the
    watchdog, and the rest of that call would run unprotected (provider-gotchas.md)."""


HARD_CALL_TIMEOUT = 300       # one HTTP attempt, by SIGALRM; set per runner through run_sample


def _raise_timeout(signum, frame):
    raise CallTimeout(f"call exceeded {HARD_CALL_TIMEOUT}s hard limit")


def _require_watchdog():
    """SIGALRM can only be installed from, and only interrupts, the main thread — so every sample call
    runs serially there, and a call from anywhere else raises rather than running unguarded."""
    if not hasattr(signal, "SIGALRM"):
        raise RuntimeError("no SIGALRM on this platform: a sample call would run without its watchdog")
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("a sample call must run in the main thread: the SIGALRM watchdog cannot "
                           "interrupt any other")
    if not HARD_CALL_TIMEOUT:
        raise RuntimeError("HARD_CALL_TIMEOUT is unset: a sample call would run without its watchdog")


def retry_delay(error, attempt, default=5.0):
    """Provider's hint as a floor, exponential growth, jitter, capped at a quarter of the watchdog."""
    text = str(error)
    hint = None
    for pattern in (r"try again in ([\d.]+)\s*(ms|s)\b",
                    r"retry (?:starting )?(?:from|after)\s*~?([\d.]+)\s*(ms|s)\b",
                    r"retry[- ]after[\"':\s]+([\d.]+)()"):
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            hint = float(m.group(1)) / (1000 if (m.group(2) or "").lower() == "ms" else 1)
            hint = max(hint + 1, 1)
            break
    base = max(hint or 0.0, default * (2 ** max(0, attempt)))
    return min(base * random.uniform(0.5, 1.5), max(5.0, min(60.0, HARD_CALL_TIMEOUT / 4.0)))


def _new_ledger():
    return {"calls": 0, "with_usage": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "reasoning_tokens": None, "cost": None, "estimated_cost": None, "reasoning_chars": 0,
            "think_tag_calls": 0, "attempts": 0}


# The ledger of the row being called (mmlu_eval_core.py's comment above _LEDGER has the reasoning):
# `create` opens a call for every HTTP request, `openai_meta` closes it with its usage; a call without
# usage is `calls - with_usage`. Every call of the row is billed once — failed and empty attempts and
# every CutRetry stage included.
_LEDGER = threading.local()


def create(client, **kwargs):
    """Every sample HTTP call goes through here, so the ledger counts the ones that never returned."""
    ledger = getattr(_LEDGER, "current", None)
    if ledger is not None:
        ledger["calls"] += 1
    return client.chat.completions.create(**kwargs)


def _add(a, b):
    """None + None = None (nothing reported); otherwise a sum."""
    if a is None and b is None:
        return None
    return (a or 0) + (b or 0)


def _with_billing(meta, ledger):
    return dict(meta, billed_prompt_tokens=ledger["prompt_tokens"],
                billed_completion_tokens=ledger["completion_tokens"],
                billed_reasoning_tokens=ledger["reasoning_tokens"],
                billed_cost=ledger["cost"], billed_estimated_cost=ledger["estimated_cost"],
                attempts_without_usage=ledger["calls"] - ledger["with_usage"],
                reasoning_chars=ledger["reasoning_chars"],
                think_tag_calls=ledger["think_tag_calls"])


def halted_meta(stop):
    """The meta of a row whose call_with_retries was stopped by `stop` (SIGTERM, a halt), from the
    ledger kept on exit — or None when no call had started (nothing billed, nothing to write)."""
    ledger = getattr(_LEDGER, "last", None)
    if ledger is None or not ledger["attempts"]:
        return None
    return _with_billing({"halted": f"{type(stop).__name__}: {stop}"[:300], "latency_s": None,
                          "n_attempts": ledger["attempts"]}, ledger)


def call_with_retries(once, messages, model, model_dir, tries=5):
    """`once(messages) -> (text, meta)`. Retries an exception, a timeout AND an empty string — HTTP 200
    with an empty body raises nothing. Returns ("", meta) when every attempt failed; the row is then
    written as failed, and retried on resume. A SystemExit raised inside propagates; the ledger stays
    readable through `halted_meta` so the row is still written.

    `latency_s` is the answering attempt alone and `n_attempts` the attempts spent on the row — true
    only because every sample client is built with max_retries=0 (script-skeleton.md §4). A CutRetry
    row makes `n_attempts + cut_retry + forced_answer` HTTP calls. `billed_*` sum every HTTP call of
    the row that returned usage; `attempts_without_usage` counts those that returned none."""
    _LEDGER.last = None
    _require_watchdog()
    ledger = _LEDGER.current = _new_ledger()
    meta = {}
    try:
        for attempt in range(tries):
            started = time.time()
            wait = 5.0
            ledger["attempts"] = attempt + 1
            previous = signal.signal(signal.SIGALRM, _raise_timeout)
            try:
                signal.alarm(HARD_CALL_TIMEOUT)
                try:
                    text, meta = once(messages)
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, previous)
                meta = dict(meta or {}, latency_s=round(time.time() - started, 2),
                            n_attempts=attempt + 1)
                text = text.strip() if isinstance(text, str) else ""
                if text and meta.get("finish_reason") in INTERRUPTED_FINISH:
                    _count("interrupted")
                    print(f"[{model}] INTERRUPTED ({attempt + 1}/{tries}) "
                          f"finish_reason={meta.get('finish_reason')}: backend cut the answer off",
                          flush=True)
                    text = ""
                elif text:
                    _count("ok")
                    return text, _with_billing(meta, ledger)
                _count("empty")
                print(f"[{model}] empty response ({attempt + 1}/{tries}) "
                      f"finish_reason={meta.get('finish_reason')} "
                      f"completion_tokens={meta.get('completion_tokens')}", flush=True)
            except CallTimeout as error:
                _count("timeouts")
                print(f"[{model}] TIMEOUT ({attempt + 1}/{tries}): {error}", flush=True)
            except Exception as error:
                _count("errors")
                print(f"[{model}] API error ({attempt + 1}/{tries}): {type(error).__name__}: {error}",
                      flush=True)
                halt_on_billing(error, model, model_dir)
                if is_fatal_request(error):
                    _halt("MALFORMED REQUEST", "FAILURE_HALT.txt",
                          f"{type(error).__name__}: {error}", model, model_dir)
                wait = retry_delay(error, attempt)
            if attempt + 1 < tries:
                time.sleep(wait)
        _count("failed_rows")
        print(f"[{model}] all {tries} attempts failed; row written as failed, retried on resume",
              flush=True)
        return "", _with_billing(dict(meta or {}, latency_s=None, n_attempts=tries), ledger)
    finally:
        _LEDGER.last = ledger
        _LEDGER.current = None


THINK_TAG = re.compile(r"</?think>", re.IGNORECASE)


def openai_meta(response):
    """What an OpenAI-compatible response says about itself, written onto every row. A count the
    provider did not report is None (an empty CSV cell), never 0."""
    usage = getattr(response, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    choice = response.choices[0] if getattr(response, "choices", None) else None
    finish = getattr(choice, "finish_reason", None)
    finish = getattr(finish, "value", finish)

    def as_int(value):
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    meta = {
        "finish_reason": None if finish is None else str(finish),
        "prompt_tokens": as_int(getattr(usage, "prompt_tokens", None)),
        "completion_tokens": as_int(getattr(usage, "completion_tokens", None)),
        "reasoning_tokens": as_int(getattr(details, "reasoning_tokens", None)),
        "served_model": str(getattr(response, "model", "") or "") or None,
        "system_fingerprint": getattr(response, "system_fingerprint", None) or None,
    }
    provider = getattr(response, "provider", None)       # OpenRouter's answering backend
    if provider:
        meta["backend"] = str(provider)
    cost = getattr(usage, "cost", None)                  # OpenRouter's
    cost = cost if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None
    if cost is not None:
        meta["last_call_cost"] = cost
    estimated = getattr(usage, "estimated_cost", None)   # DeepInfra's
    estimated = (estimated if isinstance(estimated, (int, float)) and not isinstance(estimated, bool)
                 else None)
    if estimated is not None:
        meta["last_call_estimated_cost"] = estimated
    # reasoning text that came back with the reply (DeepInfra and DeepSeek: reasoning_content;
    # OpenRouter: reasoning). On a model run with thinking off any at all means it came back on.
    message = getattr(choice, "message", None)
    reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
    reasoning = reasoning if isinstance(reasoning, str) else ""
    meta["reasoning_chars"] = len(reasoning)
    meta["reasoning"] = reasoning           # the answering call's, as the GPT runner keeps it
    content = getattr(message, "content", None)
    meta["think_tag"] = bool(isinstance(content, str) and THINK_TAG.search(content))
    ledger = getattr(_LEDGER, "current", None)
    if ledger is not None:
        ledger["reasoning_chars"] += meta["reasoning_chars"]
        ledger["think_tag_calls"] += int(meta["think_tag"])
        if usage is not None:
            ledger["with_usage"] += 1
            for key in ("prompt_tokens", "completion_tokens"):
                if meta[key] is not None:
                    ledger[key] += meta[key]
            ledger["reasoning_tokens"] = _add(ledger["reasoning_tokens"], meta["reasoning_tokens"])
            ledger["cost"] = _add(ledger["cost"], cost)
            ledger["estimated_cost"] = _add(ledger["estimated_cost"], estimated)
    return meta


# ---------------------------------------------------------------- parameter negotiation
# `fixed` is sent on every call and never dropped; `required` stops the run if negotiation loses a
# parameter OR swaps its value (model-parameters.md rules 1 and 7).

EFFORT_FALLBACKS = ("minimal", "low", "medium", "high")
_TRANSIENT = ("rate limit", "429", "500", "502", "503", "504", "timed out", "timeout",
              "connection", "overloaded", "unavailable")


def negotiate_pinned(client, model, wanted, model_dir, fixed=None, required=None):
    _require_watchdog()
    params, notes = dict(wanted), []
    fixed = dict(fixed or {})
    transient_left = 3
    for _ in range(len(wanted) + 3 + transient_left):
        previous = signal.signal(signal.SIGALRM, _raise_timeout)
        try:
            signal.alarm(HARD_CALL_TIMEOUT)
            try:
                client.chat.completions.create(
                    model=model, messages=[{"role": "user", "content": "Reply with: ok"}],
                    **fixed, **params)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous)
            break
        except CallTimeout as error:
            if transient_left <= 0:
                raise SystemExit(f"negotiation probe for {model} timed out repeatedly: {error}")
            transient_left -= 1
            print(f"  negotiate: probe timed out, retrying ({error})", flush=True)
            continue
        except Exception as error:
            err = str(error)
            print(f"  negotiate: refused: {type(error).__name__}: {err[:300]}", flush=True)
            halt_on_billing(error, model, model_dir)
            if mentions(err, AUTH_MARKERS):
                raise SystemExit(f"authentication failure, not negotiated around: {err}")
            offender = next((k for k in params if f"'{k}'" in err or f'"{k}"' in err
                             or f"`{k}`" in err), None)
            if offender is None and transient_left > 0 and mentions(err, _TRANSIENT):
                transient_left -= 1
                time.sleep(retry_delay(error, 3 - transient_left))
                continue
            if offender is None:
                raise SystemExit(f"probe refused and no negotiable parameter is named: {err}")
            if "unsupported value" in err.lower() or "does not support" in err.lower():
                m = re.search(r"[Ss]upported values are:?\s*([^.}]+)", err)
                options = re.findall(r"'([^']+)'", m.group(1)) if m else []
                pick = next((v for v in EFFORT_FALLBACKS if v in options),
                            options[0] if options else None)
                if pick is not None:
                    notes.append(f"{offender}={pick} (asked {params[offender]!r}, refused)")
                    params[offender] = pick
                    continue
            value = params.pop(offender)
            rename = re.search(r"[Uu]se '([A-Za-z_]+)' instead", err)
            if rename:
                params[rename.group(1)] = value
                notes.append(f"{offender} -> {rename.group(1)}")
            else:
                notes.append(f"{offender} unsupported, DROPPED")
    else:
        raise SystemExit(f"no working parameter set for {model}; last tried {params}")
    lost = {k: (v, params.get(k)) for k, v in (required or {}).items() if params.get(k) != v}
    if lost:
        raise SystemExit(f"required parameter(s) not held after negotiation (wanted, got): {lost} — "
                         f"that removes or changes a setting this run is decided on "
                         f"(model-parameters.md rules 1 and 7). Fix the request instead.")
    return params, notes


# ---------------------------------------------------------------- a reply cut at the output cap

USAGE_KEYS = ("prompt_tokens", "completion_tokens", "reasoning_tokens")


def rearm_call_timeout():
    """Give the next HTTP call inside one `once` its own HARD_CALL_TIMEOUT."""
    if (threading.current_thread() is threading.main_thread()
            and signal.getsignal(signal.SIGALRM) is _raise_timeout):
        signal.alarm(HARD_CALL_TIMEOUT)


def _usage_sum(metas):
    out = {}
    for key in USAGE_KEYS:
        parts = [m.get(key) for m in metas if isinstance(m.get(key), int)]
        out[key] = sum(parts) if parts else None
    return out


def forced_reasoned(row):
    """A forced answer whose call reasoned again — the one thing a forced answer may not do."""
    return bool(row.get("forced_answer") and (row.get("forced_reasoning_chars")
                                              or row.get("forced_reasoning_tokens")))


def is_cut(row):
    """A stored row the output cap cut off that no forced answer replaced."""
    return row.get("finish_reason") == "length" and not row.get("forced_answer")


class CutRetry:
    """mmlu_eval_core.CutRetry — the user's rule of 2026-11-13 for a reply that hits the output cap:
    1. the call as configured, the runner's prompt ceiling as a system message; a reply that ends any
       way but `length` is the row's answer;
    2. cut at the cap: called again, fresh, `retry_ceiling` in place of the ceiling (`cut_retry`,
       `first_*`);
    3. cut again: what the second attempt wrote goes back as an assistant turn, then `force_prompt`,
       with the runner's small answer cap (`forced_answer`, `retry_*`, `forced_*`).

    **The ceiling goes after the shared system message**, before the user turn — PlanBench's placement
    (plan_eval_core.CutRetry.with_system): upstream's system message stays first and untouched, the
    user turn untouched after it. State is keyed by the identity of the messages list built once per
    row, never by text."""

    def __init__(self, ceiling, retry_ceiling, force_prompt, answer_max):
        self.ceiling, self.retry_ceiling = ceiling, retry_ceiling
        self.force_prompt, self.answer_max = force_prompt, answer_max
        self._local = threading.local()

    @staticmethod
    def with_system(messages, text):
        """After the shared system message, before the shared user message: those stay untouched."""
        return messages[:1] + [{"role": "system", "content": text}] + messages[1:]

    def config(self, **forced_extra):
        """The keys this adds to the runner's extra_config — on every row's `config`."""
        return {"prompt_ceiling": self.ceiling,
                "cut_retry": {"prompt": self.retry_ceiling, "when": "the first call ends at length"},
                "forced_answer": dict({"prompt": self.force_prompt, "max_tokens": self.answer_max,
                                       "when": "the second call also ends at length, with text to "
                                               "hand back"}, **forced_extra)}

    def __call__(self, messages, call, model=""):
        kept = getattr(self._local, "kept", None)
        if kept is None:
            kept = self._local.kept = {}
        if kept.get("messages") is not messages:
            kept.clear()
            kept["messages"] = messages
        if "first" not in kept:
            started = time.time()
            answer, handback, meta = call(self.with_system(messages, self.ceiling), "first")
            meta.pop("reasoning_chars", None)
            if meta.get("finish_reason") != "length":
                return answer, meta
            kept["first"] = (answer, meta, round(time.time() - started, 2))
            print(f"[{model}] reply reached the cap ({meta.get('completion_tokens')} tokens): "
                  f"called again with the retry ceiling", flush=True)
            rearm_call_timeout()
        first_text, first_meta, first_latency = kept["first"]
        marks = {"cut_retry": True,
                 "first_finish_reason": first_meta.get("finish_reason"),
                 "first_completion_tokens": first_meta.get("completion_tokens"),
                 "first_reasoning_tokens": first_meta.get("reasoning_tokens"),
                 "first_latency_s": first_latency,
                 "first_response": first_text}
        retry_sent = self.with_system(messages, self.retry_ceiling)
        if "retry" not in kept:
            started = time.time()
            answer, handback, meta = call(retry_sent, "retry")
            meta.pop("reasoning_chars", None)
            retry_latency = round(time.time() - started, 2)
            if meta.get("finish_reason") != "length" or not handback.strip():
                out = dict(meta, **_usage_sum([first_meta, meta]), **marks,
                           retry_latency_s=retry_latency)
                print(f"[{model}] retry: {meta.get('completion_tokens')} tokens, "
                      f"finish={meta.get('finish_reason')}", flush=True)
                return answer, out
            kept["retry"] = (answer, handback, meta, retry_latency)
            print(f"[{model}] retry reached the cap too ({meta.get('completion_tokens')} tokens): "
                  f"forced answer", flush=True)
            rearm_call_timeout()
        retry_text, retry_handback, retry_meta, retry_latency = kept["retry"]
        started = time.time()
        answer, _, meta = call(retry_sent + [{"role": "assistant", "content": retry_handback},
                                             {"role": "user", "content": self.force_prompt}],
                               "forced")
        reasoning_chars = meta.pop("reasoning_chars", 0) or 0
        out = dict(meta, **_usage_sum([first_meta, retry_meta, meta]), **marks)
        out.update(retry_finish_reason=retry_meta.get("finish_reason"),
                   retry_completion_tokens=retry_meta.get("completion_tokens"),
                   retry_reasoning_tokens=retry_meta.get("reasoning_tokens"),
                   retry_latency_s=retry_latency,
                   retry_response=retry_text,
                   forced_latency_s=round(time.time() - started, 2),
                   forced_answer=True,
                   forced_finish_reason=meta.get("finish_reason"),
                   forced_completion_tokens=meta.get("completion_tokens"),
                   forced_reasoning_tokens=meta.get("reasoning_tokens"),
                   forced_reasoning_chars=reasoning_chars)
        print(f"[{model}] forced answer: {meta.get('completion_tokens')} tokens, "
              f"finish={meta.get('finish_reason')}, reasoning {reasoning_chars} chars", flush=True)
        return answer, out


# ---------------------------------------------------------------- rows, checkpoint, files

CUMULATIVE_KEYS = ("billed_prompt_tokens", "billed_completion_tokens", "billed_reasoning_tokens",
                   "attempts_without_usage", "billed_cost", "billed_estimated_cost")
_HEAD = ["qid", "task", "stratum", "lang"]
_ITEM = {"EA": ["category", "question_type", "label", "answer", "answer_text"],
         "EU": ["coarse_category", "finegrained_category", "emo_label", "emo_answer",
                "emo_answer_text", "cause_label", "cause_answer", "cause_answer_text"]}
_TAIL = ["parse_ok", "score", "failed", "scenario", "subject", "model_response", "reasoning_visible",
         "prompt_tokens", "completion_tokens", "reasoning_tokens", "billed_prompt_tokens",
         "billed_completion_tokens", "billed_reasoning_tokens", "billed_cost",
         "billed_estimated_cost", "attempts_without_usage", "latency_s", "finish_reason",
         "n_attempts", "prior_n_attempts", "prior_failed_runs", "resumed_after_failure",
         "served_model", "system_fingerprint", "backend", "last_call_cost",
         "last_call_estimated_cost", "reasoning_chars", "think_tag_calls", "halted", "cut_retry",
         "forced_answer", "fallback", "use_cot", "use_cot_source", "seed", "temperature", "sample",
         "ts", "config"]
SAMPLE_FIELDS = {task: _HEAD + _ITEM[task] + _TAIL for task in TASKS}


def sample_out_dir(model_dir, sample, smoke=False):
    """`results_sample10/`, or `smoke_sample10/` for a --limit run — never `results/`: a shared
    checkpoint would make resume skip or mix rows (sample10-plan.md § Rules)."""
    return os.path.join(model_dir, ("smoke_" if smoke else "results_") + sample)


def _atomic_write(path, write):
    tmp = f"{path}.tmp.{socket.gethostname()}.{os.getpid()}"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        write(fh)
    os.replace(tmp, path)


def _save_jsonl(path, rows, order):
    def write(fh):
        for r in sorted(rows, key=lambda x: order.get(x["qid"], len(order))):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    _atomic_write(path, write)


def sample_row(task, item, text, meta, config, sample):
    """One row. A failed call is a row too — `failed: true`, empty response, `parse_ok: false`, scored
    0 and counted — never dropped, so it stays in the reliability rate."""
    row = {"qid": str(item["qid"]), "task": task, "stratum": stratum_of(task, item), "lang": "en"}
    row.update(item_fields(task, item, parse_json(text) if text else None))
    row.update(scenario=item["scenario"], subject=item["subject"], model_response=text,
               failed=not text)
    row["score"] = score(task, row)
    for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens") + CUMULATIVE_KEYS + (
            "latency_s", "finish_reason", "n_attempts", "served_model", "reasoning_chars",
            "think_tag_calls", "halted"):
        row[key] = meta.get(key)
    # this row's first run; fold_history fills these when a resubmit replaces an earlier run
    row.update(prior_n_attempts=0, prior_failed_runs=0, resumed_after_failure=False)
    for key, value in meta.items():          # backend, last_call_*, CutRetry's marks, fallback, reasoning
        if key != "think_tag":               # the last call's; think_tag_calls is the row's
            row.setdefault(key, value)
    params = config.get("params") or {}
    row.update(use_cot=config.get("use_cot"), use_cot_source=config.get("use_cot_source"),
               seed=params.get("seed"), temperature=params.get("temperature"), sample=sample,
               ts=time.strftime("%Y-%m-%dT%H:%M:%S"), config=config)
    return row


def fold_history(new, old):
    """`new` replaces `old`, a stored row that failed or stayed cut at the cap. The bill becomes
    cumulative over every run; `n_attempts` stays this run's, `prior_*` hold the earlier runs'."""
    new = dict(new)
    for key in CUMULATIVE_KEYS:
        new[key] = _add(new.get(key), old.get(key))
    new["prior_n_attempts"] = (old.get("prior_n_attempts") or 0) + (old.get("n_attempts") or 0)
    new["prior_failed_runs"] = (old.get("prior_failed_runs") or 0) + 1
    new["resumed_after_failure"] = True
    return new


def load_sample_checkpoint(path, config, cut_retry=False):
    """(done, held) by qid — or a refusal if the stored config differs: resuming across a change puts
    two configurations in one result set. `held` are the rows to call again: a failed row, and under a
    CutRetry config a row still cut at the cap. They stay in the file until a new row replaces them."""
    if not os.path.exists(path):
        return {}, {}
    done, held, failed = {}, {}, {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("config") != config:
                stored = r.get("config") or {}
                stored = stored if isinstance(stored, dict) else {"<legacy string>": stored}
                diff = {k: (config.get(k), stored.get(k)) for k in set(config) | set(stored)
                        if config.get(k) != stored.get(k)}
                raise SystemExit(f"{path}\n  refusing to resume: stored rows ran under a different "
                                 f"config.\n  (wanted, stored): {diff}\n  Archive the directory "
                                 f"to a timestamped name and start clean.")
            qid = str(r["qid"])
            if not str(r.get("model_response", "")).strip():
                failed[qid] = r
            elif cut_retry and is_cut(r):
                held[qid] = r
            else:
                done[qid] = r
    if done or held or failed:
        print(f"  resume {os.path.basename(path)}: {len(done)} done, {len(failed)} failed row(s) to "
              f"retry" + (f", {len(held)} cut at the cap to call again" if held else ""), flush=True)
    return done, {**failed, **held}


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def _sum_ints(rows, key):
    parts = [r.get(key) for r in rows if isinstance(r.get(key), int) and not isinstance(r.get(key), bool)]
    return sum(parts) if parts else ""


def _sum_nums(rows, key):
    parts = [r.get(key) for r in rows if isinstance(r.get(key), (int, float))
             and not isinstance(r.get(key), bool)]
    return round(sum(parts), 8) if parts else ""


def thinking_signal(row):
    """Reasoning came back with the reply: text, a reasoning token count, or inline `<think>` tags, on
    any call of the row. On a model run with thinking off (Qwen, Gemma) any at all means it came back on."""
    return ((row.get("reasoning_chars") or 0) > 0 or (row.get("reasoning_tokens") or 0) > 0
            or (row.get("billed_reasoning_tokens") or 0) > 0
            or (row.get("think_tag_calls") or 0) > 0
            or bool(THINK_TAG.search(str(row.get("model_response") or ""))))


def summarise(model_id, task, stratum, rows, N, expected):
    n = len(rows)
    scored = sum(r["score"] for r in rows)
    lat = sorted(r["latency_s"] for r in rows if isinstance(r.get("latency_s"), (int, float)))
    return {"model": model_id, "task": task, "stratum": stratum, "N": N, "n": n, "expected": expected,
            "score_sum": scored, "accuracy": round(scored / n, 4) if n else "",
            "failed": sum(1 for r in rows if r.get("failed")),
            "parse_fail": sum(1 for r in rows if not r.get("parse_ok")),
            "finish_length": sum(1 for r in rows if r.get("finish_reason") == "length"),
            "cut_retry": sum(1 for r in rows if r.get("cut_retry")),
            "forced_answer": sum(1 for r in rows if r.get("forced_answer")),
            "retried_rows": sum(1 for r in rows if (r.get("n_attempts") or 1) > 1),
            "prompt_tokens": _sum_ints(rows, "prompt_tokens"),
            "completion_tokens": _sum_ints(rows, "completion_tokens"),
            "reasoning_tokens": _sum_ints(rows, "reasoning_tokens"),
            "billed_prompt_tokens": _sum_ints(rows, "billed_prompt_tokens"),
            "billed_completion_tokens": _sum_ints(rows, "billed_completion_tokens"),
            "billed_reasoning_tokens": _sum_ints(rows, "billed_reasoning_tokens"),
            "billed_cost": _sum_nums(rows, "billed_cost"),
            "billed_estimated_cost": _sum_nums(rows, "billed_estimated_cost"),
            "attempts_without_usage": _sum_ints(rows, "attempts_without_usage"),
            "resumed_after_failure": sum(1 for r in rows if r.get("resumed_after_failure")),
            "rows_with_reasoning": sum(1 for r in rows if thinking_signal(r)),
            "latency_s_median": lat[len(lat) // 2] if lat else "",
            "configs": len({json.dumps(r.get("config"), sort_keys=True) for r in rows}),
            "scorer": SCORER_VERSION}


def write_sample_task(out_dir, task, model_id, records, order, sizes, limit=0):
    """<task>/<slug>_en.jsonl, .csv and _en_overall.csv — the legacy names, one row per stratum plus
    `Overall`. These are the SAMPLE's plain accuracies; the scaled estimate is sample10_report.py's."""
    d = os.path.join(out_dir, task)
    os.makedirs(d, exist_ok=True)
    slug = model_slug(model_id)
    records = sorted(records, key=lambda r: order.get(r["qid"], len(order)))
    _save_jsonl(os.path.join(d, f"{slug}_en.jsonl"), records, order)
    fields = SAMPLE_FIELDS[task]

    def write_rows(fh):
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow({k: _csv_value(r.get(k)) for k in fields})
    _atomic_write(os.path.join(d, f"{slug}_en.csv"), write_rows)
    summaries = []
    for stratum in sorted(s for s in sizes if s.startswith(task + "/")):
        rows = [r for r in records if r["stratum"] == stratum]
        expected = sizes[stratum]["n"] if not limit else None
        summaries.append(summarise(model_id, task, stratum, rows, sizes[stratum]["N"], expected))
    overall = summarise(model_id, task, "Overall", records,
                        sum(sizes[s]["N"] for s in sizes if s.startswith(task + "/")),
                        len(order) if not limit else None)

    def write_overall(fh):
        w = csv.DictWriter(fh, fieldnames=list(overall))
        w.writeheader()
        for s in summaries + [overall]:
            w.writerow({k: _csv_value(v) for k, v in s.items()})
    _atomic_write(os.path.join(d, f"{slug}_en_overall.csv"), write_overall)
    return overall


# ---------------------------------------------------------------- the sample loop


def run_sample_tasks(model_dir, model_id, once, config, sample, by_task, sizes, tasks, use_cot,
                     limit=0, save_every=1, sleep=0.0):
    """`once(messages) -> (text, meta)`, called serially in the main thread. Returns every row held."""
    if save_every < 1:
        raise SystemExit(f"--save-every must be at least 1, got {save_every}")
    smoke = bool(limit)
    out_dir = sample_out_dir(model_dir, sample, smoke)
    slug = model_slug(model_id)
    cut_retry = "forced_answer" in config
    if config.get("forbid_thinking") and not smoke:
        # A stored row of this run that already shows thinking means the config is known wrong: stop
        # BEFORE calling any row. Rows under another config are refused by load_sample_checkpoint.
        for task in tasks:
            path = os.path.join(out_dir, task, f"{slug}_en.jsonl")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            row = json.loads(line)
                            if row.get("config") == config and thinking_signal(row):
                                print(f"[{task}] a stored row already shows thinking: stopping "
                                      f"before any call", flush=True)
                                halt_on_thinking(row, model_id, model_dir)
    every_row = []
    for task in tasks:
        items = {r["qid"]: r for r in load_task(task)}
        ids = by_task[task][:limit] if limit else by_task[task]
        if limit:
            print(f"[{task}] --limit {limit}: smoke test, not a run", flush=True)
        order = {q: k for k, q in enumerate(ids)}
        tdir = os.path.join(out_dir, task)
        os.makedirs(tdir, exist_ok=True)
        path = os.path.join(tdir, f"{slug}_en.jsonl")
        done, held = ({}, {}) if smoke else load_sample_checkpoint(path, config, cut_retry)
        foreign = (set(done) | set(held)) - set(ids)
        if foreign:
            raise SystemExit(f"{path}\n  holds {len(foreign)} row(s) not in this sample (first: "
                             f"{sorted(foreign)[0]}). Saving would drop them; archive the file first.")
        records = [done[q] for q in ids if q in done]
        todo = [q for q in ids if q not in done]
        print(f"[{task}] {len(ids)} sampled item(s), {len(todo)} to call -> {path}", flush=True)

        def to_save():
            have = {r["qid"] for r in records}
            return records + [r for q, r in held.items() if q not in have]

        try:
            for k, qid in enumerate(todo, 1):
                item = items[qid]
                messages = build_messages(task, item, use_cot)   # once per row: CutRetry keys on it
                prior = held.get(qid)
                text, meta = None, None
                _LEDGER.last = None
                n_before = len(records)
                try:
                    text, meta = call_with_retries(once, messages, model_id, model_dir)
                    row = sample_row(task, item, text, meta, config, sample)
                    if prior is not None:
                        row = fold_history(row, prior)
                    records.append(row)
                    held.pop(qid, None)
                except BaseException as stop:
                    # SIGTERM, or a billing/quota/malformed halt, stopped this row. Its calls were
                    # billed, so the row is written before the stop goes on (the finally saves it).
                    if len(records) == n_before:
                        recovered = meta if meta is not None else halted_meta(stop)
                        if recovered is not None:
                            row = sample_row(task, item, text or "", recovered, config, sample)
                            records.append(fold_history(row, prior) if prior is not None else row)
                            held.pop(qid, None)
                    raise
                note_outcome(not row["failed"], model_id, model_dir)
                if config.get("forbid_thinking") and thinking_signal(row):
                    halt_on_thinking(row, model_id, model_dir)     # saved by the finally below
                if k % save_every == 0:
                    _save_jsonl(path, to_save(), order)
                    print(f"  [{task}] {len(records)}/{len(ids)}", flush=True)
                if text and sleep:
                    time.sleep(sleep)
        finally:
            _save_jsonl(path, to_save(), order)
        rows = to_save()
        s = write_sample_task(out_dir, task, model_id, rows, order, sizes, limit)
        every_row.extend(rows)
        print(f"{task}: {s['accuracy']}  (n={s['n']}/{len(ids)}, failed={s['failed']}, "
              f"parse_fail={s['parse_fail']}, length={s['finish_length']})", flush=True)
    return out_dir, every_row


# ---------------------------------------------------------------- CLI shared by every runner


def sample_parser(description, default_model):
    import argparse
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--model", default=default_model,
                    help="model id; it is BOTH what is called and what the result files are named "
                         "after, so a copied folder cannot relabel another model's numbers")
    ap.add_argument("--task", default="all", choices=["all", "EU", "EA"])
    ap.add_argument("--sample", default="sample10", choices=sorted(SAMPLES),
                    help="the items of <sample>.json, written to results_<sample>/ — never results/")
    ap.add_argument("--limit", type=int, default=0,
                    help="first N sampled items of each task, written to smoke_<sample>/ — a smoke "
                         "test, not a run")
    # 1, not 20: 41 rows cost nothing to rewrite, and on Quest scancel has never triggered the SIGTERM
    # final save (quest-cluster.md), so a row is only safe once a periodic save has written it.
    ap.add_argument("--save-every", dest="save_every", type=int, default=1)
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds after each answered call")
    # Deliberately no default (model-parameters.md rule 3): read from upstream's README at run time.
    ap.add_argument("--use-cot", dest="use_cot", action="store_true", default=None,
                    help="force upstream's opt-in visible-reasoning branch (src/main.py:32)")
    ap.add_argument("--no-use-cot", dest="use_cot", action="store_false",
                    help="force the non-CoT branch")
    return ap


def run_sample(args, *, model_dir, client, once, wanted, fixed=None, required=None,
               call_timeout=300, extra_config=None, forbid_thinking=False):
    """`once(messages, model, params) -> (text, meta)`. Returns the exit code: 0 clean; 1 if a row failed
    or is still cut at the cap (resubmit — resume retries exactly those); 2 if a forced answer reasoned
    again or filled its own cap (read them before scoring); 3 if `forbid_thinking` and a row's calls
    came back with reasoning. The highest applicable code wins."""
    global HARD_CALL_TIMEOUT, MARKER_PREFIX
    if args.save_every < 1:
        raise SystemExit(f"--save-every must be at least 1, got {args.save_every}")
    tasks = list(TASKS) if args.task == "all" else [args.task]
    by_task, sizes, sample_sha1 = load_sample(args.sample)
    if args.use_cot is None:
        use_cot, source = reasoning_visibility.resolve(ROOT)
        source = "README " + source
    else:
        use_cot, source = args.use_cot, ("--use-cot" if args.use_cot else "--no-use-cot")
    print(f"visible reasoning: use_cot={use_cot}  ({source})", flush=True)
    smoke = bool(args.limit)
    HARD_CALL_TIMEOUT = int(call_timeout)
    MARKER_PREFIX = ("smoke_" if smoke else "") + f"{args.sample}_"
    # SLURM ends a job at its wall clock (and on scancel) with SIGTERM, whose default kills the process
    # without running `finally`; as SystemExit, the last save happens — when the signal is delivered.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))
    clear_stale_halt_markers(model_dir)
    print(f"negotiating parameter surface for {args.model} ...", flush=True)
    params, notes = negotiate_pinned(client, args.model, wanted, model_dir, fixed=fixed,
                                     required=required)
    print(f"  accepted: {params}" + (f"  [{'; '.join(notes)}]" if notes else ""), flush=True)
    config = json.loads(json.dumps(dict(extra_config or {}, model=args.model, params=params,
                                        fixed=fixed or {}, sample=args.sample,
                                        sample_sha1=sample_sha1,
                                        prompt_fingerprint=prompt_fingerprint(use_cot),
                                        use_cot=use_cot, use_cot_source=source,
                                        **({"forbid_thinking": True} if forbid_thinking else {})),
                                   sort_keys=True))
    out_dir = sample_out_dir(model_dir, args.sample, smoke)
    os.makedirs(out_dir, exist_ok=True)
    _atomic_write(os.path.join(out_dir, f"{model_slug(args.model)}_negotiated_params.json"),
                  lambda fh: json.dump({"asked": wanted, "accepted": params, "notes": notes,
                                        "config": config}, fh, indent=2))
    print(f"{args.model}: sample={args.sample} tasks={tasks} -> {out_dir}", flush=True)
    started = time.time()
    rows = []
    try:
        _, rows = run_sample_tasks(model_dir, args.model, lambda m: once(m, args.model, params),
                                   config, args.sample, by_task, sizes, tasks, use_cot,
                                   limit=args.limit, save_every=args.save_every, sleep=args.sleep)
    finally:
        print(f"\ncalls: {STATS}  elapsed {time.time() - started:.0f}s", flush=True)
    code = 0
    still = [r for r in rows if is_cut(r)] if "forced_answer" in config else []
    failed = [r for r in rows if r.get("failed")]
    if still or failed:
        first = (failed or still)[0]
        print(f"\n{len(failed)} failed and {len(still)} cut row(s) — resubmit: resume calls exactly "
              f"those. First: {first['task']}#{first['qid']}", flush=True)
        code = 1
    odd = [r for r in rows if r.get("forced_answer")
           and (r.get("finish_reason") == "length" or forced_reasoned(r))]
    if odd:
        print(f"\nSTOP: {len(odd)} forced answer(s) filled their own cap or reasoned again — read "
              f"them before scoring. First: {odd[0]['task']}#{odd[0]['qid']}", flush=True)
        code = 2
    thinking = [r for r in rows if thinking_signal(r)] if forbid_thinking else []
    if thinking:
        first = thinking[0]
        print(f"\nSTOP: THINKING CAME BACK ON — {len(thinking)} row(s) came back with reasoning on a "
              f"model run with thinking off. First: {first['task']}#{first['qid']} "
              f"(reasoning_chars={first.get('reasoning_chars')}, "
              f"reasoning_tokens={first.get('reasoning_tokens')})", flush=True)
        code = 3
    return code
