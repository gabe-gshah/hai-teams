"""Shared objective evaluator for the six NegotiationToM model runners."""

import argparse
import collections
import glob
import hashlib
import json
import os
import random
import re
import signal
import sys
import time

import pandas as pd
from sklearn.metrics import f1_score


# Per-1M-token USD prices, filled in by whoever runs the pilot. Left empty on purpose so the
# pilot never reports an invented cost — with no entry it reports token counts only.
PRICE_PER_1M = {
    # "gpt-4o-mini": {"in": 0.0, "out": 0.0},
}

# Runtime counters, reported by the pilot. Runners update these through record_* below.
#
# The three list-valued entries exist because a *sum* cannot size a budget. `completion_tokens`
# alone gives a mean, and setting max_tokens from a mean truncates roughly half the calls — the
# failure mode already recorded for Gemini, where "a 256 cap once truncated the JSON mid-object".
# Sizing needs the tail, so keep every observation and report percentiles.
STATS = {
    "calls": 0, "empty": 0, "errors": 0, "parse_fail": 0,
    "prompt_tokens": 0, "completion_tokens": 0, "usage_seen": 0,
    "completion_lengths": [],   # billed output tokens, one entry per response that reported usage
    "call_seconds": [],         # wall-clock of each call that returned, hangs excluded
    "truncated": 0,             # responses cut off by max_tokens (finish_reason == "length")
    "timeouts": 0,              # calls killed by the SIGALRM watchdog, i.e. that never returned
    # Total wall clock inside guarded_call, back-off and hangs included. Throughput MUST come from
    # this and never from call_seconds: that list deliberately excludes deliberate waiting so the
    # latency percentiles can size the ceiling, and dividing rows by it overstates rows/min by
    # exactly the time the run spent backing off. That error is not a constant — back-off grows
    # with rate limiting, which grows with shard count, so it inflates most at the highest rung and
    # would bias a concurrency ladder toward "more shards help".
    "wall_seconds": 0.0,
    # Counts responses whose finish_reason the runner actually passed in. Without this,
    # "truncated: 0" is ambiguous: five of the six runners still call record_call(*usage_from(r))
    # and never supply a finish_reason, so their zero means "never looked", not "looked and found
    # none". Reporting never-looked as a measured zero is how a truncating run gets a clean bill —
    # and Gemini is the model whose history is "a 256 cap truncated the JSON mid-object".
    "finish_reason_seen": 0,
}


# Per-row usage: the fields of .claude/references/evaluation-criteria.md § Per-row fields. STATS is
# run-level, and a run-level sum gives neither a cost per correct answer nor a per-item comparison.
# These are the same events kept for the one row in flight: call_and_parse resets it, the record_*
# calls below fill it, and each run_* merges row_meta() into the row it writes. Every API request
# ends in exactly one of record_call / record_usage / record_error, so counting them is n_attempts.
# A runner that passes no latency_s or reasoning_tokens leaves those None — not measured, which is
# not the same as zero. Outside a row (the negotiate probe, the measure_* scripts) nothing is kept.
#
# Opt-in, by enable_row_fields(). The runners written before 2026-10-12 leave the openai SDK's own
# retries on, so their n_attempts would undercount by every hidden retry while looking measured
# (script-skeleton.md §4). Rows from a runner that has not opted in carry no fields at all, which is
# what evaluation-criteria.md asks of a run made before its runner was updated.
_ROW = {}
_ROW_FIELDS = [False]
# The 5% sample rerun's extra row fields (enable_sample_fields, below). Off unless a sample runner
# turns it on, so every row an older runner writes keeps exactly the keys it always had.
_SAMPLE = {"on": False, "constant": {}}


def enable_row_fields():
    _ROW_FIELDS[0] = True


def row_meta_reset():
    _ROW.clear()
    if not _ROW_FIELDS[0]:
        return
    _ROW.update({"prompt_tokens": None, "completion_tokens": None, "reasoning_tokens": None,
                 "latency_s": None, "finish_reason": None, "n_attempts": 0})
    if _SAMPLE["on"]:
        _ROW.update(dict(SAMPLE_ROW_DEFAULTS))


def _row_add(prompt_tokens, completion_tokens, usage_seen, finish_reason, reasoning_tokens,
             latency_s):
    if not _ROW:
        return
    _ROW["n_attempts"] += 1
    # Summed over every call the row spent — empty retries and parse re-calls are billed too, so
    # the sum is what the row cost.
    if usage_seen:
        _ROW["prompt_tokens"] = (_ROW["prompt_tokens"] or 0) + (prompt_tokens or 0)
        _ROW["completion_tokens"] = (_ROW["completion_tokens"] or 0) + (completion_tokens or 0)
    if reasoning_tokens is not None:
        _ROW["reasoning_tokens"] = (_ROW["reasoning_tokens"] or 0) + reasoning_tokens
    if finish_reason is not None:
        _ROW["finish_reason"] = finish_reason
    if latency_s is not None:
        _ROW["latency_s"] = latency_s


def row_meta(pred, raw=None):
    """The row's usage fields plus parse_ok, then cleared so the next row starts empty.

    `raw` is read only for a sample run, whose rows also say `failed` (no response at all — every
    attempt failed), when they were written, and the run's constants (sample tag, seed)."""
    if not _ROW_FIELDS[0]:
        return {}
    meta = dict(_ROW)
    meta["parse_ok"] = isinstance(pred, dict)
    if _SAMPLE["on"]:
        meta["failed"] = int(not (raw or "").strip())
        meta["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        meta.update(_SAMPLE["constant"])
    _ROW.clear()
    return meta


def reasoning_from(response):
    """Hidden reasoning tokens where the provider reports them; None where it does not."""
    usage = getattr(response, "usage", None) or getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    details = getattr(usage, "completion_tokens_details", None)
    if isinstance(details, dict):
        value = details.get("reasoning_tokens")
    else:
        value = getattr(details, "reasoning_tokens", None)
    if value is None:
        value = getattr(usage, "thoughts_token_count", None)      # google-genai
    return value


def record_call(prompt_tokens=0, completion_tokens=0, usage_seen=False, finish_reason=None,
                reasoning_tokens=None, latency_s=None):
    """Called by each runner after a successful API call.

    `finish_reason` is optional and defaults to None so the six existing runners, which call this
    as `record_call(*usage_from(response))`, keep working untouched. Pass it to make truncation
    visible: a response cut off at max_tokens is otherwise indistinguishable from a wrong answer,
    which is how a too-tight budget silently lowers a score.

    `reasoning_tokens` and `latency_s` feed only the per-row fields. latency_s is the successful
    request alone, timed by the runner around create() — back-off and pacing sleeps excluded.
    """
    _row_add(prompt_tokens, completion_tokens, usage_seen, finish_reason, reasoning_tokens,
             latency_s)
    STATS["calls"] += 1
    STATS["prompt_tokens"] += prompt_tokens or 0
    STATS["completion_tokens"] += completion_tokens or 0
    if usage_seen:
        STATS["usage_seen"] += 1
        STATS["completion_lengths"].append(completion_tokens or 0)
    if finish_reason is not None:
        STATS["finish_reason_seen"] += 1
        if finish_reason == "length":
            STATS["truncated"] += 1


def record_usage(prompt_tokens=0, completion_tokens=0, usage_seen=False, finish_reason=None,
                 reasoning_tokens=None):
    """Record billed tokens from an API response that did not yield a usable answer.

    Empty responses are especially expensive for reasoning models: Qwen can consume its entire
    output budget and return empty content. They must count toward cost without being reported as
    successful calls.
    """
    # No latency here: latency_s is the successful call's, and an empty body is not one.
    _row_add(prompt_tokens, completion_tokens, usage_seen, finish_reason, reasoning_tokens, None)
    STATS["prompt_tokens"] += prompt_tokens or 0
    STATS["completion_tokens"] += completion_tokens or 0
    if usage_seen:
        STATS["usage_seen"] += 1
        STATS["completion_lengths"].append(completion_tokens or 0)
    if finish_reason is not None:
        STATS["finish_reason_seen"] += 1
        if finish_reason == "length":
            STATS["truncated"] += 1


def finish_reason_from(response):
    """Best-effort finish_reason, normalised to lowercase. SDKs disagree on the shape."""
    try:
        choice = response.choices[0]
    except (AttributeError, IndexError, TypeError):
        candidates = getattr(response, "candidates", None)
        if not candidates:
            return None
        reason = getattr(candidates[0], "finish_reason", None)
        name = getattr(reason, "name", None) or str(reason or "")
        # Gemini spells the same state MAX_TOKENS; normalise to the OpenAI wording.
        return "length" if name.upper() in ("MAX_TOKENS", "LENGTH") else name.lower() or None
    reason = getattr(choice, "finish_reason", None) or getattr(choice, "stop_reason", None)
    if reason is None:
        return None
    name = getattr(reason, "name", None) or str(reason)
    name = name.lower()
    # Anthropic-style wording for the same state.
    return "length" if name in ("max_tokens", "length") else name


def percentiles(values):
    """median / p90 / p99 / max of a list, or None if it is empty. No numpy dependency needed."""
    if not values:
        return None
    ordered = sorted(values)
    def at(q):
        return ordered[min(len(ordered) - 1, int(q * len(ordered)))]
    return {"median": at(0.50), "p90": at(0.90), "p99": at(0.99), "max": ordered[-1],
            "n": len(ordered)}


def record_empty():
    STATS["empty"] += 1


def record_error():
    if _ROW:
        _ROW["n_attempts"] += 1
        if "attempts_without_usage" in _ROW:      # a sample row only: an exception bills nothing we see
            _ROW["attempts_without_usage"] += 1
    STATS["errors"] += 1


# A run in which every call fails should stop, not spend hours producing empty rows that look like
# a completed job. Grok's credits ran out mid-run and the job carried on for five more hours, wrote
# 9,378 empty rows, and exited COMPLETED with 0:0 — Belief_EM 0.0 was an unpaid invoice, not a
# result. Nothing in the pipeline noticed.
#
# Two separate mechanisms, because the two failures are not alike:
#
#   * A billing refusal is deterministic and clears only when a human tops the account up. Retrying
#     it is pure waste, so `halt_on_billing` stops at the FIRST one — zero tolerance.
#   * An unknown failure (outage, network, a model emitting garbage) might pass on the next item, so
#     it gets a consecutive-failure budget. 40 was too generous: at ~16s per failed item that is
#     ~11 minutes and 120 API calls. 10 costs under 3 minutes, and aborting is nearly free because
#     the checkpoint means a resubmit resumes exactly where it stopped.
CONSECUTIVE_FAILURE_LIMIT = 10
_consecutive_failures = 0

# The consecutive counter only catches a provider that fails *continuously*. A rolling window is
# what catches one that fails intermittently — the shape that produces a full-length result set
# quietly stuffed with zeros. 50% of the last 50 items is far above any healthy run measured here
# (Qwen's fixed pilot: 0 of 1,121) and far below the rates that ruined the xAI and Gemini runs.
FAILURE_WINDOW = 50
FAILURE_WINDOW_LIMIT = 0.5
_recent_outcomes = collections.deque(maxlen=FAILURE_WINDOW)

# Only wordings that unambiguously mean *money*.
#
# The bare word "billing" is deliberately NOT here, and that is the whole subtlety. Gemini's
# ordinary rate limit reads:
#
#   429 RESOURCE_EXHAUSTED. You exceeded your current quota, please check your plan and billing
#   details.
#
# It mentions billing while being a throughput limit that clears on its own — matching it would
# hard-stop a perfectly healthy run. OpenAI's genuine billing refusal is *also* a 429, so the
# status code cannot separate them either. Only the provider-specific tokens below can.
BILLING_SIGNATURES = (
    "insufficient_quota",          # OpenAI — billing, despite arriving as a 429
    "insufficient balance",        # DeepSeek
    "insufficient credits",        # Together
    "out of credits",              # Together
    "monthly budget",              # Together
    "used all available credits",  # xAI
    "spending limit",              # xAI
    "credit balance",
    "payment required",
    "arrears",
    # OpenRouter, added 2026-09-11 after a live probe. Its 402 reads "This request requires more
    # credits, or fewer max_tokens. You requested up to 8192 tokens, but can only afford 8119" —
    # which matched NONE of the signatures above, so halt_on_billing returned and the run would
    # have retried a permanent refusal for hours. That is the xAI failure exactly (9,378 empty
    # rows, job COMPLETED 0:0), and it has already happened once on this provider: MMLU's
    # OpenRouter Gemini run has 2,188 empty rows from the same 402.
    #
    # "openrouter_credits" is the metadata limit_source and is money-only. "requires more credits"
    # and "afford" are the human wording. None can be produced by a throughput limit, which is the
    # property every entry in this tuple must have.
    "requires more credits",
    "openrouter_credits",
    "but can only afford",
    # DeepInfra's 402, added 2026-11-30 before this core's first DeepInfra run (the sample rerun):
    # "You need positive balance to do inference. Please add balance manually or setup top-up". It
    # matched nothing above, so PlanBench's Qwen met it on 2026-11-15 and wrote rows empty until
    # FAILURE_HALT (provider-gotchas.md). Money-only wording, like every entry here.
    "positive balance",
)

# Throughput limits, kept for documentation and for `retry_delay`. They are deliberately NOT used to
# veto a billing match any more, and removing that veto was a correctness fix, not a simplification.
#
# The veto existed only to stop the bare word "billing" matching Gemini's rate-limit boilerplate
# ("check your plan and billing details"). Once that word was dropped from BILLING_SIGNATURES, none
# of the messages below match a billing signature on their own, so the veto protected nothing — but
# it did break the provider it was written for. xai_sdk raises grpc errors unwrapped, and grpc's
# str() always embeds `status = StatusCode.<CODE>`; a credit refusal arriving as RESOURCE_EXHAUSTED
# or UNAVAILABLE would have been vetoed before "used all available credits" was ever tested,
# reproducing the eight-hour, 9,378-empty-row incident exactly.
TRANSIENT_SIGNATURES = (
    "resource_exhausted",
    "rate limit",
    "rate_limit",
    "requests per day",
    "requests per minute",
    "please retry",
    "try again",
    "503",
    "unavailable",
    "overloaded",
)


# A daily cap is neither of the above: no human has to pay anything, but it will not clear for
# hours, so retrying is as useless as retrying a billing refusal. Gemini's cap is 10,000
# requests/day for gemini-2.5-flash while one full run needs 14,138 — the run cannot finish in a
# day at that tier, and once the cap hit, the remaining items failed three times each and were
# written as 1,963 empty rows instead of being left for tomorrow.
DAILY_QUOTA_SIGNATURES = (
    "per_model_per_day",
    "requests per day",
    "requests_per_day",
    "per day",
    "daily limit",
    "daily quota",
)

# Wording alone cannot separate a daily cap from an ordinary rolling-window limit — both say
# "requests per day". OpenAI's healthy RPD throttle reads
#     ... on requests per day (RPD): Limit 10000, Used 10000. Please try again in 8.64s.
# and Gemini's exhausted daily cap reads
#     ... generate_requests_per_model_per_day, limit: 10000. Please retry in 18h7m17s.
# The discriminator is the wait the provider itself asks for: seconds means wait, hours means stop.
# Matching on the phrase alone would hard-stop every healthy GPT run that ever touches its RPD.
DAILY_HALT_THRESHOLD_SECONDS = 600

_RETRY_PHRASE = re.compile(r"(?:try again|retry|available again)\s+in\s+([0-9hms.\s]+)", re.I)
_DURATION_TOKEN = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", re.I)
_UNIT_SECONDS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def retry_after_seconds(error):
    """How long the provider asked us to wait, in seconds, or None if it did not say.

    Handles both shapes seen in practice: a single token ("8.64s", "20ms") and a compound one
    ("18h7m17.167193977s").
    """
    match = _RETRY_PHRASE.search(str(error))
    if not match:
        return None
    total, found = 0.0, False
    for value, unit in _DURATION_TOKEN.findall(match.group(1)):
        total += float(value) * _UNIT_SECONDS[unit.lower()]
        found = True
    return total if found else None


def is_daily_quota_failure(error):
    """True when the provider says the *daily* allowance is gone and will not return soon."""
    if not any(sig in str(error).lower() for sig in DAILY_QUOTA_SIGNATURES):
        return False
    wait = retry_after_seconds(error)
    if wait is None:
        return True  # named a daily cap but gave no ETA; assume it is the cap, not a throttle
    return wait >= DAILY_HALT_THRESHOLD_SECONDS


def is_billing_failure(error):
    """True when the provider is refusing over money rather than over throughput.

    Every signature here names money explicitly, so no transient veto is applied — see the note on
    TRANSIENT_SIGNATURES for why adding one silently disarmed the guard for xAI.
    """
    text = str(error).lower()
    return any(sig in text for sig in BILLING_SIGNATURES)


# run_cli fills this in so the halt paths can name the model and put their marker in the model's own
# folder. Without it `note_outcome` — which has no arguments — could only exit silently, leaving the
# two abort paths with different evidence.
_RUN_CONTEXT = {"model": "unknown", "script_dir": ".", "tag": None}
# THINKING_HALT.txt (a sample run's, halt_thinking) is deliberately NOT here: a new run never clears
# it, and refuses to start while it exists (_check_sample_start) — as in bbh, MMLU and DocVQA.
HALT_MARKERS = ("BILLING_HALT.txt", "QUOTA_HALT.txt", "FAILURE_HALT.txt")
# The kind of the last halt (BILLING, THINKING, ...), for a sample row in flight when it stopped.
_LAST_HALT = [None]


def _marker_name(base):
    """A tagged run's markers carry its tag. Criteria runs share a model folder with the full run;
    an untagged marker from one would read as the other halting, and each run's start-up clearing
    would delete the other's evidence. The tag goes in FRONT (rep1_BILLING_HALT.txt) so every
    marker still ends in _HALT.txt — the glob check-run and the references use."""
    tag = _RUN_CONTEXT["tag"]
    return f"{tag}_{base}" if tag else base


def set_run_context(model, script_dir):
    _RUN_CONTEXT["model"] = model
    _RUN_CONTEXT["script_dir"] = script_dir


def clear_stale_halt_markers(script_dir):
    """Remove markers from a previous run so a fresh start never inherits an old verdict.

    A marker that is never cleared claims a halt that no longer applies, and the next operator (or
    watcher) reads it as current.
    """
    for name in map(_marker_name, HALT_MARKERS):
        path = os.path.join(script_dir, name)
        if os.path.exists(path):
            try:
                os.remove(path)
                print(f"[startup] cleared stale {name}", flush=True)
            except OSError as error:
                print(f"[startup] could not clear {name}: {error}", flush=True)


def _prune_advice():
    """Tell the operator to prune only when rows really were written empty before this halt.

    Saying "nothing needs pruning" unconditionally was wrong: any earlier item that exhausted its
    retries on a *different* error already persisted a row with an empty raw_response and a zero
    score, and `load_checkpoint` would skip it forever on resume.
    """
    if _RUN_CONTEXT["tag"] in SAMPLE_DIRS:
        # prune_failed_rows.py reads results/ only, and a sample run needs no pruning: resume
        # calls its failed and unfinished rows again (load_resumable).
        return ("Resubmit the same command: resume calls the failed and unfinished rows again and "
                "keeps what they cost (prior_*). Do not run prune_failed_rows.py on a sample run.")
    spoiled = STATS["empty"] + STATS["errors"] + STATS["parse_fail"]
    if spoiled:
        return (f"{spoiled} earlier call(s) already failed, so rows may have been written empty — "
                "run prune_failed_rows.py before resubmitting, or resume will skip them forever.")
    return "No failed rows were written before this point, so a plain resume is safe."


def _halt(kind, marker_name, detail, advice, code=None):
    """Write the marker, say why on both streams, then exit. Shared by every abort path. `code` —
    the sample run's THINKING halt only, exit 3 — replaces the message exit (status 1)."""
    _LAST_HALT[0] = kind
    model = _RUN_CONTEXT["model"]
    marker = os.path.join(_RUN_CONTEXT["script_dir"], _marker_name(marker_name))
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(marker, "w") as fh:
            fh.write(f"{stamp}  model={model}  reason={kind}\n{detail}\n\n{advice}\n")
    except OSError as error:
        # Logged, not swallowed: a silent bookkeeping failure is how the last incident stayed
        # invisible. The halt itself still happens.
        print(f"[{model}] could not write {marker}: {error}", flush=True)
    print(f"\n!!! {kind} HALT [{model}] {stamp}\n{detail}\n", file=sys.stderr, flush=True)
    print(f"[{model}] {kind} HALT — stopping immediately, marker at {marker}", flush=True)
    if code is not None:
        print(f"aborting: {model} stopped on {kind.lower()}. {advice}", file=sys.stderr, flush=True)
        raise SystemExit(code)
    raise SystemExit(f"aborting: {model} stopped on {kind.lower()}. {advice}")


def halt_on_billing(error, model, script_dir):
    """Stop at the first unrecoverable refusal, leaving a marker an agent can find without logs.

    Two kinds qualify, and both are pointless to retry:

      * **Billing.** xAI's wording — "has either used all available credits or reached its monthly
        spending limit" — matched neither `insufficient_quota` nor `requests per day`, the only two
        strings every runner checked, so it fell through to the generic retry path and the run
        spent eight hours writing empty rows.
      * **Daily quota.** Gemini's cap is 10,000 requests/day against a 14,138-request run. Once hit
        it returns "Please retry in 18h7m", and every remaining item failed three times in ~15s and
        was written as an empty row. Stopping leaves those items untouched for a resubmit after the
        quota resets, and resume picks them up.
    """
    set_run_context(model, script_dir)
    detail = f"{type(error).__name__}: {error}"
    if is_daily_quota_failure(error):
        _halt("DAILY QUOTA", "QUOTA_HALT.txt", detail,
              "The daily allowance is gone. Wait for the provider's reset window, then resubmit. "
              + _prune_advice())
    if is_billing_failure(error):
        _halt("BILLING", "BILLING_HALT.txt", detail,
              "Top the account up, then resubmit. " + _prune_advice())


def note_outcome(ok):
    """Abort when the provider stops serving — by a run of failures OR by a bad enough rate.

    The consecutive counter alone was not enough, and that gap is the whole reason this function
    was revisited. `record_empty(); continue` in every runner means an HTTP-200-with-empty-body
    never reaches `halt_on_billing`, so this is the only defence on that path — and a counter that
    resets on *any* success never fires against an intermittent failure. At a 50% empty rate the run
    would finish with a perfect 14,138 rows, half of them scored zero, and exit COMPLETED: exactly
    the original incident with a smaller constant.

    The rolling window closes it. It also catches late-onset failure — a quota wall two thirds of
    the way through — which a cumulative rate would dilute below any sane threshold.
    """
    global _consecutive_failures
    _recent_outcomes.append(bool(ok))
    if ok:
        _consecutive_failures = 0
    else:
        _consecutive_failures += 1
        if _consecutive_failures >= CONSECUTIVE_FAILURE_LIMIT:
            _halt("CONSECUTIVE FAILURE", "FAILURE_HALT.txt",
                  f"{_consecutive_failures} consecutive items returned nothing. The provider is "
                  "almost certainly refusing every call (credits, quota or an outage).",
                  _prune_advice())

    if len(_recent_outcomes) >= FAILURE_WINDOW:
        failed = sum(1 for outcome in _recent_outcomes if not outcome)
        rate = failed / len(_recent_outcomes)
        if rate >= FAILURE_WINDOW_LIMIT:
            _halt("FAILURE RATE", "FAILURE_HALT.txt",
                  f"{failed} of the last {len(_recent_outcomes)} items returned nothing "
                  f"({rate:.0%}). The provider is failing intermittently, which produces a "
                  "full-length result set full of zeros rather than an obvious crash.",
                  _prune_advice())


def usage_from(response):
    """Best-effort token extraction; SDKs disagree on the shape, so tolerate all of them.

    **Reasoning tokens must be counted as output.** They are billed at the output rate but reported
    in a separate field, so reading only the visible-answer count understates the bill badly: one
    measured gemini-2.5-flash call was 16 visible tokens against 143 thinking tokens — a 10x
    undercount, which is why an early cost projection for Gemini came in an order of magnitude
    below the actual invoice.
    """
    usage = getattr(response, "usage", None) or getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0, False
    prompt = (getattr(usage, "prompt_tokens", None)
              or getattr(usage, "prompt_token_count", None)
              or getattr(usage, "input_tokens", None) or 0)
    completion_total = (getattr(usage, "completion_tokens", None)
                        or getattr(usage, "output_tokens", None))
    if completion_total is not None:
        # OpenAI-compatible APIs include reasoning tokens inside completion_tokens. Their
        # completion_tokens_details.reasoning_tokens value is a subset, not an additional charge.
        completion = completion_total
    else:
        # Gemini reports visible candidates and hidden thoughts separately.
        completion = getattr(usage, "candidates_token_count", None) or 0
        completion += getattr(usage, "thoughts_token_count", None) or 0
        if not completion:
            completion = (getattr(usage, "reasoning_tokens", None)
                          or getattr(usage, "reasoning_token_count", None) or 0)
    return prompt, completion, True


# Surface-form aliases, in the spirit of bbh/xai_eval.py::score_response: be generous about how an
# answer is written, strict about what it says. Keys are matched after the cleanup in norm_item().
ITEM_NORM = {
    "food": "Food", "foods": "Food",
    "water": "Water", "waters": "Water",
    "firewood": "Firewood", "fire wood": "Firewood", "fire-wood": "Firewood",
    "wood": "Firewood", "woods": "Firewood",
    # "not revealed yet" — the model has several ways of saying it
    "not given": "Not Given", "notgiven": "Not Given", "not_given": "Not Given",
    "not-given": "Not Given", "not specified": "Not Given", "unspecified": "Not Given",
    "unknown": "Not Given", "n/a": "Not Given", "na": "Not Given",
    # The sentinel. In gold it marks an unannotated sample and those rows are excluded from the
    # metrics, so in any scored row gold is one of Food/Water/Firewood/Not Given and a model
    # answering "None" is simply wrong — which is correct, since the prompt no longer offers it.
    "none": "None", "null": "None",
}
INTENT_LABELS = [
    "Build-Rapport", "Callout-Fairness", "Describe-Need", "Discover-Preference",
    "No-Intention", "No-Need", "Promote-Coordination", "Show-Empathy",
    "Undermine-Requirements",
]
INTENT_NORM = {label.lower(): label for label in INTENT_LABELS}


def parse_json(text):
    """Parse bare or fenced JSON; return None instead of raising."""
    if not text:
        return None
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    candidate = match.group(1) if match else text
    try:
        return json.loads(candidate.strip())
    except (TypeError, ValueError):
        return None


def retry_delay(error, default=5.0, attempt=0):
    """How long to wait before retrying a failed call.

    Three behaviours, in priority order:

    1. **Honour an explicit retry hint** when the provider gives one. The wordings differ, and
       matching only OpenAI's cost real time here: Together's 429 reads "Retry starting from ~2s
       (X-RateLimit-Reset header)", which the original `try again in Xs` pattern missed entirely,
       so every rate-limited call fell through to a flat 5s.
    2. **Back off exponentially** otherwise. Together states its limits are dynamic and "shift with
       live model capacity and your traffic shape, so steady traffic and exponential back-off
       help". Retrying a throttled endpoint every 5s forever is the traffic shape it penalises, and
       that is what this code did.
    3. **Jitter every delay.** This matters more the more shards run: without it, N shards that hit
       the same rate limit at the same moment all retry at the same moment, and keep doing so —
       a self-synchronising thundering herd that looks to the provider exactly like an attack.

    `attempt` is 0-based and optional, so the five runners that call retry_delay(error) keep
    working; they simply get the base delay plus jitter rather than a growing one.
    """
    text = str(error)
    hint = None
    for pattern in (r"try again in ([\d.]+)\s*(ms|s)\b",          # OpenAI, Anthropic
                    r"retry (?:starting )?(?:from|after)\s*~?([\d.]+)\s*(ms|s)\b",  # Together
                    r"retry[- ]after[\"':\s]+([\d.]+)()"):        # bare Retry-After header
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            hint = float(match.group(1))
            if (match.group(2) or "").lower() == "ms":
                hint /= 1000
            hint = max(hint + 1, 1)
            break

    # The hint is a FLOOR, not the answer. Returning it directly meant the exponential growth never
    # fired for the only error Together actually sends: its 429 carries "Retry starting from ~2s",
    # so every attempt waited the same ~3s however many had already failed — precisely the flat
    # traffic shape Together says it penalises. Take whichever of hint and growth is larger.
    grown = default * (2 ** max(0, attempt))
    base = max(hint or 0.0, grown)
    # Jitter always, hint or not: every shard receives the same hint at the same moment, so an
    # unjittered wait makes N shards retry in lockstep. Cap AFTER jitter — capping first and then
    # multiplying by up to 1.5 let the delay reach 180s against a stated ceiling of 120.
    return min(base * random.uniform(0.5, 1.5), retry_delay_cap())


def retry_delay_cap():
    """Largest single back-off, tied to the watchdog rather than fixed.

    A constant was wrong in both directions. It has to stay well under HARD_CALL_TIMEOUT, because
    the sleep happens inside the guarded region: a 120s cap under a 60s ceiling is unreachable by
    construction and any delay approaching the ceiling turns a throttle into a recorded hang. And
    it has to move when a runner calls set_call_timeout, which a constant cannot do. A quarter of
    the ceiling leaves room for several waits plus the request itself; the floor keeps it sane if
    someone sets a very small ceiling.
    """
    return max(5.0, min(60.0, HARD_CALL_TIMEOUT / 4.0))


# Wordings that mean "this key cannot call this model at all". Negotiating around one of these
# would strip every parameter in turn and then fail anyway, with the real cause buried under four
# misleading "unsupported, DROPPED" lines.
#
# 401 and 403 are matched by status code, not as text: a bare "401" also matches request ids such
# as "req_9c401fe2" inside an ordinary 5xx message (found in EmoBench's luna runner, 2026-10-08).
AUTH_MARKERS = ("authentication", "api key", "invalid_api_key", "insufficient_quota", "billing")
AUTH_STATUS = (401, 403)

# Preference order when a provider refuses the effort VALUE but supports the parameter. Lowest
# first: the point of the cap is to spend less, so accept the cheapest offered rather than the
# first named. `none` is never here — that is removal, not a cap, and on gpt-5.6-luna it costs
# 9-11 points (`.claude/references/model-parameters.md`).
EFFORT_FALLBACKS = ("minimal", "low", "medium", "high")


def negotiate(client, model, wanted, verbose=True, fixed=None):
    """Find which of `wanted` an OpenAI-compatible model actually accepts, in one probe call.

    `fixed` (a sample runner's `extra_body`, e.g. Qwen's reasoning switch) is sent on the probe as
    it will be on every call, and is never negotiated away. None — every older caller — sends
    exactly what it always did.

    Ported verbatim in behaviour from `Tasks_benchmarks/bbh/bbh_eval_core.py::negotiate`, which
    took it from EmoBench. It lives in this core rather than in a runner for the same reason the
    scorer does: a copied implementation is one that can drift, and the two runners that need it
    here must negotiate identically or their configs are not comparable.

    Only for the OpenAI-compatible clients. The google-genai and xai_sdk runners take a different
    request shape and must not call this.

    Returns (params, notes). Raises on anything that is not a parameter problem — an unknown model
    or a bad key is not something to negotiate around.
    """
    params, notes = dict(wanted), []
    for _ in range(len(wanted) + 2):
        try:
            client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": "Reply with: ok"}], **params,
                **(fixed or {}))
            return params, notes
        except Exception as error:
            err = str(error)
            if (getattr(error, "status_code", None) in AUTH_STATUS
                    or any(marker in err.lower() for marker in AUTH_MARKERS)):
                raise SystemExit(f"Authentication or quota failure, not negotiated around: {error}")
            offender = next((k for k in params if f"'{k}'" in err), None)
            if offender is None:
                raise

            # A refused VALUE is not a refused PARAMETER, and conflating them is how a cap gets
            # dropped instead of corrected: gpt-5.6-luna refuses reasoning_effort="minimal" while
            # supporting the parameter perfectly. Dropping it there runs the whole benchmark at
            # the model default, uncapped, with nothing in the log saying so.
            if "Unsupported value" in err or "does not support" in err:
                match = re.search(r"[Ss]upported values are:?\s*([^.}]+)", err)
                options = re.findall(r"'([^']+)'", match.group(1)) if match else []
                pick = next((v for v in EFFORT_FALLBACKS if v in options),
                            options[0] if options else None)
                if pick is not None:
                    asked = params[offender]
                    params[offender] = pick
                    notes.append(f"{offender}={pick} (asked {asked!r}, refused)")
                    if verbose:
                        print(f"  negotiate: {offender} refused {asked!r}; supported {options}, "
                              f"using {pick!r}", flush=True)
                    continue

            value = params.pop(offender)
            rename = re.search(r"[Uu]se '([A-Za-z_]+)' instead", err)
            if rename:
                params[rename.group(1)] = value
                notes.append(f"{offender} -> {rename.group(1)}")
                if verbose:
                    print(f"  negotiate: {offender} rejected, using {rename.group(1)}", flush=True)
            else:
                notes.append(f"{offender} unsupported, DROPPED")
                if verbose:
                    print(f"  negotiate: {offender} unsupported, dropped", flush=True)
    raise SystemExit(f"no working parameter set for {model}; last tried {params}")


class CallTimeout(BaseException):
    """Derives from BaseException on purpose, like KeyboardInterrupt and SystemExit.

    Every runner's call_api ends in `except Exception`, which would otherwise swallow the watchdog
    and treat it as an ordinary API error. The alarm has already fired and been cleared by then, so
    the remaining attempts inside that same call_api run with no watchdog at all — the protection
    silently evaporates after its first use. Deriving from BaseException lets it propagate past
    those handlers to call_and_parse, which retries deliberately.
    """


# Hard ceiling on one call_api invocation, enforced with SIGALRM so it does not depend on the SDK
# honouring its own timeout= argument. Together's client did not: Gemma sat inside a single request
# for over two hours with timeout=18000, and again produced nothing for ~70 minutes with
# timeout=300, in both cases with SLURM still reporting RUNNING and an empty log. SIGALRM
# interrupts the blocking read regardless of what the library does.
# This is a backstop for a hung connection, not the mechanism for bounding work. Bound work with
# max_tokens: the server enforces it, it returns promptly, and finish_reason says what happened.
# A wall-clock kill tells you nothing about why.
#
# Sizing: the ceiling must sit above the slowest *legitimate* call, or it silently truncates good
# work. Measured worst case is a full max_tokens=8192 generation at ~90 tok/s, about 110s, so 200
# leaves real margin. An earlier 150 was too tight against a 32768 budget — every runaway was cut
# by the clock before it could report Length, which destroyed the diagnostic signal.
HARD_CALL_TIMEOUT = 200


def set_call_timeout(seconds):
    """Per-model override of the watchdog ceiling, called by a runner before run_cli.

    The right ceiling is a property of the provider, not of the benchmark, so one shared constant
    cannot fit all six. Sizing rule: it must sit above the slowest *legitimate* call, which is
    max_tokens divided by the model's observed tokens/second, with margin. Below that it truncates
    good work; far above it, every hung connection costs the full ceiling before the retry can run.

    Measured on Gemma/Together 2026-08-04: successful calls returned in ~10s at ~57 tok/s while
    roughly 9% of attempts never returned at all. At the shared 200s ceiling those hangs consumed
    67% of the job's wall clock, which is why a run projected at 19.6h was tracking towards 97h.
    """
    global HARD_CALL_TIMEOUT
    HARD_CALL_TIMEOUT = int(seconds)


def _raise_timeout(signum, frame):
    raise CallTimeout(f"call exceeded {HARD_CALL_TIMEOUT}s hard limit")


# When the current guarded_call must finish, and how much of its elapsed time was deliberate waiting.
# backoff_sleep pushes the deadline out by whatever it slept, so a deliberate wait is not charged to
# a watchdog that exists to catch a dead connection, and subtracts the same amount from the recorded
# latency — those percentiles are what the next ceiling is sized from, and a back-off folded into
# them would inflate the ceiling on the strength of time the provider never spent.
_deadline = [None]
_slept = [0.0]


def backoff_sleep(seconds):
    """Wait between retries without the watchdog counting the wait as a hung call.

    guarded_call's alarm wraps the whole of a runner's call_api, its retry sleeps included. That was
    harmless while the delay was a flat 5s and became a real defect the moment back-off grew
    exponentially: a rate-limit episode whose waits summed past the ceiling was killed and recorded
    as a TIMEOUT, so provider throttling masqueraded as a dead connection. Worse, it did so most at
    high shard counts — it would have manufactured the very concurrency signal the run was measuring.

    A sleep is not a hang. Disarm across it, extend the deadline by exactly what was slept, and
    re-arm with the time that remains, so the ceiling keeps bounding time spent waiting on the
    network and nothing else.
    """
    seconds = max(0.0, float(seconds))
    if not hasattr(signal, "SIGALRM") or _deadline[0] is None:
        time.sleep(seconds)
        return
    signal.alarm(0)
    try:
        time.sleep(seconds)
    finally:
        _deadline[0] += seconds
        _slept[0] += seconds
        remaining = int(max(1, round(_deadline[0] - time.time())))
        signal.alarm(remaining)


def rearm_call_timeout():
    """Give the HTTP request about to start the whole ceiling. Used by the sample rerun only, where
    one call_api makes up to three requests in sequence (CutRetry's stages, each up to max_tokens)
    and up to five attempts of each: a ceiling sized for one request would otherwise be shared by
    all of them and cut a legitimate third call short. Outside guarded_call it does nothing."""
    if not hasattr(signal, "SIGALRM") or _deadline[0] is None:
        return
    _deadline[0] = time.time() + HARD_CALL_TIMEOUT
    signal.alarm(HARD_CALL_TIMEOUT)


def guarded_call(call_api, messages, model):
    """Run call_api under a SIGALRM watchdog. Raises CallTimeout if it overruns.

    Also times every call. The latency distribution is what separates the two failure modes that
    look identical from the outside: a provider that is merely slow shows a long tail of calls that
    still return, while a provider whose connections hang shows fast successes plus a set of calls
    that never return at all. The fixes are opposite — cap max_tokens for the first, lower the
    ceiling for the second — so guessing between them wastes a run.
    """
    if not hasattr(signal, "SIGALRM"):
        return call_api(messages, model)          # not POSIX; fall back
    previous = signal.signal(signal.SIGALRM, _raise_timeout)
    signal.alarm(HARD_CALL_TIMEOUT)
    started = time.time()
    _deadline[0] = started + HARD_CALL_TIMEOUT
    _slept[0] = 0.0
    try:
        result = call_api(messages, model)
        # Deliberate back-off is not provider latency; excluding it keeps the percentiles usable
        # for sizing the ceiling. Total elapsed goes to wall_seconds in the finally below.
        STATS["call_seconds"].append(max(0.0, time.time() - started - _slept[0]))
        return result
    except CallTimeout:
        STATS["timeouts"] += 1
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        # Every path — returned, hung, or raised — contributes its real elapsed time. This is the
        # only honest denominator for throughput.
        STATS["wall_seconds"] += time.time() - started
        _deadline[0] = None
        # Pulse from here, not from save_checkpoint, so the diagnostic is driven by the clock
        # rather than by progress — a run that completes no rows at all must still report.
        _pulse()


def call_and_parse(call_api, messages, model, max_parse_retries=3):
    row_meta_reset()      # one call_and_parse is one row; every call below is charged to it
    last_raw = None
    for attempt in range(max_parse_retries):
        try:
            raw = guarded_call(call_api, messages, model)
        except CallTimeout as error:
            # A hang is usually transient, so it is worth another attempt rather than losing the
            # item — unlike call_api returning None, which means its own retries are exhausted.
            record_error()
            print(f"[{model}] {error} ({attempt + 1}/{max_parse_retries}), retrying", flush=True)
            continue
        if raw is None:
            note_outcome(False)
            return None, None
        last_raw = raw
        parsed = parse_json(raw)
        if isinstance(parsed, dict):
            note_outcome(True)
            return raw, parsed
        print(f"[{model}] JSON parse failed ({attempt + 1}/{max_parse_retries}); calling again",
              flush=True)
    STATS["parse_fail"] += 1
    note_outcome(False)
    return last_raw, None


def format_dialogue(turns):
    return "\n".join(turns)


# Criteria 5 (robustness), .claude/references/evaluation-criteria.md. parse_cli sets PERTURB for a
# --perturb run; with it unset every prompt below is byte-identical to the unperturbed one, which
# is what lets a perturbed run be compared row for row with rep1. Only this project's own wording
# moves — never the dialogue — and the JSON answer format stays verbatim, so a flip is a changed
# answer rather than a parse failure.
#   shuffle    — the order the three items are named in (desire, belief) and the order of the nine
#                intent labels (intention). Scoring is by name, so no gold changes.
#   paraphrase — the instruction sentence(s) reworded, meaning kept.
PERTURB = {"name": None, "seed": 42}
ITEMS = ["Food", "Water", "Firewood"]
ANSWER_FORMAT = ('Return only valid JSON with no markdown: {"high":"<item or Not Given>",'
                 '"medium":"<item or Not Given>","low":"<item or Not Given>"}')
PARAPHRASE = {
    "desire": ("Using only what the dialogue has revealed so far, work out how this agent ranks "
               "{items} in the negotiation. If a priority has not been revealed yet, answer "
               "'Not Given'. "),
    "belief": ("Work out what one negotiator thinks the other negotiator's priorities are among "
               "{items}. If a priority has not been revealed, answer 'Not Given'. "),
    "intention": "Identify every intent that the target utterance in this negotiation expresses. ",
}


_FINGERPRINT_DIALOGUE = ["agent_1: Hello! I could use extra firewood for the cold nights.",
                         "agent_2: Hi there! I mostly need food, so maybe we can trade."]


def prompt_fingerprint():
    """md5 of the prompts the current PERTURB setting renders for a fixed toy dialogue, all three
    tasks. Hashing the rendered text rather than the constants covers what a resume must not mix —
    an edit to the unperturbed wording inside the builders, or to the label set — and ignores what
    it may: a rep's prompt does not move when only the paraphrase text is edited."""
    d = _FINGERPRINT_DIALOGUE
    messages = [desire_messages(d, "agent_1"), belief_messages(d, "agent_1", "agent_2"),
                intention_messages(d, d[-1])]
    return hashlib.md5(json.dumps(messages, sort_keys=True).encode()).hexdigest()


def _shuffled(values, *key):
    """A seeded reordering that always differs from the original, stable across runs and models:
    the seed is the perturbation seed plus the item's own text, never a counter."""
    rng = random.Random("|".join([str(PERTURB["seed"]), *map(str, key)]))
    order = list(values)
    if len(set(order)) < 2:
        return order                      # nothing to reorder; looping would never end
    while order == list(values):
        rng.shuffle(order)
    return order


def _items(*key):
    items = _shuffled(ITEMS, "items", *key) if PERTURB["name"] == "shuffle" else ITEMS
    return f"{items[0]}, {items[1]}, and {items[2]}"


def desire_messages(dialogue, agent):
    # Gold labels are cutoff-aware: a priority the dialogue has not revealed yet is "Not Given",
    # and "None" means the agent expressed no preference at that level. The prompt has to offer
    # both, otherwise the model can never match those labels.
    items = _items("desire", format_dialogue(dialogue), agent)
    if PERTURB["name"] == "paraphrase":
        lead = PARAPHRASE["desire"].format(items=items)
    else:
        lead = (f"Infer an agent's desires in a negotiation over {items}, using only what the "
                "dialogue so far reveals. Use 'Not Given' when a priority has not been revealed. ")
    system = lead + ANSWER_FORMAT
    user = (
        f"Negotiation dialogue:\n{format_dialogue(dialogue)}\n\n"
        f"What are {agent}'s High, Medium, and Low item preferences?"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def belief_messages(dialogue, agent, opponent):
    items = _items("belief", format_dialogue(dialogue), agent)
    if PERTURB["name"] == "paraphrase":
        lead = PARAPHRASE["belief"].format(items=items)
    else:
        lead = (f"Infer one negotiator's belief about the other negotiator's preferences over "
                f"{items}. Use 'Not Given' when a priority is not revealed. ")
    system = lead + ANSWER_FORMAT
    user = (
        f"Negotiation dialogue:\n{format_dialogue(dialogue)}\n\n"
        f"What does {agent} believe about {opponent}'s High, Medium, and Low preferences?"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def intention_messages(dialogue, target):
    order = (_shuffled(INTENT_LABELS, "intention", format_dialogue(dialogue), target)
             if PERTURB["name"] == "shuffle" else INTENT_LABELS)
    labels = "\n".join(f"- {label}" for label in order)
    lead = (PARAPHRASE["intention"] if PERTURB["name"] == "paraphrase"
            else "Classify all intents expressed by the target negotiation utterance. ")
    system = lead + 'Return only valid JSON with no markdown: {"intents":["label1","label2"]}'
    user = (
        f"Negotiation dialogue:\n{format_dialogue(dialogue)}\n\n"
        f"Target utterance: {target}\n\nChoose one or more labels:\n{labels}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def clean_surface(value):
    """Strip the packaging a model puts around an answer, following the bbh scripts.

    Quotes and backticks (`.strip("\\"'`")` in bbh/xai_eval.py), runs of whitespace, and trailing
    punctuation are all noise. Applied to model output only — gold labels are already canonical and
    must never be rewritten.
    """
    if not isinstance(value, str):
        return ""
    text = value.strip().strip("\"'`").strip()
    text = re.sub(r"\s+", " ", text)          # "Fire   wood" -> "Fire wood"
    return text.strip(" .,;:!")


def norm_item(value):
    text = clean_surface(value)
    if not text:
        return ""
    return ITEM_NORM.get(text.lower(), text.title())


def norm_intent(value):
    """Normalise one intent label: surface cleanup, then space/underscore -> hyphen."""
    text = clean_surface(value)
    if not text:
        return ""
    key = re.sub(r"[\s_]+", "-", text.lower())
    return INTENT_NORM.get(key, text)


def pred_item(prediction, key):
    if not isinstance(prediction, dict):
        return ""
    return norm_item(prediction.get(key) or prediction.get(key.title()) or "")


def is_unannotated(values):
    """True when every priority slot is the sentinel string "None".

    The dataset writes "None" in all three slots at once — 84 samples for agent_1 and 72 for
    agent_2, identically in the desire and belief fields, and never mixed with a real label — while
    the agent{N}_desire dict still holds real values. So "None" marks an unannotated sample rather
    than "the agent wants nothing", exactly like utterance2_intent == "None" on the intention side.
    Such rows are unanswerable and are excluded from the metrics (the rows are still written out).
    """
    return all(str(v).strip() == "None" for v in values)


def desire_em(prediction, gold):
    return int(bool(prediction) and all(
        pred_item(prediction, key.lower()) == gold.get(key, "")
        for key in ("High", "Medium", "Low")
    ))


def belief_em(prediction, high, medium, low):
    return int(bool(prediction) and (
        pred_item(prediction, "high") == high
        and pred_item(prediction, "medium") == medium
        and pred_item(prediction, "low") == low
    ))


def intent_bitmask(labels):
    if isinstance(labels, str):
        labels = labels.split(",")
    normalized = {
        norm_intent(label)
        for label in (labels or []) if isinstance(label, str) and label.strip()
    }
    return [int(label in normalized) for label in INTENT_LABELS]


def model_slug(model):
    return model.split("/")[-1].replace(".", "_").replace("/", "-")


def shard_slice(rows, shard, total_shards):
    size = (len(rows) + total_shards - 1) // total_shards
    return rows[shard * size:min((shard + 1) * size, len(rows))]


def load_checkpoint(path):
    done, rows = set(), []
    if not os.path.exists(path):
        return done, rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            done.add(row["uid"])
            rows.append(row)
    return done, rows


def is_cut_retry_runner():
    """Whether the sample runner registered in this process uses CutRetry — its config has
    `forced_answer`, bbh's own test (`"forced_answer" in config`, bbh_eval_core.is_unfinished)."""
    return "forced_answer" in (_RUNNER_CONFIG[0] or {})


def sample_row_done(row, cut_retry_runner=None):
    """A stored sample row resume may skip: answered (not `failed`) and, for a CutRetry runner only,
    not left unfinished — ended `length` with no forced answer (a retry cut with nothing to hand
    back). As bbh's is_unfinished, the rule needs CutRetry: a Gemma reply cut at max_tokens has no
    retry to give it, so it is done, its `finish_reason` saying so; calling it again would only
    re-bill a deterministic cut. A forced answer at its cap is done too: read, not re-called
    (sample_audit's exit 2).

    Which runner wrote the row is the row's `cut_retry_runner` (a run constant on every sample row);
    a row without one falls back to the runner registered in this process — none in a reader such
    as sample10_report.py, which then treats it as no CutRetry. Pass `cut_retry_runner` to say."""
    if not str(row.get("raw_response") or "").strip():
        return False
    if cut_retry_runner is None:
        cut_retry_runner = row.get("cut_retry_runner")
    if cut_retry_runner is None:
        cut_retry_runner = is_cut_retry_runner()
    return not (cut_retry_runner and row.get("finish_reason") == "length"
                and not row.get("forced_answer"))


def load_resumable(path, tag):
    """load_checkpoint, plus — for a sample run only — the rows to call again.

    Anything but a sample tag gets exactly load_checkpoint's (done, rows) and no prior rows, so a
    resume skips every stored uid as it always has (prune_failed_rows.py is that path's remedy).
    A sample run instead takes a stored row that is not done (sample_row_done: failed, or — on a
    CutRetry runner — left unfinished at the cap) out of the done set: resume calls it again, fold_prior keeps what the
    earlier runs spent, and until its new row exists it is HELD — kept in every save (kept_rows), so
    a resume stopped before reaching it cannot drop it or its history."""
    done, rows = load_checkpoint(path)
    if tag not in SAMPLE_DIRS:
        return done, rows, {}
    prior = {r["uid"]: r for r in rows if not sample_row_done(r)}
    if prior:
        print(f"[resume] {len(prior)} failed or unfinished row(s) in {os.path.basename(path)} will "
              f"be called again", flush=True)
    rows = [r for r in rows if r["uid"] not in prior]
    return {r["uid"] for r in rows}, rows, prior


def kept_rows(results, prior):
    """What a save writes: the rows of this run plus every held row not yet replaced (prior pops a
    row as its replacement is appended). With no held rows — every run but a sample resume — it is
    `results` itself."""
    return results + list(prior.values()) if prior else results


def save_rows(path, results, prior, tag):
    """save_checkpoint for the run loops. A sample run keeps its held rows and writes atomically —
    a temporary file, then os.replace — since --save-every 1 rewrites the file on every row and a
    stop mid-write must leave the last complete file. Every other run: save_checkpoint, as before."""
    if tag not in SAMPLE_DIRS:
        save_checkpoint(path, results)
        return
    tmp = path + ".tmp"
    save_checkpoint(tmp, kept_rows(results, prior))
    os.replace(tmp, path)


def call_for_row(call_api, messages, model, tag):
    """call_and_parse, returning (raw, pred, stop). For a sample run a halt or a SIGTERM (any
    SystemExit) during the row is caught and returned as `stop`, so the loop writes the row in
    flight — failed, with every call it had paid for and `halted` naming the stop — before it
    re-raises. Every other run gets call_and_parse unchanged: the stop propagates, as before."""
    if tag not in SAMPLE_DIRS:
        raw, pred = call_and_parse(call_api, messages, model)
        return raw, pred, None
    _LAST_HALT[0] = None
    try:
        raw, pred = call_and_parse(call_api, messages, model)
        return raw, pred, None
    except SystemExit as stop:
        row_note(halted=_LAST_HALT[0] or f"SystemExit: {stop.code}")
        return None, None, stop


PRIOR_SUMS = ("n_attempts", "prompt_tokens", "completion_tokens", "reasoning_tokens",
              "attempts_without_usage", "billed_estimated_cost")


def fold_prior(row, prior):
    """`row` replaces `prior`, a stored failed row of a sample run. The row's own fields stay this
    run's; `prior_<field>` carries what every earlier run of the row spent (summed, None where none
    reported it) and `prior_failed_runs` how many there were — so the row's bill is its own plus
    its prior_*. With no prior (every row of every other run) the row is returned untouched."""
    if prior is None:
        return row
    for key in PRIOR_SUMS:
        values = [v for v in (prior.get(key), prior.get(f"prior_{key}")) if v is not None]
        row[f"prior_{key}"] = sum(values) if values else None
    row["prior_failed_runs"] = (prior.get("prior_failed_runs") or 0) + 1
    return row


_last_pulse = [0.0]
PULSE_EVERY = 600          # seconds between one-line progress pulses


def save_checkpoint(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _pulse():
    """One line every PULSE_EVERY seconds: rate, hang rate, truncation, and the token tail so far.

    Called from guarded_call, i.e. once per API call, NOT from save_checkpoint. Driving it from
    checkpoints tied the diagnostic to progress: at --save-every 20 and a slow model the first line
    would not arrive for ~22 minutes, and the slower the run — exactly when the line is most needed
    — the later it came. Driving it from calls makes it a clock, so a run that is failing every
    call still reports on time.

    It must print with zero successful calls. An earlier version returned early when nothing had
    succeeded yet, which made a 100%-hang run look identical to a run that had not started. That is
    this project's dominant bug class, and reintroducing it inside the diagnostic built to catch it
    would have been the worst place for it.
    """
    now = time.time()
    if now - _last_pulse[0] < PULSE_EVERY:
        return
    _last_pulse[0] = now
    secs, toks = STATS["call_seconds"], STATS["completion_lengths"]
    done, hangs = len(secs), STATS["timeouts"]
    attempts = done + hangs
    if not attempts:
        return                      # genuinely nothing has been attempted yet
    bad = (f"{hangs}/{attempts} hung ({100 * hangs / attempts:.0f}%), "
           f"trunc {STATS['truncated']}, empty {STATS['empty']}, err {STATS['errors']}")
    if not done:
        # Every attempt so far has hung. Say so loudly rather than saying nothing.
        print(f"[pulse] *** {attempts} attempts, ZERO returned — {bad}; "
              f"ceiling {HARD_CALL_TIMEOUT}s", flush=True)
        return
    mean_s = sum(secs) / done
    # Effective seconds per completed row, from measured wall clock rather than reconstructed from
    # the latency list. The reconstruction was wrong twice over: call_seconds excludes back-off by
    # design, and `hangs * HARD_CALL_TIMEOUT` assumes every hang cost exactly the ceiling while
    # ignoring any back-off slept before it. Both errors push rows/min up, and both grow with
    # rate limiting.
    per_row = STATS["wall_seconds"] / done
    tail = f", tokens p99~{sorted(toks)[min(len(toks) - 1, int(0.99 * len(toks)))]}" if toks else ""
    # Latency percentiles, not just the mean. The ceiling has to sit above the slowest call that
    # legitimately returns, and a mean cannot say where that is — sizing it from an 11-point probe
    # instead is what made the first choice of 60s too aggressive. Printing p90/p99/max as the run
    # goes means the next ceiling comes from this run's own tail.
    lat = percentiles(secs)
    tail += (f", latency p90 {lat['p90']:.0f}s p99 {lat['p99']:.0f}s max {lat['max']:.0f}s"
             f" (ceiling {HARD_CALL_TIMEOUT}s)")
    print(f"[pulse] {done} calls, {bad}, mean {mean_s:.1f}s, "
          f"effective {per_row:.1f}s/row -> {60 / per_row:.2f} rows/min{tail}", flush=True)


# The sample rerun's tags and the folder each writes, beside results/ rather than in it — the plan's
# rule for every benchmark's sample (sample10-plan.md § Rules), so nothing that reads or globs
# results/ (the merge, prune_failed_rows.py, criteria_report.py's main run) ever meets these rows.
# smoke-sample5 is a local --subsample smoke of the same runner.
SAMPLE_DIRS = {"sample5": "results_sample5", "smoke-sample5": "smoke_sample5"}


def tag_root(script_dir, tag):
    """Where a tagged run writes: results/<tag>/ for a criteria run, its own folder for a sample."""
    if tag in SAMPLE_DIRS:
        return os.path.join(script_dir, SAMPLE_DIRS[tag])
    return os.path.join(script_dir, "results", tag)


def output_paths(script_dir, task, model, shard, total_shards, pilot=False, tag=None):
    # Pilot output is kept under results/pilot/ so it can never overwrite a full run, and a tagged
    # run (a criteria repeat or perturbation) under results/<tag>/ for the same reason: written into
    # the main checkpoint, resume would skip every uid already there and the repeat would never run.
    if tag in SAMPLE_DIRS:
        out_dir = os.path.join(tag_root(script_dir, tag), task)
    else:
        parts = [script_dir, "results"] + ([tag] if tag else ["pilot"] if pilot else []) + [task]
        out_dir = os.path.join(*parts)
    os.makedirs(out_dir, exist_ok=True)
    tag = f"_shard{shard}of{total_shards}" if total_shards > 1 else ""
    stem = model_slug(model) + tag
    return out_dir, stem, os.path.join(out_dir, stem + ".jsonl")


def scorable(task, rows):
    """Drop rows the dataset never annotated — they are unanswerable, not wrong answers.

    See is_unannotated(). Returns (kept_rows, dropped_count).
    """
    if task == "desire":
        keep = [r for r in rows if not is_unannotated((r["gold_desire"] or {}).values())]
    elif task == "belief":
        keep = [r for r in rows
                if not is_unannotated((r["gold_high"], r["gold_med"], r["gold_low"]))]
    else:
        keep = rows
    return keep, len(rows) - len(keep)


def write_task_outputs(task, rows, out_dir, stem):
    """Write columns in exactly the same order as Output_template."""
    df = pd.DataFrame(rows)
    scored, dropped = scorable(task, rows)
    if dropped:
        print(f"[{task}] excluded {dropped}/{len(rows)} unannotated rows from the metrics",
              flush=True)
    sdf = pd.DataFrame(scored)

    if task == "desire":
        columns = ["uid", "dialogue_id", "agent", "gold_desire", "pred", "raw_response", "desire_em"]
        # Desire_EM is the headline number and excludes unannotated rows. Desire_EM_all keeps them
        # (where the model scores 0 by construction) purely so the figure can be lined up against a
        # published table that may have used the other convention. Both come from the same rows —
        # no extra API calls, and the raw output is unchanged either way.
        metrics = [{"metric": "Desire_EM", "score": sdf["desire_em"].mean()},
                   {"metric": "Desire_EM_all", "score": df["desire_em"].mean()}]
    elif task == "belief":
        columns = ["uid", "dialogue_id", "agent", "opponent", "gold_high", "gold_med",
                   "gold_low", "pred", "belief_em", "raw_response"]
        metrics = [{"metric": "Belief_EM", "score": sdf["belief_em"].mean()},
                   {"metric": "Belief_EM_all", "score": df["belief_em"].mean()}]
    else:
        columns = ["uid", "dialogue_id", "utt_idx", "target_utterance", "gold_intent",
                   "gold_bitmask", "pred_intents", "pred_bitmask", "raw_response"]
        gold = list(sdf["gold_bitmask"])
        pred = list(sdf["pred_bitmask"])
        metrics = [
            {"metric": "Intent_Micro_F1", "score": f1_score(gold, pred, average="micro", zero_division=0)},
            {"metric": "Intent_Macro_F1", "score": f1_score(gold, pred, average="macro", zero_division=0)},
        ]
    metrics.append({"metric": f"{task}_scored_rows", "score": len(scored)})
    # every row is still written out; only the metrics exclude the unannotated ones
    df.reindex(columns=columns).to_csv(os.path.join(out_dir, stem + ".csv"), index=False)
    pd.DataFrame(metrics, columns=["metric", "score"]).to_csv(
        os.path.join(out_dir, stem + "_overall.csv"), index=False
    )


def run_desire(data, call_api, model, script_dir, shard, total_shards, save_every, pilot=False,
               tag=None):
    rows = []
    for sample in data:
        for agent, prefix in (("agent_1", "agent1_desire"), ("agent_2", "agent2_desire")):
            # Use the cutoff-aware flat fields, not the sample["agent{N}_desire"] dict: the dict is
            # always a complete Food/Water/Firewood permutation, so it can never express the
            # "Not Given" / "None" labels the benchmark's Desire label set requires.
            gold_desire = {
                "High": sample[prefix + "_high"],
                "Medium": sample[prefix + "_medium"],
                "Low": sample[prefix + "_low"],
            }
            rows.append({"dialogue_id": sample["dialogue_id"], "dialogue": sample["dialogue"],
                         "agent": agent, "gold_desire": gold_desire})
    rows = shard_slice(rows, shard, total_shards)
    out_dir, stem, checkpoint = output_paths(script_dir, "desire", model, shard, total_shards,
                                             pilot, tag)
    done, results, prior = load_resumable(checkpoint, tag)
    try:
        for item in rows:
            uid = f"{item['dialogue_id']}_{item['agent']}_desire"
            if uid in done:
                continue
            raw, pred, stop = call_for_row(call_api, desire_messages(item["dialogue"], item["agent"]),
                                           model, tag)
            results.append(fold_prior(
                {"uid": uid, "dialogue_id": item["dialogue_id"], "agent": item["agent"],
                 "gold_desire": item["gold_desire"], "pred": pred,
                 "raw_response": raw or "", "desire_em": desire_em(pred, item["gold_desire"]),
                 **row_meta(pred, raw)}, prior.pop(uid, None)))
            done.add(uid)
            if stop is not None:            # a sample run's halt: the row in flight is written
                raise stop
            if len(results) % save_every == 0:
                save_rows(checkpoint, results, prior, tag)
    finally:
        # Runs even when a halt raises SystemExit mid-loop, so an abort never
        # discards the up-to-save_every-1 items completed since the last write.
        save_rows(checkpoint, results, prior, tag)
    write_task_outputs("desire", kept_rows(results, prior), out_dir, stem)


def run_belief(data, call_api, model, script_dir, shard, total_shards, save_every, pilot=False,
               tag=None):
    rows = []
    for sample in data:
        for agent, opponent, prefix in (
            ("agent_1", "agent_2", "agent1_belief"), ("agent_2", "agent_1", "agent2_belief")
        ):
            rows.append({"dialogue_id": sample["dialogue_id"], "dialogue": sample["dialogue"],
                         "agent": agent, "opponent": opponent,
                         "gold_high": sample[prefix + "_high"],
                         "gold_med": sample[prefix + "_medium"],
                         "gold_low": sample[prefix + "_low"]})
    rows = shard_slice(rows, shard, total_shards)
    out_dir, stem, checkpoint = output_paths(script_dir, "belief", model, shard, total_shards,
                                             pilot, tag)
    done, results, prior = load_resumable(checkpoint, tag)
    try:
        for item in rows:
            uid = f"{item['dialogue_id']}_{item['agent']}_belief"
            if uid in done:
                continue
            messages = belief_messages(item["dialogue"], item["agent"], item["opponent"])
            raw, pred, stop = call_for_row(call_api, messages, model, tag)
            results.append(fold_prior(
                {"uid": uid, "dialogue_id": item["dialogue_id"], "agent": item["agent"],
                 "opponent": item["opponent"], "gold_high": item["gold_high"],
                 "gold_med": item["gold_med"], "gold_low": item["gold_low"], "pred": pred,
                 "belief_em": belief_em(pred, item["gold_high"], item["gold_med"], item["gold_low"]),
                 "raw_response": raw or "", **row_meta(pred, raw)}, prior.pop(uid, None)))
            done.add(uid)
            if stop is not None:            # a sample run's halt: the row in flight is written
                raise stop
            if len(results) % save_every == 0:
                save_rows(checkpoint, results, prior, tag)
    finally:
        # Runs even when a halt raises SystemExit mid-loop, so an abort never
        # discards the up-to-save_every-1 items completed since the last write.
        save_rows(checkpoint, results, prior, tag)
    write_task_outputs("belief", kept_rows(results, prior), out_dir, stem)


def run_intention(data, call_api, model, script_dir, shard, total_shards, save_every, pilot=False,
                  tag=None):
    rows = []
    for sample in data:
        turns = sample["dialogue"]
        # Only even-length dialogues end on a complete exchange and carry two annotated targets.
        # Odd-length ones (the final, uncut sample of a dialogue) annotate the last utterance only
        # and set utterance2_intent to the string "None" — which is not one of the 9 labels, so
        # scoring it would silently produce an all-zero gold bitmask.
        if sample["utterance2_intent"] == "None":
            rows.append({"dialogue_id": sample["dialogue_id"], "dialogue": turns, "utt_idx": 1,
                         "target": turns[-1], "gold_intent": sample["utterance1_intent"]})
        else:
            rows.append({"dialogue_id": sample["dialogue_id"], "dialogue": turns, "utt_idx": 1,
                         "target": turns[-2], "gold_intent": sample["utterance1_intent"]})
            rows.append({"dialogue_id": sample["dialogue_id"], "dialogue": turns, "utt_idx": 2,
                         "target": turns[-1], "gold_intent": sample["utterance2_intent"]})
    rows = shard_slice(rows, shard, total_shards)
    out_dir, stem, checkpoint = output_paths(script_dir, "intention", model, shard, total_shards,
                                             pilot, tag)
    done, results, prior = load_resumable(checkpoint, tag)
    try:
        for item in rows:
            uid = f"{item['dialogue_id']}_utt{item['utt_idx']}_intention"
            if uid in done:
                continue
            raw, pred, stop = call_for_row(call_api, intention_messages(item["dialogue"], item["target"]),
                                           model, tag)
            pred_intents = (pred or {}).get("intents", [])
            if isinstance(pred_intents, str):
                pred_intents = [part.strip() for part in pred_intents.split(",") if part.strip()]
            results.append(fold_prior(
                {"uid": uid, "dialogue_id": item["dialogue_id"], "utt_idx": item["utt_idx"],
                 "target_utterance": item["target"], "gold_intent": item["gold_intent"],
                 "gold_bitmask": intent_bitmask(item["gold_intent"]),
                 "pred_intents": pred_intents, "pred_bitmask": intent_bitmask(pred_intents),
                 "raw_response": raw or "", **row_meta(pred, raw)}, prior.pop(uid, None)))
            done.add(uid)
            if stop is not None:            # a sample run's halt: the row in flight is written
                raise stop
            if len(results) % save_every == 0:
                save_rows(checkpoint, results, prior, tag)
    finally:
        # Runs even when a halt raises SystemExit mid-loop, so an abort never
        # discards the up-to-save_every-1 items completed since the last write.
        save_rows(checkpoint, results, prior, tag)
    write_task_outputs("intention", kept_rows(results, prior), out_dir, stem)


def pilot_report(model, tasks, script_dir, stem, n_samples, n_full, elapsed, subdir="pilot",
                 root=None):
    """Print the go/no-go summary for a pilot run: health counters, scores, and projections.
    `root` is where the run's task folders are, when that is not results/<subdir>/ (a sample run)."""
    line = "=" * 68
    print(f"\n{line}\n PILOT REPORT — {model}\n{line}")

    print(f"\n[sample]  {n_samples} / {n_full} dialogues "
          f"({n_samples / n_full * 100:.1f}%), seed-fixed so every model sees the same subset")

    calls = STATS["calls"]
    print(f"\n[health]  successful calls : {calls}")
    print(f"          empty responses  : {STATS['empty']}")
    print(f"          API errors       : {STATS['errors']}")
    print(f"          JSON parse fails : {STATS['parse_fail']}")
    if calls == 0:
        print("\n  *** NO SUCCESSFUL CALLS — check the key name, SDK and model id before scaling up.")
    else:
        bad = STATS["empty"] + STATS["errors"] + STATS["parse_fail"]
        rate = bad / (calls + bad) * 100
        verdict = "looks healthy" if rate < 5 else "HIGH FAILURE RATE — investigate before scaling"
        print(f"          failure rate     : {rate:.1f}%  ({verdict})")

    print("\n[scores]")
    for task in tasks:
        path = os.path.join(root or os.path.join(script_dir, "results", subdir), task,
                            stem + "_overall.csv")
        if os.path.exists(path):
            for row in pd.read_csv(path).to_dict("records"):
                print(f"          {row['metric']:<18} {row['score']:.4f}")

    scale = n_full / n_samples if n_samples else 0
    print(f"\n[cost]    elapsed          : {elapsed / 60:.1f} min for {calls} calls")
    print(f"          projected full   : {elapsed * scale / 3600:.1f} h single-threaded, "
          f"{elapsed * scale / 3600 / 5:.1f} h across 5 shards")
    if STATS["usage_seen"]:
        pin, pout = STATS["prompt_tokens"], STATS["completion_tokens"]
        print(f"          tokens           : {pin:,} in / {pout:,} out "
              f"({STATS['usage_seen']} API responses reported usage)")
        print(f"          output/response  : {pout / STATS['usage_seen']:.1f} tokens average")
        print(f"          projected full   : {pin * scale:,.0f} in / {pout * scale:,.0f} out")
        price = PRICE_PER_1M.get(model)
        if price:
            cost = (pin * price["in"] + pout * price["out"]) / 1e6
            print(f"          projected cost   : ${cost * scale:.2f} USD")
        else:
            print(f"          projected cost   : add '{model}' to PRICE_PER_1M to get a figure")
    else:
        print("          tokens           : this SDK did not report usage")

    budget_report()
    print(f"{line}\n")


def budget_report():
    """Print what the run measured about its own token and latency budget.

    Called from the pilot report and again at the end of a full run. A full run is the largest
    sample this benchmark will ever take of a provider's behaviour, and printing it only for
    pilots threw that away — the numbers that finally explained Gemma came from a full run's logs,
    reconstructed by hand from row counts and timeout lines because nothing recorded them.
    """
    # The mean cannot size max_tokens: half of all calls exceed it by construction. Size from
    # the tail, and size the watchdog from the observed latency of calls that actually returned.
    tokens = percentiles(STATS["completion_lengths"])
    seconds = percentiles(STATS["call_seconds"])
    # Print the header unconditionally. Gating it on "did anything succeed" meant a run in which
    # every single call hung produced no budget block at all — silence, which reads as "fine".
    print("\n[budget]  measured, for the next run's max_tokens and call timeout")
    if not seconds and STATS["timeouts"]:
        print(f"          *** {STATS['timeouts']} attempts, ZERO returned. No latency or token "
              f"distribution exists to size from. Every call hit the {HARD_CALL_TIMEOUT}s ceiling; "
              f"the provider, the model id or the ceiling itself is wrong.")
    if not seconds and not STATS["timeouts"]:
        print("          no calls were made")
    if tokens:
        print(f"          output tokens    : median {tokens['median']}  p90 {tokens['p90']}  "
              f"p99 {tokens['p99']}  max {tokens['max']}  (n={tokens['n']})")
        suggested = int(tokens["p99"] * 1.5)
        print(f"          suggested max_tokens : {suggested}  (p99 x 1.5)")
        if STATS["truncated"]:
            # The distribution is censored: every truncated call was cut off AT the current cap, so
            # the true p99 is unknown and larger than what was observed. Treating the suggestion as
            # a target rather than a lower bound would lock in the truncation it is meant to fix.
            print(f"          truncated at the cap : {STATS['truncated']}  *** these answers were "
                  f"cut off, so the tail above is CENSORED and the suggestion is a LOWER BOUND — "
                  f"raise the cap and re-measure")
        elif STATS["finish_reason_seen"]:
            print(f"          truncated at the cap : 0 of {STATS['finish_reason_seen']} checked "
                  f"(measured — the tail above is real)")
        else:
            # The distinction that stops a never-measured zero from reading as a clean bill.
            print("          truncated at the cap : UNKNOWN — this runner never passes "
                  "finish_reason, so truncation was never checked. The tail above may be censored. "
                  "Pass finish_reason_from(response) to record_call to find out.")
    if seconds:
        print(f"          call latency (s) : median {seconds['median']:.1f}  p90 {seconds['p90']:.1f}"
              f"  p99 {seconds['p99']:.1f}  max {seconds['max']:.1f}  (n={seconds['n']})")
    if seconds and STATS["timeouts"]:
        attempts = seconds["n"] + STATS["timeouts"]
        hang_rate = STATS["timeouts"] / attempts
        wasted = STATS["timeouts"] * HARD_CALL_TIMEOUT
        print(f"          watchdog kills   : {STATS['timeouts']} of {attempts} attempts "
              f"({hang_rate * 100:.1f}%), {wasted / 60:.0f} min at the {HARD_CALL_TIMEOUT}s ceiling")
        # The diagnosis that is easy to get backwards. If the slowest call that RETURNED is far
        # under the ceiling, the killed calls were not slow generations approaching the limit —
        # they were connections that produced nothing. Capping max_tokens does not touch those;
        # only a lower ceiling does. Getting this wrong costs a whole run.
        # Latency alone cannot separate the two, and reading it that way is what produced a wrong
        # call here once already. A run whose answers are being truncated shows FAST successes —
        # the cap cuts them short — which looks exactly like "hung connections" if you only look
        # at how long the survivors took. Truncation and the token tail have to be consulted too.
        tok_rate = (sum(STATS["completion_lengths"]) / sum(STATS["call_seconds"])
                    if STATS["call_seconds"] and STATS["completion_lengths"] else 0)
        if tok_rate:
            print(f"          throughput       : {tok_rate:.1f} output tok/s over calls that "
                  f"returned — a call using the full budget takes budget/{tok_rate:.1f} s, which "
                  f"must sit well inside the {HARD_CALL_TIMEOUT}s ceiling")
        if STATS["truncated"]:
            print(f"          diagnosis        : INCONCLUSIVE — {STATS['truncated']} responses "
                  f"were truncated, so the observed latency is of shortened calls and cannot be "
                  f"read as evidence about the killed ones. Raise max_tokens, re-measure, then "
                  f"diagnose.")
        elif seconds["max"] < HARD_CALL_TIMEOUT * 0.5:
            floor = max(20, int(seconds["max"] * 2))
            print(f"          diagnosis        : HUNG CONNECTIONS, not slow generation — the "
                  f"slowest call that returned took {seconds['max']:.0f}s, well under the "
                  f"{HARD_CALL_TIMEOUT}s ceiling, and nothing was truncated")
            print(f"          suggested timeout: set_call_timeout({floor})  (2x the slowest real "
                  f"call); at this hang rate that recovers "
                  f"{STATS['timeouts'] * (HARD_CALL_TIMEOUT - floor) / 60:.0f} min")
        else:
            print("          diagnosis        : calls are genuinely running to the ceiling — cap "
                  "max_tokens first, and only then lower the timeout")


# ── The 5% sample rerun (.claude/references/sample10-plan.md § WP6) ───────────────────────────────
#
# Everything below is used only by the three sample runners (NEG_Qwen_DeepInfra, NEG_Gemma_DeepInfra,
# NEG_Deepseek: `*_neg_sample.py`), which refuse to run without --tag sample5 / smoke-sample5. They
# call the client with the SDK's own retries off (max_retries=0) and make up to SAMPLE_ATTEMPTS
# attempts here instead, so a row's n_attempts and latency_s are true (script-skeleton.md §4).
#
# n_attempts here keeps this core's meaning: every HTTP request the row made, CutRetry's stage calls
# included — not bbh's, where an answered row made n_attempts + cut_retry + forced_answer calls.
# prompt_tokens / completion_tokens / reasoning_tokens are already summed over every request that
# returned usage, so they are what bbh calls billed_*; a resumed failed row adds prior_*.

SAMPLE_ATTEMPTS = 5
_RUNNER_CONFIG = [None]
# A reply cut off by the backend rather than by max_tokens: retried, never an answer
# (provider-gotchas.md § OpenRouter; DeepSeek's documented equivalent).
INTERRUPTED_FINISH = ("error", "insufficient_system_resource")
_THINK_TAG = re.compile(r"<\|?\s*/?\s*think\s*\|?>", re.IGNORECASE)

# Present, with these values, on every sample row before its calls fill them. prior_* are filled
# only on a row that replaced a failed one (fold_prior).
SAMPLE_ROW_DEFAULTS = {
    "served_model": None, "reasoning_chars": 0, "think_tag_calls": 0, "attempts_without_usage": 0,
    "billed_estimated_cost": None, "reasoning_fallback_calls": 0, "cut_retry": False,
    "forced_answer": False, "halted": None,
    "prior_failed_runs": 0, **{f"prior_{key}": None for key in PRIOR_SUMS},
}
CUT_MARKS = tuple(f"{stage}_{what}" for stage in ("first", "retry", "forced")
                  for what in ("finish_reason", "completion_tokens", "reasoning_tokens", "latency_s")) + (
    "first_response", "retry_response", "forced_reasoning_chars")


def set_runner_config(config):
    """A sample runner's own config — route, parameters, ceiling texts. Call before parse_cli: it is
    written to run_config.json on a first start and a resume under a different one is refused."""
    _RUNNER_CONFIG[0] = json.loads(json.dumps(config, sort_keys=True))


def enable_sample_fields(**constant):
    """The sample row fields on top of enable_row_fields'; `constant` (the tag, the seed) goes on
    every row, with `cut_retry_runner` — so a reader can apply sample_row_done to a row alone. Call
    after set_runner_config."""
    enable_row_fields()
    _SAMPLE["on"] = True
    _SAMPLE["constant"] = dict(constant, cut_retry_runner=is_cut_retry_runner())


def require_sample_tag(args):
    """A sample runner's config is not the one behind any reported number, so its rows must never
    reach results/<task>/ — refuse every invocation but the sample's."""
    if args.tag not in SAMPLE_DIRS:
        raise SystemExit("this runner is for the sample rerun only: --tag sample5 --subsample "
                         "../sample5.json (or --tag smoke-sample5 with a subset of it)")


def row_note(**fields):
    """Into the sample row in flight, if there is one; a no-op for every other run."""
    if "cut_retry" in _ROW:
        _ROW.update(fields)


def note_fallback():
    """A DeepSeek reply whose answer was taken from reasoning_content (content empty, not cut)."""
    if "reasoning_fallback_calls" in _ROW:
        _ROW["reasoning_fallback_calls"] += 1


def reply_meta(response):
    """What an OpenAI-compatible response says about itself. Never raises, so a reply with usage
    but no choices is still billed before anything reads it."""
    choices = getattr(response, "choices", None) or []
    message = getattr(choices[0], "message", None) if choices else None
    reasoning_text = (getattr(message, "reasoning_content", None)
                      or getattr(message, "reasoning", None))
    cost = getattr(getattr(response, "usage", None), "estimated_cost", None)   # DeepInfra's dollars
    return {"usage": usage_from(response),
            "finish_reason": finish_reason_from(response),
            "reasoning_tokens": reasoning_from(response),
            "reasoning_chars": len(reasoning_text) if isinstance(reasoning_text, str) else 0,
            "think_tag": bool(_THINK_TAG.search(str(getattr(message, "content", None) or ""))),
            "served_model": str(getattr(response, "model", "") or "") or None,
            "estimated_cost": cost if isinstance(cost, (int, float)) and not isinstance(cost, bool)
            else None}


def _book(meta):
    """A returned reply's row fields: reasoning text and <think> tags summed over the row's calls,
    the model that answered, DeepInfra's estimated_cost summed, a reply without usage counted."""
    if "reasoning_chars" not in _ROW:
        return
    _ROW["reasoning_chars"] += meta["reasoning_chars"]
    _ROW["think_tag_calls"] += int(meta["think_tag"])
    if meta["served_model"]:
        _ROW["served_model"] = meta["served_model"]
    if meta["estimated_cost"] is not None:
        _ROW["billed_estimated_cost"] = (_ROW["billed_estimated_cost"] or 0) + meta["estimated_cost"]
    if not meta["usage"][2]:
        _ROW["attempts_without_usage"] += 1


THINKING_ADVICE = ("The thinking-off config did not hold. Do not resubmit: archive the sample "
                   "folder, ask the planner, then delete this file — a new run refuses to start "
                   "while it exists (exit 3, as in bbh, MMLU and DocVQA).")


def halt_thinking(detail):
    """Qwen and Gemma run thinking-off (sample10-plan.md, D1 = B). A reply carrying reasoning —
    text, a <think> tag or reasoning tokens — means the config did not hold. Exit 3. The row in
    flight is written failed, its reasoning on it, `halted: THINKING`; the marker is never cleared
    by a new run, which refuses to start while it exists (_check_sample_start)."""
    _halt("THINKING", "THINKING_HALT.txt", detail, THINKING_ADVICE, code=3)


def sample_call(request, read, sent, stage, model, script_dir, thinking_off=False, sleep=0.0,
                max_attempts=SAMPLE_ATTEMPTS):
    """One stage of a sample row: up to `max_attempts` HTTP requests, each with the whole watchdog
    ceiling. `request(sent, stage)` makes the call; `read(response, stage)` returns (answer,
    handback) — what scores, and what CutRetry hands back if the reply was cut (the visible text, or
    DeepSeek's reasoning_content). An exception, an empty reply or a backend-interrupted one is
    retried; a reply cut at max_tokens is returned as it is, for CutRetry to judge. Returns a dict,
    or None when every attempt failed."""
    for attempt in range(max_attempts):
        rearm_call_timeout()
        try:
            started = time.monotonic()
            response = request(sent, stage)
            latency = round(time.monotonic() - started, 3)
        except Exception as error:
            record_error()
            print(f"[{model}] {stage}: API error ({attempt + 1}/{max_attempts}): "
                  f"{type(error).__name__}: {error}", flush=True)
            halt_on_billing(error, model, script_dir)
            if attempt + 1 < max_attempts:
                backoff_sleep(retry_delay(error, attempt=attempt))
            continue
        meta = reply_meta(response)
        _book(meta)
        prompt, completion, seen = meta["usage"]
        finish, reasoning = meta["finish_reason"], meta["reasoning_tokens"]
        if thinking_off and (meta["reasoning_chars"] or meta["think_tag"] or (reasoning or 0) > 0):
            record_usage(prompt, completion, seen, finish, reasoning)
            halt_thinking(f"{stage} call: reasoning_content {meta['reasoning_chars']} chars, "
                          f"<think> tag {meta['think_tag']}, reasoning_tokens {reasoning}")
        try:
            answer, handback = read(response, stage)
        except Exception as error:          # no choices: billed above, nothing to read
            print(f"[{model}] {stage}: unreadable reply: {type(error).__name__}: {error}", flush=True)
            answer, handback = "", ""
        answer, handback = (answer or "").strip(), (handback or "").strip()
        if finish in INTERRUPTED_FINISH or not (answer or (finish == "length" and handback)):
            record_usage(prompt, completion, seen, finish, reasoning)
            record_empty()
            print(f"[{model}] {stage}: empty or interrupted reply ({attempt + 1}/{max_attempts}), "
                  f"finish_reason={finish}, retrying", flush=True)
            if attempt + 1 < max_attempts:
                backoff_sleep(5)
            continue
        record_call(prompt, completion, seen, finish_reason=finish, reasoning_tokens=reasoning,
                    latency_s=latency)
        if sleep:
            # Outside the watchdog: a reply that landed just under the ceiling must not be killed
            # by the pacing after it, then called and billed again.
            backoff_sleep(sleep)
        return {"answer": answer, "handback": handback, "finish_reason": finish,
                "completion_tokens": completion if seen else None, "reasoning_tokens": reasoning,
                "reasoning_chars": meta["reasoning_chars"], "latency_s": latency}
    print(f"[{model}] {stage}: all {max_attempts} attempts failed, giving up on this item", flush=True)
    return None


class CutRetry:
    """What a sample row whose reply hits the output cap gets — the user's rule of 2026-11-13
    ("让他第二次重新跑的时候，不要超出这个思考的上限…如果说他就是不受约束，那就直接回答"), as
    plan_eval_core.CutRetry and bbh_eval_core.CutRetry do it (prompt-ceiling.md):

    1. **The call as configured**, the runner's prompt ceiling as a second system message, after the
       core's own (PlanBench's placement; this core's prompts all lead with a system message). A
       reply that ends any way but `length` is the row's answer.
    2. **Cut at the cap: called again, fresh**, with `retry_ceiling` in its place. The row carries
       `cut_retry: true` and `first_*`, `first_response` being the cut call's text.
    3. **Cut again, with something to hand back: the forced answer.** The handback goes back as an
       assistant turn, then `force_prompt`, in a call the runner caps at `answer_max`. The row
       carries `forced_answer: true`, `retry_*` and `forced_*`; its `finish_reason` is the forced
       call's.

    `stage_call(sent, stage)` is sample_call for one stage ("first", "retry", "forced"). Each stage
    gets its own attempts and its own watchdog ceiling. The marks describe the call that produced
    the row's answer: a parse re-call (call_and_parse) starts them afresh, while tokens and
    n_attempts keep summing over every request."""

    def __init__(self, ceiling, retry_ceiling, force_prompt, answer_max):
        self.ceiling, self.retry_ceiling = ceiling, retry_ceiling
        self.force_prompt, self.answer_max = force_prompt, answer_max

    @staticmethod
    def with_system(messages, text):
        """After a leading system message if there is one, else first; the rest stays untouched."""
        head = 1 if messages and messages[0].get("role") == "system" else 0
        return messages[:head] + [{"role": "system", "content": text}] + messages[head:]

    def config(self, **forced_extra):
        """What this adds to the runner's config, and so to run_config.json."""
        return {"prompt_ceiling": self.ceiling,
                "cut_retry": {"prompt": self.retry_ceiling, "when": "the first call ends at length"},
                "forced_answer": dict({"prompt": self.force_prompt, "max_tokens": self.answer_max,
                                       "when": "the second call also ends at length, with text to "
                                               "hand back"}, **forced_extra)}

    def __call__(self, messages, stage_call, model=""):
        for key in CUT_MARKS:
            _ROW.pop(key, None)
        row_note(cut_retry=False, forced_answer=False)
        first = stage_call(self.with_system(messages, self.ceiling), "first")
        if first is None or first["finish_reason"] != "length":
            return None if first is None else first["answer"]
        row_note(cut_retry=True, first_finish_reason=first["finish_reason"],
                  first_completion_tokens=first["completion_tokens"],
                  first_reasoning_tokens=first["reasoning_tokens"],
                  first_latency_s=first["latency_s"], first_response=first["answer"])
        print(f"[{model}] reply reached the cap ({first['completion_tokens']} tokens): called "
              f"again with the retry ceiling", flush=True)
        retry_sent = self.with_system(messages, self.retry_ceiling)
        second = stage_call(retry_sent, "retry")
        if second is None:
            return None
        row_note(retry_finish_reason=second["finish_reason"],
                  retry_completion_tokens=second["completion_tokens"],
                  retry_reasoning_tokens=second["reasoning_tokens"],
                  retry_latency_s=second["latency_s"])
        if second["finish_reason"] != "length" or not second["handback"]:
            return second["answer"]
        row_note(retry_response=second["answer"])
        print(f"[{model}] retry reached the cap too ({second['completion_tokens']} tokens): forced "
              f"answer", flush=True)
        third = stage_call(retry_sent + [{"role": "assistant", "content": second["handback"]},
                                         {"role": "user", "content": self.force_prompt}], "forced")
        if third is None:
            return None
        row_note(forced_answer=True, forced_finish_reason=third["finish_reason"],
                  forced_completion_tokens=third["completion_tokens"],
                  forced_reasoning_tokens=third["reasoning_tokens"],
                  forced_reasoning_chars=third["reasoning_chars"],
                  forced_latency_s=third["latency_s"])
        print(f"[{model}] forced answer: {third['completion_tokens']} tokens, "
              f"finish={third['finish_reason']}", flush=True)
        return third["answer"]


def negotiate_sample(client, model, wanted, args, script_dir, fixed=None, required=None):
    """negotiate() for a sample runner, which then refuses to run unless every `required` parameter
    was accepted as asked, and refuses to resume a tag whose first start accepted something else.
    The accepted set is written to <sample folder>/negotiated_params.json."""
    print(f"negotiating parameter surface for {model} ...", flush=True)
    try:
        # The probe writes no row, so it keeps the SDK's own retries: a transient 5xx here would
        # otherwise end the job before the first item.
        params, notes = negotiate(client.with_options(max_retries=2), model, wanted, fixed=fixed)
    except Exception as error:
        halt_on_billing(error, model, script_dir)
        raise
    print(f"  accepted: {params}" + (f"  [{'; '.join(notes)}]" if notes else ""), flush=True)
    wrong = {key: params.get(key) for key, value in (required or {}).items()
             if params.get(key) != value}
    if wrong:
        raise SystemExit(f"{model}: required parameters not accepted as asked — got {wrong}, asked "
                         f"{required}. The settled config cannot run; not starting.")
    root = tag_root(script_dir, args.tag)
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, "negotiated_params.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            first = json.load(handle).get("accepted")
        if first != params:
            raise SystemExit(f"{os.path.basename(root)} started with {first}, the provider now "
                             f"accepts {params}; archive the folder before rerunning.")
    with open(path, "w") as handle:
        json.dump({"model": model, "asked": wanted, "accepted": params, "fixed": fixed,
                   "notes": notes}, handle, indent=2)
    return params


def is_thinking_row(row):
    """A row whose calls came back with reasoning: text, a <think> tag, or reasoning tokens."""
    return any((row.get(k) or 0) > 0 for k in ("reasoning_chars", "think_tag_calls",
                                               "reasoning_tokens"))


def forced_odd(row):
    """A forced answer that filled its own cap or reasoned again (bbh's `forced_odd`): the one
    thing a forced answer may not do. Done — resume does not call it — but read before scoring."""
    return bool(row.get("forced_answer") and (row.get("finish_reason") == "length"
                                              or row.get("forced_reasoning_chars")
                                              or row.get("forced_reasoning_tokens")))


def sample_thinking_rows(root, stem, tasks=("desire", "belief", "intention")):
    """The stored rows of a sample folder that show thinking, for a thinking-off runner."""
    found = []
    for task in tasks:
        found += [r for r in load_checkpoint(os.path.join(root, task, stem + ".jsonl"))[1]
                  if is_thinking_row(r)]
    return found


def sample_audit(root, tasks, stem, data, thinking_off=False):
    """What a sample run left on disk, per task, against the rows the dialogues define. Returns the
    exit code, the plan's convention (bbh, MMLU, DocVQA): 3 — a thinking-off run holds a row that
    thought (the halt stops it first; this is the backstop); 1 — a task is short, or holds failed or
    unfinished rows (unfinished: a CutRetry runner's only, sample_row_done): resubmit, resume calls
    exactly those; 2 — a forced answer filled its cap or reasoned again: read those rows; else 0.
    A row of a runner without CutRetry that ended at max_tokens is done; the `length` column shows it."""
    expected = {"desire": 2 * len(data), "belief": 2 * len(data),
                "intention": sum(1 if s["utterance2_intent"] == "None" else 2 for s in data)}
    short = failed = unfinished = odd = thinking = 0
    print("\n[sample audit]  task       rows/expected  failed  unfinished  length  no-parse  "
          "cut_retry  forced  forced-odd  thinking")
    for task in tasks:
        _, rows = load_checkpoint(os.path.join(root, task, stem + ".jsonl"))
        n_failed = sum(1 for r in rows if not str(r.get("raw_response") or "").strip())
        n_unfinished = sum(1 for r in rows if not sample_row_done(r)) - n_failed
        n_odd = sum(1 for r in rows if forced_odd(r))
        n_thinking = sum(1 for r in rows if is_thinking_row(r)) if thinking_off else 0
        print(f"                {task:<10} {len(rows):>5}/{expected[task]:<7} {n_failed:>6} "
              f"{n_unfinished:>11} {sum(1 for r in rows if r.get('finish_reason') == 'length'):>7} "
              f"{sum(1 for r in rows if not r.get('parse_ok')):>9} "
              f"{sum(1 for r in rows if r.get('cut_retry')):>10} "
              f"{sum(1 for r in rows if r.get('forced_answer')):>7} {n_odd:>11} {n_thinking:>9}")
        short += len(rows) != expected[task]
        failed, unfinished = failed + n_failed, unfinished + n_unfinished
        odd, thinking = odd + n_odd, thinking + n_thinking
    if thinking:
        print(f"  exit 3: THINKING CAME BACK ON in {thinking} row(s) — do not resubmit; archive the "
              f"folder and ask the planner", flush=True)
        return 3
    if short or failed or unfinished:
        print(f"  exit 1: {failed} failed and {unfinished} unfinished row(s), {short} short task(s) — "
              f"resubmit the same command; resume calls exactly those, keeping their history",
              flush=True)
        return 1
    if odd:
        print(f"  exit 2: {odd} forced answer(s) filled their cap or reasoned again — read them "
              f"before scoring", flush=True)
        return 2
    print("  complete: every row present and answered", flush=True)
    return 0


def parse_cli(default_model, script_file):
    """The command line every runner shares, parsed and validated.

    A runner that probes its model or writes a provenance file before run_cli calls this first,
    so an invocation that will be rejected spends no call and leaves nothing behind. Before this
    existed, a mistyped criteria command negotiated, wrote results/negotiated_params_full.json —
    overwriting a real run's record — and only then failed in run_cli's argument check.
    """
    script_dir = os.path.dirname(os.path.abspath(script_file))
    benchmark_root = os.path.dirname(script_dir)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--task", default="all", choices=["desire", "belief", "intention", "all"])
    parser.add_argument("--data", default=os.path.join(benchmark_root, "NegotiationToM.json"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--total-shards", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--pilot", action="store_true",
                        help="run a fraction of the data, write to results/pilot/, print a report")
    parser.add_argument("--pilot-frac", type=float, default=0.10)
    parser.add_argument("--pilot-seed", type=int, default=42)
    # Criteria 4 and 5 (.claude/references/evaluation-criteria.md): repeats and perturbations run
    # on a committed subsample and write to results/<tag>/, never into the main checkpoint.
    parser.add_argument("--tag", help="write to results/<tag>/: rep1..rep5, perturb-<name>, smoke-*; "
                                      "sample5 writes results_sample5/ (smoke-sample5: smoke_sample5/)")
    parser.add_argument("--subsample", help="JSON file whose dialogue_ids this run is limited to")
    parser.add_argument("--perturb", choices=["shuffle", "paraphrase"])
    parser.add_argument("--perturb-seed", type=int, default=42)
    args = parser.parse_args()
    if args.tag in SAMPLE_DIRS:
        # The sample rerun's exit codes are bbh's: 1 fix and resubmit, 2 read the forced answers, 3
        # thinking came back. So every refusal below — a resume under another config, rows without
        # run_config.json, the wrong subsample — exits 1, as bbh's SystemExit(msg) does; only
        # argparse's own usage errors, in parse_args above, keep its 2. Every other tag: unchanged.
        def refuse(message):
            parser.print_usage(sys.stderr)
            raise SystemExit(f"{parser.prog}: error: {message}")
        parser.error = refuse
    if not 0 <= args.shard < args.total_shards:
        parser.error("--shard must be in [0, --total-shards)")
    if args.pilot and not 0 < args.pilot_frac <= 1:
        parser.error("--pilot-frac must be in (0, 1]")
    # An allow-list, not a deny-list: "shard0of5", "full" or "desire" would name another run's
    # record files or land inside the main results/<task>/ folders.
    # sample5 is the 5% sample rerun (sample10-plan.md, the user's rule of 2026-11-30), which writes
    # beside results/, not in it (SAMPLE_DIRS); smoke-sample5, already a smoke-<name>, is its smoke.
    if args.tag is not None and not re.fullmatch(
            r"rep[1-9][0-9]*|perturb-(shuffle|paraphrase)|smoke-[A-Za-z0-9_-]+|sample5", args.tag):
        parser.error("--tag must be rep<N>, perturb-shuffle, perturb-paraphrase, sample5 or "
                     "smoke-<name>")
    # Only a sample runner (*_neg_sample.py, which registers its config first) may write a sample
    # folder: a legacy runner under --tag sample5 would fill NEG_Deepseek/results_sample5/ with
    # deepseek-reasoner rows at the reported config.
    if args.tag in SAMPLE_DIRS and _RUNNER_CONFIG[0] is None:
        parser.error(f"--tag {args.tag} is the sample rerun's: only a *_neg_sample.py runner takes it")
    if (args.subsample or args.perturb) and not args.tag:
        parser.error("--subsample and --perturb need --tag: they must never write the main results")
    if args.tag and not args.subsample:
        parser.error("--tag needs --subsample: a tagged run without one is a full run misfiled")
    if args.tag and args.pilot:
        parser.error("--tag and --pilot are different subsets; use one")
    # The tag names what the rows ARE, so a perturbed run cannot be filed as a repeat or the
    # reverse — the analysis reads the condition from the directory name.
    if bool(args.perturb) != bool(args.tag and args.tag.startswith("perturb-")) or (
            args.perturb and args.tag != f"perturb-{args.perturb}"):
        parser.error("--perturb X requires --tag perturb-X, and a perturb-* tag requires --perturb")
    if args.subsample:
        # Here, not in run_cli: by then a runner has already probed and written its record file.
        try:
            with open(args.subsample, encoding="utf-8") as handle:
                wanted = json.load(handle)["dialogue_ids"]
            with open(args.data, encoding="utf-8") as handle:
                known = {sample["dialogue_id"] for sample in json.load(handle)}
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(f"--subsample {args.subsample}: {type(error).__name__}: {error}")
        missing = [d for d in wanted if d not in known]
        if not wanted or missing or len(set(wanted)) != len(wanted):
            parser.error(f"--subsample {args.subsample}: {len(wanted)} ids, {len(missing)} not in the "
                         f"data, {len(wanted) - len(set(wanted))} duplicated")
        if args.tag in SAMPLE_DIRS:
            _check_sample_subsample(parser, args, wanted, benchmark_root)
    if args.tag and args.total_shards > 1:
        # Shards of one tag write _shardNofM checkpoints beside each other with the same uids, and
        # an analysis globbing results/<tag>/<task>/ would count them twice. 300 rows need none.
        parser.error("a tagged run is not sharded")
    # Every marker this run writes or clears carries its tag, including a halt during a runner's
    # probe call, which happens before run_cli.
    _RUN_CONTEXT["tag"] = args.tag
    PERTURB["name"], PERTURB["seed"] = args.perturb, args.perturb_seed
    if args.tag:
        _check_tag_config(parser, args, tag_root(script_dir, args.tag))
    if args.tag in SAMPLE_DIRS:
        _check_sample_start(args, script_dir)
    return args


def _check_sample_start(args, script_dir):
    """Exit 3 before any call while a thinking-off sample run is known to have thought: its
    THINKING_HALT marker exists (never cleared by a new run), or — the marker deleted without the
    rows being archived — a stored row shows thinking, in which case the marker is written again.
    bbh_eval_core.sample_main does the same."""
    marker = os.path.join(script_dir, f"{args.tag}_THINKING_HALT.txt")
    if os.path.exists(marker):
        print(f"{marker} exists: an earlier run came back thinking on a route where it must not. "
              "Read it, archive the sample folder, and delete the marker first.", flush=True)
        raise SystemExit(3)
    if not (_RUNNER_CONFIG[0] or {}).get("thinking_off"):
        return
    rows = sample_thinking_rows(tag_root(script_dir, args.tag), model_slug(args.model))
    if rows:
        _RUN_CONTEXT["model"], _RUN_CONTEXT["script_dir"] = args.model, script_dir
        _halt("THINKING", "THINKING_HALT.txt",
              f"{len(rows)} stored row(s) show thinking, e.g. {rows[0]['uid']}: reasoning_chars "
              f"{rows[0].get('reasoning_chars')}, think_tag_calls {rows[0].get('think_tag_calls')}, "
              f"reasoning_tokens {rows[0].get('reasoning_tokens')}", THINKING_ADVICE, code=3)


def _check_sample_subsample(parser, args, wanted, benchmark_root):
    """sample5 runs sample5.json and nothing else, so its folder can only ever hold the sample; its
    smoke runs a subset of it, so a smoke row is always a row the real run will also make."""
    sample_file = os.path.join(benchmark_root, "sample5.json")
    if args.tag == "sample5":
        if os.path.realpath(args.subsample) != os.path.realpath(sample_file):
            parser.error(f"--tag sample5 runs {sample_file} only, not {args.subsample}")
        return
    try:
        with open(sample_file, encoding="utf-8") as handle:
            sample = set(json.load(handle)["dialogue_ids"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"{sample_file}: {type(error).__name__}: {error}")
    outside = [d for d in wanted if d not in sample]
    if outside:
        parser.error(f"--tag {args.tag}: {len(outside)} ids are not in sample5.json, e.g. {outside[:3]}")


def _check_tag_config(parser, args, tag_dir):
    """A tag resumes only under the configuration it started with. Resume keeps every uid already
    written, so a different subsample, seed, model or prompt text would leave two configurations in
    one folder with nothing to say so. Checked here, before a runner probes and rewrites its
    negotiated_params_<tag>.json — a refused resume must not replace the record of the rows it
    protects. The config is kept on args for run_cli to write on a first start."""
    with open(args.subsample, "rb") as handle:
        subsample_md5 = hashlib.md5(handle.read()).hexdigest()
    args.tag_config = {"tag": args.tag, "model": args.model, "perturb": args.perturb,
                       "perturb_seed": args.perturb_seed, "subsample": args.subsample,
                       "subsample_md5": subsample_md5, "prompt_fingerprint": prompt_fingerprint()}
    # A sample runner's own config — client route, parameters, the prompt ceiling it adds to the
    # core's prompts — is not in the fingerprint, so it is compared too. Absent for every other run.
    if _RUNNER_CONFIG[0] is not None:
        args.tag_config["runner_config"] = _RUNNER_CONFIG[0]
    where = os.path.relpath(tag_dir, os.path.dirname(os.path.dirname(tag_dir))
                            if args.tag not in SAMPLE_DIRS else os.path.dirname(tag_dir))
    config_path = os.path.join(tag_dir, "run_config.json")
    if os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as handle:
            stored = json.load(handle)
        changed = sorted(k for k in ("model", "perturb", "perturb_seed", "subsample_md5",
                                     "prompt_fingerprint", "runner_config")
                         if stored.get(k) != args.tag_config.get(k))
        if changed:
            parser.error(f"{where} was started with a different {', '.join(changed)}; "
                         "archive it (results_archive_<what>_<UTC>) before rerunning")
    elif glob.glob(os.path.join(tag_dir, "**", "*.jsonl"), recursive=True):
        parser.error(f"{where} holds rows but no run_config.json, so what produced "
                     "them is unknown; archive it before rerunning")


def run_tag_of(args):
    """The name a run's per-run files carry: its tag, "pilot", its shard, or "full"."""
    if args.tag:
        return args.tag
    if args.pilot:
        return "pilot"
    return f"shard{args.shard}of{args.total_shards}" if args.total_shards > 1 else "full"


def run_cli(call_api, default_model, script_file):
    script_dir = os.path.dirname(os.path.abspath(script_file))
    args = parse_cli(default_model, script_file)

    with open(args.data, encoding="utf-8") as handle:
        data = json.load(handle)
    n_full = len(data)

    if args.pilot:
        k = max(1, round(n_full * args.pilot_frac))
        # Shuffle once with a fixed seed, then take a prefix — so a smaller --pilot-frac yields a
        # strict subset of a larger one. (random.sample would return an unrelated set instead,
        # making a cheaper pilot for a slow model incomparable with the others.)
        order = list(range(n_full))
        random.Random(args.pilot_seed).shuffle(order)
        data = [data[i] for i in order[:k]]
        print(f"[pilot] {k}/{n_full} dialogues ({k / n_full * 100:.1f}%), seed={args.pilot_seed}")

    if args.subsample:
        with open(args.subsample, encoding="utf-8") as handle:
            wanted = json.load(handle)["dialogue_ids"]
        by_id = {sample["dialogue_id"]: sample for sample in data}
        missing = [d for d in wanted if d not in by_id]
        if missing:
            raise SystemExit(f"--subsample names {len(missing)} dialogue_ids not in the data, "
                             f"e.g. {missing[:3]}")
        data = [by_id[d] for d in wanted]
        print(f"[subsample] {len(data)}/{n_full} dialogues from {args.subsample}")

    if args.tag:
        # What produced the rows, beside them, so a tagged directory audits without the command
        # line that made it. parse_cli has already refused a resume under a different config.
        tag_dir = tag_root(script_dir, args.tag)
        config_path = os.path.join(tag_dir, "run_config.json")
        if os.path.exists(config_path):
            print(f"[{args.tag}] resuming under the configuration it started with", flush=True)
        else:
            os.makedirs(tag_dir, exist_ok=True)
            with open(config_path, "w") as handle:
                json.dump({**args.tag_config, "n_dialogues": len(data),
                           "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, handle, indent=2)

    # Name the run before any call can fail, so every halt path can write its marker into this
    # model's own folder, and drop any marker left by a previous run rather than inheriting it.
    set_run_context(args.model, script_dir)
    clear_stale_halt_markers(script_dir)
    if args.tag in SAMPLE_DIRS:
        # SLURM ends a job (wall clock, scancel) with SIGTERM, whose default skips every `finally`.
        # As SystemExit(143) the row in flight is written (call_for_row) and the file saved. Not
        # yet seen to fire on Quest (quest-cluster.md), so --save-every 1 stays the real guard.
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))

    tasks = ["desire", "belief", "intention"] if args.task == "all" else [args.task]
    started = time.time()
    for task in tasks:
        globals()[f"run_{task}"](
            data, call_api, args.model, script_dir, args.shard, args.total_shards,
            args.save_every, args.pilot, args.tag,
        )
    elapsed = time.time() - started

    tag = f"_shard{args.shard}of{args.total_shards}" if args.total_shards > 1 else ""
    stem = model_slug(args.model) + tag
    if args.task == "all":
        results_root = (tag_root(script_dir, args.tag) if args.tag in SAMPLE_DIRS else
                        os.path.join(script_dir, "results",
                                     args.tag or ("pilot" if args.pilot else "")))
        summary = []
        for task in ("desire", "belief", "intention"):
            path = os.path.join(results_root, task, stem + "_overall.csv")
            if os.path.exists(path):
                summary.extend(pd.read_csv(path).to_dict("records"))
        summary_path = os.path.join(results_root, stem + "_negotiation_overall.csv")
        pd.DataFrame(summary, columns=["metric", "score"]).to_csv(summary_path, index=False)

    if args.pilot or args.tag:
        pilot_report(args.model, tasks, script_dir, stem, len(data), n_full, elapsed,
                     subdir=args.tag or "pilot",
                     root=tag_root(script_dir, args.tag) if args.tag in SAMPLE_DIRS else None)
        if args.tag in SAMPLE_DIRS:
            sys.exit(sample_audit(tag_root(script_dir, args.tag), tasks, stem, data,
                                  thinking_off=bool((_RUNNER_CONFIG[0] or {}).get("thinking_off"))))
    else:
        # A full run is the largest sample of provider behaviour this benchmark ever takes. Print
        # the same budget block so the next run's max_tokens and timeout can be set from it rather
        # than reconstructed from row counts and log lines after the fact.
        print(f"\n[{args.model}] shard {args.shard} finished in {elapsed / 60:.1f} min")
        budget_report()
