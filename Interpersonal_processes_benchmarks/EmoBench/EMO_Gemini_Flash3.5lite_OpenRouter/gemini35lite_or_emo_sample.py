"""Gemini 3.5 Flash-Lite via OpenRouter — EmoBench runner for the 10% sample rerun. **The project's Gemini.**

Exists only for the sample (`.claude/references/sample10-plan.md`, WP5): the 41 English items of
`../sample10.json`, written to `results_sample10/` (a `--limit` smoke to `smoke_sample10/`), every row
carrying the per-row usage fields and the billed ledger. No prompt, no scorer and no run loop here —
all of that is `../emo_sample_core.py`, identical for every model. **`gemini35lite_or_emo_eval.py`
beside this file and its `results/` are the reported run and stay untouched**; a sample run never
reads or writes `results/`.

Config — today's settled one (the user's D1 = B, 2026-11-15; `model-parameters.md` § Settled — the
project's Gemini), which is also what produced the reported EmoBench number:
`reasoning.effort="minimal"` in `extra_body` (fixed: sent on every call, never negotiated),
`max_tokens=2048` (**measured on EmoBench**: the settled block's cap, 0 thinking tokens over 400 items),
`seed=42`, **no `temperature`** (unset, 0.0 and 0.6 scored the same). `max_tokens` and `seed` are
`required`: a negotiation that drops or changes either stops the run. No prompt ceiling and no
`CutRetry` — the API caps thinking here. The backend OpenRouter routed to is on every row (`backend`).
"""

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(MODEL_DIR))
import emo_sample_core as core  # noqa: E402

load_dotenv(core.ENV_PATH)
api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    sys.exit("OPENROUTER_API_KEY is not set in EmoBench/.env")
# max_retries=0: the SDK's own hidden retries would make n_attempts and latency_s lie; the core makes
# up to 5 attempts itself (script-skeleton.md §4).
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key, timeout=400, max_retries=0)

WANTED = {"max_tokens": 2048, "seed": 42}
FIXED = {"extra_body": {"reasoning": {"effort": "minimal"}}}


def once(messages, model, params):
    r = core.create(client, model=model, messages=messages, **FIXED, **params)
    meta = core.openai_meta(r)           # first: the usage is billed even if the body is malformed
    return r.choices[0].message.content, meta


if __name__ == "__main__":
    args = core.sample_parser("EmoBench 10% sample — Gemini 3.5 Flash-Lite (OpenRouter, effort minimal)",
                              "google/gemini-3.5-flash-lite").parse_args()
    raise SystemExit(core.run_sample(
        args, model_dir=MODEL_DIR, client=client, once=once, wanted=WANTED, fixed=FIXED,
        required=dict(WANTED), call_timeout=300, extra_config={"route": "openrouter"}))
