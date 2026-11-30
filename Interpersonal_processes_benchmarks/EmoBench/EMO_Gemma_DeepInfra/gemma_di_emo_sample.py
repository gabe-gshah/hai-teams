"""Gemma 4 31B via DeepInfra — EmoBench runner for the 10% sample rerun. **The project's Gemma slot.**

Exists only for the sample (`.claude/references/sample10-plan.md`, WP5): the 41 English items of
`../sample10.json`, written to `results_sample10/` (a `--limit` smoke to `smoke_sample10/`), every row
carrying the per-row usage fields and the billed ledger. No prompt, no scorer and no run loop here —
all of that is `../emo_sample_core.py`, identical for every model. **`../EMO_Gemma/` keeps the legacy
script and the reported rows, untouched**: they ran on Together at `temperature=0.6` with no output
cap and thinking on by that route's default. This is today's settled config instead (the user's
D1 = B and D2 = DeepInfra, 2026-11-15), so its accuracy may not match the workbook — the drift check
says by how much. A new folder, as bbh, MMLU and DocVQA did, so the two routes never share a folder.

**DeepInfra serves this checkpoint with thinking already off. Pass no reasoning parameter here**:
DeepInfra accepts `reasoning_effort`, and passing it turns thinking back ON (`model-calls.md`). A model
that does not reason gets an explicit output cap (rule 2): **`max_tokens=4096` — chosen, not measured
on EmoBench** (PlanBench's settled cap for this model, as bbh/MMLU/DocVQA took it); `finish_reason` on
the rows says whether it binds. `temperature=0` and `seed=42` pinned; all three `required`. No prompt
ceiling and no `CutRetry`: neither is part of this model's settled config.

**Thinking off is checked, not assumed** (`run_sample(forbid_thinking=True)`): `reasoning_chars`,
`reasoning_tokens` and `think_tag_calls` must all be 0 on every row; any above 0 stops the run at that
row — THINKING CAME BACK ON, the row saved, `sample10_THINKING_HALT.txt`, exit 3.
"""

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(MODEL_DIR))
import emo_sample_core as core  # noqa: E402

load_dotenv(core.ENV_PATH)
api_key = os.getenv("DEEPINFRA_API_KEY")
if not api_key:
    sys.exit("DEEPINFRA_API_KEY is not set in EmoBench/.env")
# max_retries=0: the SDK's own hidden retries would make n_attempts and latency_s lie (script-skeleton.md §4).
client = OpenAI(api_key=api_key, base_url="https://api.deepinfra.com/v1/openai", timeout=300,
                max_retries=0)

WANTED = {"temperature": 0, "max_tokens": 4096, "seed": 42}


def once(messages, model, params):
    r = core.create(client, model=model, messages=messages, **params)
    meta = core.openai_meta(r)           # first: the usage is billed even if the body is malformed
    return r.choices[0].message.content, meta


if __name__ == "__main__":
    args = core.sample_parser("EmoBench 10% sample — Gemma 4 31B (DeepInfra, no reasoning parameter)",
                              "google/gemma-4-31B-it").parse_args()
    raise SystemExit(core.run_sample(
        args, model_dir=MODEL_DIR, client=client, once=once, wanted=WANTED,
        required=dict(WANTED), call_timeout=240, extra_config={"route": "deepinfra"},
        forbid_thinking=True))
