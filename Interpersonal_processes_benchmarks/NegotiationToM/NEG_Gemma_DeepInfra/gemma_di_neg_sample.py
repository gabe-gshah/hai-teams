"""Gemma 4 31B via DeepInfra — NegotiationToM, **the 5% sample rerun only** (2026-11-30).

**There is no scorer, prompt or loop in this file.** The prompts are `neg_eval_core`'s builders, the
ones every NegotiationToM model answered; the scorer is the core's one lenient matcher; the loop,
attempts, halts, resume and files are `neg_eval_core.run_cli` with the sample machinery
(`sample_call`). This file is the client and the settled config — the user's choice for this rerun
(D1 = B, today's settled config; D2 = DeepInfra; `.claude/references/sample10-plan.md`), copied from
`LLMs-Planning_bench/PLAN_Gemma_DeepInfra/gemma_di_plan_eval.py` as the bbh and MMLU sample runners
were.

**Sample-only, beside the speed-comparison runner.** `gemma_di_neg_eval.py` in this folder is the
2026-08-06 Together-vs-DeepInfra comparison (`SPEED_COMPARISON.md`) and is left exactly as it was;
the reported Gemma number is `NEG_Gemma/` (Together, reasoning off, `max_tokens=8192`, no seed).
This script refuses to run without `--tag sample5 --subsample ../sample5.json` (or
`--tag smoke-sample5` with a subset of it) and writes `results_sample5/` (`smoke_sample5/`), never
`results/`.

**Pass no reasoning parameter here.** DeepInfra serves this checkpoint with thinking already off,
and it *accepts* `reasoning_effort` — passing one turns thinking back ON (`model-calls.md`). The run
is thinking-off: a reply carrying `reasoning_content`, a `<think>` tag or reasoning tokens halts it
there with exit 3 (`sample5_THINKING_HALT.txt`). That row is written failed, its reasoning on it,
and a new run refuses to start until the folder is archived.

**Output cap `max_tokens=4096`**, PlanBench's settled cap for this model; a model that does not reason
gets an explicit output cap (rule 2). No prompt ceiling: there is no hidden reasoning to cap.
`temperature=0`, `seed=42`, all three required as asked by the negotiation.
"""

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT)
import neg_eval_core as core  # noqa: E402

load_dotenv(os.path.join(ROOT, ".env"))
BASE_URL = "https://api.deepinfra.com/v1/openai"
# max_retries=0: the SDK's own hidden retries would make n_attempts and latency_s lie; the core makes
# up to five attempts itself (script-skeleton.md §4). The comparison runner beside this one keeps 5.
# The key is read and checked BEFORE a client exists: OpenAI(api_key=None) falls back to
# OPENAI_API_KEY and would send that key to DeepInfra.
API_KEY = (os.getenv("DEEPINFRA_API_KEY") or "").strip()
if not API_KEY:
    raise SystemExit("DEEPINFRA_API_KEY is not set (../.env or the environment): refusing to build a "
                     "client, which would fall back to OPENAI_API_KEY and send it to DeepInfra.")
client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=300, max_retries=0)

DEFAULT_MODEL = "google/gemma-4-31B-it"
WANTED = {"temperature": 0, "max_tokens": 4096, "seed": 42}
CALL_TIMEOUT = 240        # the bbh/MMLU Gemma sample runners' ceiling; 0 of 493 calls passed 76 s here
SLEEP = 1.0               # after each answered request; the bbh/MMLU DeepInfra sample runners' pacing

RUNNER_CONFIG = dict(route="deepinfra", base_url=BASE_URL, wanted=WANTED, fixed=None,
                     sdk_max_retries=0, attempts=core.SAMPLE_ATTEMPTS, call_timeout=CALL_TIMEOUT,
                     thinking_off=True, sleep=SLEEP, prompt_ceiling=None)
PARAMS = {}


def request(sent, stage, model):
    return client.chat.completions.create(model=model, messages=sent, **PARAMS)


def read(response, stage):
    text = response.choices[0].message.content or ""
    return text, text


def call_api(messages, model):
    reply = core.sample_call(lambda s, st: request(s, st, model), read, messages, "first", model,
                             SCRIPT_DIR, thinking_off=True, sleep=SLEEP)
    return None if reply is None else reply["answer"]


if __name__ == "__main__":
    core.set_runner_config(RUNNER_CONFIG)           # before parse_cli: a resume is checked against it
    args = core.parse_cli(DEFAULT_MODEL, __file__)
    core.require_sample_tag(args)
    PARAMS.update(core.negotiate_sample(client, args.model, WANTED, args, SCRIPT_DIR,
                                        required=WANTED))
    core.enable_sample_fields(sample=args.tag, seed=PARAMS["seed"])
    core.set_call_timeout(CALL_TIMEOUT)
    core.run_cli(call_api, DEFAULT_MODEL, __file__)
