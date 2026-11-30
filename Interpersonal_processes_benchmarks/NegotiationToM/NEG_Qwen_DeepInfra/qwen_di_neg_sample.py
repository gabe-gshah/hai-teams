"""Qwen3.5-9B via DeepInfra — NegotiationToM, **the 5% sample rerun only** (2026-11-30).

**There is no scorer, prompt or loop in this file.** The prompts are `neg_eval_core`'s builders, the
ones every NegotiationToM model answered; the scorer is the core's one lenient matcher; the loop,
attempts, halts, resume and files are `neg_eval_core.run_cli` with the sample machinery
(`sample_call`, `CutRetry`). This file is the client and the settled config — the user's choice for
this rerun (D1 = B, today's settled config; D2 = DeepInfra; `.claude/references/sample10-plan.md`),
copied from `LLMs-Planning_bench/PLAN_Qwen_DeepInfra/qwen_di_plan_eval.py` as the bbh and MMLU sample
runners were.

**Sample-only, in its own folder.** It refuses to run without `--tag sample5 --subsample
../sample5.json` (or `--tag smoke-sample5` with a subset of it) and writes `results_sample5/`
(`smoke_sample5/`), never `results/`. `NEG_Qwen/` keeps the reported run and its Together script
untouched: that number is Together, reasoning off, `max_tokens=8192`, no seed, no ceiling — so this
config is not the one behind it, and a row's route is part of its config (`model-calls.md`).

**Reasoning off, by the provider's switch:** `extra_body={"reasoning": {"enabled": False}}`, sent on
every call and on the probe, never negotiated away. Thinking is ON by default on this route. The run
is thinking-off: a reply carrying `reasoning_content`, a `<think>` tag or reasoning tokens halts it
there with exit 3 (`sample5_THINKING_HALT.txt`) — the switch did not hold. That row is written
failed, its reasoning on it, and a new run refuses to start until the folder is archived.

**Output cap `max_tokens=8192`**, PlanBench's settled cap for this model (and the reported run's).
`temperature=0`, `seed=42`, all three required as asked by the negotiation.

**The prompt ceiling and CutRetry** (the user's rule of 2026-11-13, `prompt-ceiling.md`): the first
call carries `PROMPT_CEILING` as a second system message after the core's own; a reply cut at the
cap is called again with `RETRY_CEILING`, and if that is cut too its visible text goes back with
`FORCE_ANSWER` at `ANSWER_MAX`, reasoning still off. The four texts are the bbh and MMLU Qwen sample
runners', word for word (PlanBench's wording before its 2026-11-19 change for its own last rows);
none mentions planning.

The route's speed varies by day (12-88 tokens/s on PlanBench; 17-46 s for a 12-token reply on
2026-11-09), so the SIGALRM ceiling is 900 s for each request and the client's timeout sits above.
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
# up to five attempts itself (script-skeleton.md §4).
# The key is read and checked BEFORE a client exists: OpenAI(api_key=None) falls back to
# OPENAI_API_KEY and would send that key to DeepInfra.
API_KEY = (os.getenv("DEEPINFRA_API_KEY") or "").strip()
if not API_KEY:
    raise SystemExit("DEEPINFRA_API_KEY is not set (../.env or the environment): refusing to build a "
                     "client, which would fall back to OPENAI_API_KEY and send it to DeepInfra.")
client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=1500, max_retries=0)

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
WANTED = {"temperature": 0, "max_tokens": 8192, "seed": 42}
FIXED = {"extra_body": {"reasoning": {"enabled": False}}}

PROMPT_CEILING = ("Your whole reply, every bit of reasoning plus the final answer, must fit within 8192 "
                  "tokens; anything past that is cut off and lost. Keep your reasoning short and do not "
                  "re-check the same step again and again. As soon as you have a solution, write the "
                  "final answer in the exact format the task asks for. If you are running out of room, "
                  "stop reasoning and give your best answer immediately.")
RETRY_CEILING = ("Your previous attempt at this task reasoned past the 8192-token limit and was cut off "
                 "before it gave an answer. This time you must stay within the limit: keep your "
                 "reasoning under 4000 tokens, do not re-check steps you have already settled, and if "
                 "you notice you are repeating yourself, stop at once. Then write the final answer in "
                 "the exact format the task asks for.")
ANSWER_MAX = 4096         # the forced answer's max_tokens — PlanBench's; a NegotiationToM answer is one line
FORCE_ANSWER = ("Your thinking has reached its limit. Do not reason any further: give your final "
                "answer now, in exactly the format the task asks for.")
CUT = core.CutRetry(PROMPT_CEILING, RETRY_CEILING, FORCE_ANSWER, ANSWER_MAX)
CALL_TIMEOUT = 900
SLEEP = 1.0               # after each answered request; the bbh/MMLU DeepInfra sample runners' pacing

RUNNER_CONFIG = dict(CUT.config(), route="deepinfra", base_url=BASE_URL, wanted=WANTED, fixed=FIXED,
                     sdk_max_retries=0, attempts=core.SAMPLE_ATTEMPTS, call_timeout=CALL_TIMEOUT,
                     thinking_off=True, sleep=SLEEP)
PARAMS = {}


def request(sent, stage, model):
    params = dict(PARAMS, max_tokens=ANSWER_MAX) if stage == "forced" else PARAMS
    return client.chat.completions.create(model=model, messages=sent, **FIXED, **params)


def read(response, stage):
    """The visible text is both the answer and what goes back if it was cut."""
    text = response.choices[0].message.content or ""
    return text, text


def call_api(messages, model):
    return CUT(messages, lambda sent, stage: core.sample_call(
        lambda s, st: request(s, st, model), read, sent, stage, model, SCRIPT_DIR,
        thinking_off=True, sleep=SLEEP), model)


if __name__ == "__main__":
    core.set_runner_config(RUNNER_CONFIG)           # before parse_cli: a resume is checked against it
    args = core.parse_cli(DEFAULT_MODEL, __file__)
    core.require_sample_tag(args)
    PARAMS.update(core.negotiate_sample(client, args.model, WANTED, args, SCRIPT_DIR, fixed=FIXED,
                                        required=WANTED))
    core.enable_sample_fields(sample=args.tag, seed=PARAMS["seed"])
    core.set_call_timeout(CALL_TIMEOUT)
    core.run_cli(call_api, DEFAULT_MODEL, __file__)
