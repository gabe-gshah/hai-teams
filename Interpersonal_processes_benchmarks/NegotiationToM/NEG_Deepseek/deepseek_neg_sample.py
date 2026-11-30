"""DeepSeek flash — NegotiationToM, **the 5% sample rerun only** (2026-11-30).

**There is no scorer, prompt or loop in this file.** The prompts are `neg_eval_core`'s builders, the
ones every NegotiationToM model answered; the scorer is the core's one lenient matcher; the loop,
attempts, halts, resume and files are `neg_eval_core.run_cli` with the sample machinery
(`sample_call`, `CutRetry`). This file is the client and the settled config — the user's choice for
this rerun (D1 = B, today's settled config; `.claude/references/sample10-plan.md`), copied from
`LLMs-Planning_bench/PLAN_Deepseek/deepseek_plan_eval.py` as the bbh and MMLU sample runners were.

**Sample-only, beside the legacy runner.** `deepseek_neg_eval.py` in this folder produced the
reported 14,138 rows (`deepseek-reasoner`, `temperature=0`, `max_tokens=8192`, no seed, no ceiling)
and is left exactly as it was. This script refuses to run without `--tag sample5 --subsample
../sample5.json` (or `--tag smoke-sample5` with a subset of it) and writes `results_sample5/`
(`smoke_sample5/`), never `results/`. Its files are named after the model, `deepseek-flash.*`, so
they cannot be mistaken for the legacy `deepseek-reasoner.*`.

**Called by its real id, `deepseek-flash`** (user, 2026-10-12); `served_model` on every row says what
answered. `temperature=0`, `seed=42`, `max_tokens=16384`, all required as asked by the negotiation.
The cap bounds hidden reasoning and the answer together; it is PlanBench's settled cap for this model.

**No thinking knob exists, so the cap goes in the prompt, and a cut reply is retried then forced**
(the user's rule of 2026-11-13, `prompt-ceiling.md`). `PROMPT_CEILING` goes as a second system
message after the core's own. A reply cut at the cap is called again with `RETRY_CEILING`; if that is
cut too, its `reasoning_content` goes back with `FORCE_ANSWER`, thinking **disabled**,
`max_tokens=ANSWER_MAX` — `forced_reasoning_chars` on the row must be 0. The three texts are the bbh
and MMLU DeepSeek sample runners', word for word (PlanBench's, with "an answer" for "a plan").

**The answer sometimes arrives in `reasoning_content` with `content` empty**: fallen back to, logged
and counted in `reasoning_fallback_calls` — never when `finish_reason` is `length` (a chain of thought
cut off, not an answer) and never on a forced answer. DeepSeek queues rather than refusing, hence the
long client timeout; the SIGALRM ceiling is 900 s for each request.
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
BASE_URL = "https://api.deepseek.com"
# max_retries=0: the SDK's own hidden retries would make n_attempts and latency_s lie; the core makes
# up to five attempts itself (script-skeleton.md §4).
# The key is read and checked BEFORE a client exists: OpenAI(api_key=None) falls back to
# OPENAI_API_KEY and would send that key to DeepSeek.
API_KEY = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
if not API_KEY:
    raise SystemExit("DEEPSEEK_API_KEY is not set (../.env or the environment): refusing to build a "
                     "client, which would fall back to OPENAI_API_KEY and send it to DeepSeek.")
client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=7200, max_retries=0)

DEFAULT_MODEL = "deepseek-flash"
WANTED = {"temperature": 0, "max_tokens": 16384, "seed": 42}
PROMPT_CEILING = ("Think briefly. Use at most five sentences of reasoning before you answer. Your whole "
                  "reply, reasoning included, must fit within 16384 tokens; anything past that is cut off "
                  "and lost. If you are running out of room, stop reasoning and give your best answer "
                  "immediately.")
RETRY_CEILING = ("Your previous attempt at this task reasoned past the 16384-token limit and was cut off "
                 "before it gave an answer. This time you must stay within the limit: keep your "
                 "reasoning under 8000 tokens, do not re-check steps you have already settled, and stop "
                 "reasoning as soon as you have an answer. Your whole reply, reasoning included, must "
                 "fit within 16384 tokens.")
ANSWER_MAX = 4096         # the forced answer's max_tokens — PlanBench's; a NegotiationToM answer is one line
FORCE_ANSWER = ("Your thinking has reached its limit. Do not reason any further: give your final "
                "answer now, in exactly the format the task asks for.")
NO_THINKING = {"thinking": {"type": "disabled"}}
CUT = core.CutRetry(PROMPT_CEILING, RETRY_CEILING, FORCE_ANSWER, ANSWER_MAX)
CALL_TIMEOUT = 900
SLEEP = 0.0               # the bbh/MMLU DeepSeek sample runners' pacing

RUNNER_CONFIG = dict(CUT.config(extra_body=NO_THINKING), route="deepseek", base_url=BASE_URL,
                     wanted=WANTED, fixed=None, sdk_max_retries=0, attempts=core.SAMPLE_ATTEMPTS,
                     call_timeout=CALL_TIMEOUT, thinking_off=False, sleep=SLEEP)
PARAMS = {}


def request(sent, stage, model):
    if stage == "forced":
        return client.chat.completions.create(model=model, messages=sent,
                                              **dict(PARAMS, max_tokens=ANSWER_MAX),
                                              extra_body=NO_THINKING)
    return client.chat.completions.create(model=model, messages=sent, **PARAMS)


def read(response, stage):
    """The answer is `content`; what goes back if the reply was cut is `reasoning_content`."""
    message = response.choices[0].message
    content = (message.content or "").strip()
    reasoning = (getattr(message, "reasoning_content", None) or "").strip()
    if (stage != "forced" and not content and reasoning
            and core.finish_reason_from(response) != "length"):
        print("[deepseek] content empty, fell back to reasoning_content", flush=True)
        core.note_fallback()
        content = reasoning
    return content, reasoning


def call_api(messages, model):
    return CUT(messages, lambda sent, stage: core.sample_call(
        lambda s, st: request(s, st, model), read, sent, stage, model, SCRIPT_DIR,
        thinking_off=False, sleep=SLEEP), model)


if __name__ == "__main__":
    core.set_runner_config(RUNNER_CONFIG)           # before parse_cli: a resume is checked against it
    args = core.parse_cli(DEFAULT_MODEL, __file__)
    core.require_sample_tag(args)
    PARAMS.update(core.negotiate_sample(client, args.model, WANTED, args, SCRIPT_DIR,
                                        required=WANTED))
    core.enable_sample_fields(sample=args.tag, seed=PARAMS["seed"])
    core.set_call_timeout(CALL_TIMEOUT)
    core.run_cli(call_api, DEFAULT_MODEL, __file__)
