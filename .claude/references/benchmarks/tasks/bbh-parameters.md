# BBH — model call parameters, as they are today

<!-- size-budget: 10000 -->
<!-- One job: the as-is parameter record for eight runners. The prose that would be cut to fit
     is the two-values-were-wrong note and the not-yet-confirmed note, which are the reasons
     the page is trustworthy at all. Ten rows now, not eight. Raised to 10000 on 2026-11-15 for
     the sample rerun's five configs, which are the first capped bbh runs and belong beside the
     uncapped ones they will be compared with. -->

This is the **as-is record** for bbh's ten runners — eight with results, and the two current-model slots added 2026-08-29 that have none. What every runner *must* be changed to is
[model-parameters.md](../../model-parameters.md), which is keyed by model and covers every
benchmark. Do not read this page as a target.

Read from the code on **2026-08-29**, after the runners were rewritten onto
`Tasks_benchmarks/bbh/bbh_eval_core.py`. **The values did not change in that rewrite** — each
runner kept exactly what the script its job actually submitted was passing, including two that the
previous version of this page got wrong (see the note under the table).

- **`—` means the parameter is never passed**, so the provider or SDK default applies. It does not
  mean `0`, `False`, or unsupported.
- **There is one runner per model now.** The `_eval.py` / `_finish.py` split is gone, and with it
  the trap where a job submitted the twin rather than the file its name implied.

| Model (exact id in code) | API / SDK | Runner | `temperature` | `max_tokens` | `seed` | `reasoning` | client `timeout` | `stream` | `--sleep` |
|---|---|---|---:|---:|---|---|---:|---|---:|
| `gpt-4o-mini-2024-07-18` *(superseded)* | OpenAI Chat Completions | [`openai_bbh_eval.py`](../../../../Tasks_benchmarks/bbh/BBH_GPT_4o_mini/openai_bbh_eval.py#L28) | `0` | — | — | — | — | — | `0` |
| `gemini-2.5-flash` *(superseded)* | Google Gen AI `generate_content` | [`gemini_bbh_eval.py`](../../../../Tasks_benchmarks/bbh/BBH_Gemini_Flash2.5/gemini_bbh_eval.py#L28) | — | — | — | — | — | — | `0` |
| `deepseek-reasoner` | DeepSeek, OpenAI-compatible | [`deepseek_bbh_eval.py`](../../../../Tasks_benchmarks/bbh/BBH_Deepseek/deepseek_bbh_eval.py#L29) | `0` | — | — | — | `7200` | `False` | `0` |
| `grok-3-mini` | xAI SDK `chat.sample()` | [`xai_bbh_eval.py`](../../../../Tasks_benchmarks/bbh/BBH_XAI/xai_bbh_eval.py#L29) | — | — | — | — | `3600` | — | `0` |
| `google/gemma-4-31B-it` | Together Chat Completions | [`gemma_bbh_eval.py`](../../../../Tasks_benchmarks/bbh/BBH_Gemma/gemma_bbh_eval.py#L28) | `0` | `12000` | — | — | `4800` | `False` | `1` |
| `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8` | Together Chat Completions | [`llama_bbh_eval.py`](../../../../Tasks_benchmarks/bbh/BBH_Llama/llama_bbh_eval.py#L28) | `0` | — | — | — | — | `False` | `0` |
| `Qwen/Qwen3.5-9B` | Together Chat Completions | [`qwen_bbh_eval.py`](../../../../Tasks_benchmarks/bbh/BBH_Qwen/qwen_bbh_eval.py#L28) | `0` | `12500` | — | — | — | `False` | `1` |
| `kimi-k2.5` | Moonshot, OpenAI-compatible | [`kimi_bbh_eval.py`](../../../../Tasks_benchmarks/bbh/BBH_Kimi/kimi_bbh_eval.py#L29) | `1` | — | — | — | `7200` | — | `5` |
| **`gpt-5.6-luna`** *(current OpenAI slot, not yet run)* | OpenAI Chat Completions | [`gpt56luna_bbh_eval.py`](../../../../Tasks_benchmarks/bbh/BBH_GPT_5.6_Luna/gpt56luna_bbh_eval.py#L44) | — | `16384` **as `max_completion_tokens`** | `42` | `reasoning_effort="low"` | `300` | — | `0` |
| **`google/gemini-3.5-flash-lite`** *(current Gemini slot, not yet run)* | OpenRouter, OpenAI-compatible | [`gemini35lite_bbh_eval.py`](../../../../Tasks_benchmarks/bbh/BBH_Gemini_Flash3.5lite_OpenRouter/gemini35lite_bbh_eval.py#L50) | — | `8192` | `42` | `extra_body={"reasoning": {"effort": "minimal"}}` | `300` | — | `0` |

**The Gemma and Qwen rows are not what wrote every reported cell** (found 2026-12-01). The tasks still on Together rows (Qwen 7, Gemma 15) came from the older `*_eval.py` / `*_finish.py` pair, whose caps differed — Qwen 8192 / 12500, Gemma 12500 / 12000 — and which pass wrote each row is not recorded; the rest were rerun on DeepInfra. The workbook's `Big Bench Hard` sheet states this under its scores.

**The last two rows are asked-for, not confirmed.** Both runners `negotiate` their surface at
startup rather than trusting this table — `gpt-5.6-luna` refuses `max_tokens` by name and refuses
the *value* `reasoning_effort="minimal"` — and each writes `results/negotiated_params.json` with
what was actually accepted. **Read that file, not this row, once either has run.** Their caps are
also chosen rather than measured; a pilot (`--limit 20`) showing `no_marker` near zero is what turns
them into facts.

**Two values on this page were wrong before 2026-08-29**, both because they were read from a file
that was never the one submitted. Gemma's client `timeout` is `4800` (`gemma_finish.py:19`, the file
`gemma_eval_script.sh` actually ran), not unset; Qwen's client sets **no** timeout (`qwen_finish.py:19`)
— the `18000` previously recorded came from `qwen_eval.py`, which no job ever submitted. The rewrite
preserved the submitted values, so the column above is what the numbers on disk were produced with.

Columns dropped from this table because **no runner has ever set them**: `top_p`, `top_k`,
`frequency_penalty`, `presence_penalty`, `repetition_penalty`, `stop`, `response_format`, `tools`,
`tool_choice`, `reasoning_effort`, `verbosity`.

What the table shows:

1. **`temperature` is the only parameter under real control**, and not consistently: five models at
   `0`, Kimi at `1`, Gemini and Grok unset.
2. **Only Gemma and Qwen cap output length**, and the two caps differ.
3. **No runner sets `seed`**, and Kimi runs at `temperature=1`, so nothing here is reproducible.
   `seed` is measured working elsewhere — [../../model-parameters.md](../../model-parameters.md)
   rule 6 — so probe it per provider rather than assuming it is unavailable.
4. **A reasoning-capable model name is not a reasoning setting.** No runner passes a reasoning
   configuration, so no model's internal behaviour may be recorded as a `reasoning_effort` value.
5. **`--sleep` is per-item pacing, not a parameter of the model.** It carries over the `time.sleep`
   each old runner had, and is a CLI flag now so throttling can be changed without editing code.

## Cost control — nothing here caps anything today

**No runner sets a reasoning or output limit** beyond Gemma's and Qwen's `max_tokens`. On the
reasoning-capable models the bill is whatever the model decides to think, so all eight are out of
compliance with the standing rule. Which knob and which cap each needs — including the three that
are not reasoning models and need only an output cap — is in
[model-parameters.md](../../model-parameters.md), and why an over-tight cap returns a billed empty
response is in [reasoning-cost.md](../../reasoning-cost.md).

**This is deliberately still open.** Setting the caps changes what the models emit, which would make
new numbers incomparable with the 4,833 rows already on disk. Cap them when bbh is re-run, not
before.

## The sample rerun — five settled configs, 2026-11-15

What `--sample sample5` sends (bbh.md § The sample rerun; `sample10`, not run, sends the
same). **These are not the configs of the reported rows in the table above** — the user chose today's settled configs (D1 = B,
`sample10-plan.md`), copied from each model's `PLAN_<Model>` runner in `LLMs-Planning_bench/`. So
this is the first bbh run that caps anything, and it answers the "cap them when bbh is re-run" above
for these five. **Every cap is chosen, not measured on bbh.** Each run writes what was accepted to
`<slug>_negotiated_params.json` beside its rows; read that, not this table, once it has run.

| Model | Route | Runner | `temperature` | output cap | `seed` | thinking | prompt ceiling + CutRetry | watchdog / client timeout |
|---|---|---|---|---|---|---|---|---|
| `gpt-5.6-luna` | OpenAI | `BBH_GPT_5.6_Luna/gpt56luna_bbh_eval.py --sample` | — | `max_completion_tokens=16384` | 42 | `reasoning_effort="low"`, required | no | 600 / 900 s |
| `google/gemini-3.5-flash-lite` | OpenRouter | `BBH_Gemini_Flash3.5lite_OpenRouter/gemini35lite_bbh_eval.py --sample` | — | `max_tokens=8192` | 42 | `reasoning: {effort: minimal}`, fixed | no | 300 / 400 s |
| `Qwen/Qwen3.5-9B` | DeepInfra | `BBH_Qwen_DeepInfra/qwen_di_bbh_sample.py` | `0` | `max_tokens=8192` | 42 | `reasoning: {enabled: false}`, fixed; any reasoning back halts the run, exit 3 | yes | 900 / 1500 s |
| `google/gemma-4-31B-it` | DeepInfra | `BBH_Gemma_DeepInfra/gemma_di_bbh_sample.py` | `0` | `max_tokens=4096` | 42 | **none passed** — one would turn thinking on; any reasoning back halts the run, exit 3 | no | 240 / 300 s |
| `deepseek-flash` | DeepSeek | `BBH_Deepseek/deepseek_bbh_sample.py` | `0` | `max_tokens=16384` | 42 | no knob; the forced answer sends `thinking: disabled` | yes | 900 / 7200 s |

All five: client `max_retries=0` and five attempts in `bbh_eval_core.call_with_retries`, prompt
`v1` (what both core-based runners' reported rows used — GPT's `web_of_lies` excepted, on `v2`), one
serial job with every call on the main thread, where the SIGALRM watchdog works (`--workers` is
refused for `--sample`). The ceiling and CutRetry texts are PlanBench's word for word, except that Deepseek's
retry ceiling says "as soon as you have an answer" where PlanBench's says "a plan"; all of them are
on every row's `config`.

