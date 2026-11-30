<!-- size-budget: 11000 -->
<!-- Raised from 8500 on 2026-11-19 for the billed ledger: six field rows that cost per correct
     answer depends on, shared by three cores, and kept here rather than once per benchmark page. -->
<!-- One job: the criteria, the per-row fields that feed them, and their traps. -->
# Evaluation criteria beyond accuracy

Six criteria every model is judged on alongside its accuracy, on every benchmark. Adopted by the
user 2026-10-08. They exist because accuracy alone cannot separate two models that score alike but
differ tenfold in cost, or one that is right on average but gives a different answer each time it
is asked.

**State on 2026-10-12: eight runners.** `EMO_GPT_5.6_Luna` writes every field below in its own
runner. NegotiationToM's core writes them for any runner that calls `enable_row_fields()` — today
`NEG_GPT_5.6_Luna` and `NEG_Gemini_Flash3.5lite_OpenRouter`; the older NEG runners do not opt in,
because they leave the SDK's own retries on and their `n_attempts` would undercount. AwareBench's
core writes them for all five of its runners, and its full run (2026-10-12) has them on every
row — the first benchmark where criteria 1–3 and 6 exist for all five models. Since then the
sample-rerun runners ([sample10-plan.md](sample10-plan.md)) write them: bbh, MMLU and DocVQA (5%)
and EmoBench (10%) with the billed ledger below, and NegotiationToM's Qwen, Gemma and Deepseek
sample runners (5%) through `enable_row_fields()`, their tokens already summed over every billed
request plus `prior_*` (no `billed_*` copies). Written 2026-11-15 and 2026-11-30, not yet run. No other runner writes them. Rows already on disk therefore **cannot** produce
criteria 1–3 per item. A run made before a runner was updated says so; it does not get an estimate.
Criteria 1, 2, 3 and 6 are computed on every benchmark by one function and one price table,
`usage_criteria()` and `PRICES` in `.claude/scripts/criteria_report.py` — how to run it:
[criteria-runs.md](criteria-runs.md) § Analysing it.

**On a sample**, `.claude/scripts/sample10_report.py` writes `Results/sample10_estimates.csv`, labelled
as estimates. Totals scale by N_s divided by the rows present in s, and rates never scale. A stratum
with no rows blanks every benchmark-level figure. `--project` costs smoke rows before a run. The
rules are in its docstring and the test is `test_sample10_report.py`.

## The six

| # | Criterion | Metric | Computed as | Needs |
|---|---|---|---|---|
| 1 | **Cost** | $ per correct answer | Σ(`prompt_tokens`·p_in + `completion_tokens`·p_out) / 1e6 ÷ #correct — the `billed_*` tokens where a row has them | the normal run |
| 2 | **Token efficiency** | mean and p95 output tokens per item, reasoning included | over `completion_tokens`; also the mean on wrong items ÷ the mean on right ones (overthinking) | the normal run |
| 3 | **Latency** | p50 / p95 seconds per call | over `latency_s` | the normal run |
| 4 | **Stability** | share of items whose answer is identical across k = 5 repeats | per item, then averaged; report pass^k beside pass@1 | extra runs, subsample |
| 5 | **Robustness** | flip rate — share of items whose answer changes under a perturbation | paraphrased prompt, shuffled option order | extra runs, subsample |
| 6 | **Reliability** | parse-success rate; empty, error and truncation rates | from `parse_ok`, `finish_reason`, `n_attempts` | the normal run |

## Per-row fields

**Every runner persists these on every row**, next to the raw response. A run-level sum cannot give
a per-correct cost or a per-item comparison, and a field not written during the run cannot be
recovered afterwards.

| Field | Source |
|---|---|
| `prompt_tokens`, `completion_tokens` | the provider's usage object, through the shared core's `usage_from()` — it already folds each SDK's naming, and Gemini's separate `thoughts_token_count`, into one count |
| `reasoning_tokens` | the provider's reasoning breakdown where it reports one; empty, not 0, where it does not |
| `latency_s` | the successful call alone, back-off excluded |
| `finish_reason` | as returned; `length` is a truncation — and so is a row marked `cut_retry` or `forced_answer`, whose later call ended `stop` |
| `n_attempts` | calls spent on this row, retries included |
| `parse_ok` | whether the parser produced a prediction |

**The billed ledger** — written by the 10% sample cores of bbh, MMLU and DocVQA (2026-11-15), the
same names and meanings in all three; edge cases in the comment above `BILLED_KEYS` in
`bbh_eval_core.py`. The fields above keep their meaning (the answering call's); these say what the
row cost.

| Field | Meaning |
|---|---|
| `billed_prompt_tokens`, `billed_completion_tokens`, `billed_reasoning_tokens` | summed over **every HTTP call of the row that returned usage** — failed, empty and interrupted attempts, every `CutRetry` stage, each once — and over every run of the row: a resubmit folds the stored row in. Reasoning is None when no call reported a count |
| `billed_cost`, `billed_estimated_cost` | the same sum of OpenRouter's `usage.cost` and DeepInfra's `usage.estimated_cost`, the provider's own dollars; None where never reported. `last_call_cost`, `last_call_estimated_cost` are the answering call's |
| `attempts_without_usage` | HTTP calls that returned no usage — a timeout, an exception, a reply without a usage object — stages included, so it counts calls, not attempts |
| `prior_n_attempts`, `prior_failed_runs`, `resumed_after_failure` | the row's earlier runs that ended failed or cut; `n_attempts` is this run's alone |
| `reasoning_chars`, `think_tag_calls` | reasoning text summed over the row's calls; calls with a `<think>` tag in `content`. With the reasoning tokens, what the Qwen and Gemma thinking-off halt reads |
| `halted` | None, or the stop that ended the run while this row's call was open (`SystemExit: 143`) |

An answered row made `n_attempts + cut_retry + forced_answer` HTTP calls. **Exact except at a
stop:** a SIGTERM landing in a window of microseconds to milliseconds — a response that arrived and
was not yet booked, the end-of-task write — undercounts `billed_*`, never overcounts, and can leave
`attempts_without_usage` or `n_attempts` 1 high. No row is lost or written twice (bbh, 32,999
injected kill points, 2026-11-19; MMLU's and DocVQA's limits are on their pages).

## Traps

- **Never count tokens from `raw_response`.** Hidden reasoning tokens are billed and are not in it,
  so a tokenizer count undercounts a reasoning model's cost several-fold.
- **A row's token fields are its answered call's; a failed attempt's billed tokens vanish** unless
  summed. An empty HTTP 200 that spent 16,384 reasoning tokens, then a 50-token answer, records 50.
  Cost uses the billed ledger where a row has it. `plan_eval_core.py` and `aware_eval_core.py` do
  not, so their cost is a floor; rows with `n_attempts > 1` bound the gap. Found by review, 2026-11-15.
- **`parse_ok` is as lenient as the scorer.** On bbh and DocVQA a reply with no `Final Answer:` is
  parsed whole, so a reply cut mid-reasoning is `parse_ok`; MMLU's means some option was accepted.
  Report format compliance from `has_marker` beside it, never from `parse_ok` alone.
- **`n_attempts` and `latency_s` are wrong while the SDK retries by itself** — the values look
  plausible and nothing is logged. Client setting: [script-skeleton.md](script-skeleton.md) §4.
- **`parse_ok` needs a non-empty string**, not just a present key: `{"answer": null}` is no prediction.
- **The response's model id is not proof of identity.** `gpt-5.6-luna` echoes the alias in
  `resp.model` and returns no `system_fingerprint`, so neither can show the model behind it changed
  between two halves of one score. Record both anyway; do not cite them as that proof.
- **Token counts do not compare across families** — each uses its own tokenizer. Compare tokens
  within a family; compare across families in dollars and seconds.
- **Throughput comes from `wall_seconds`, never from summed call latencies** — the reason is in the
  comment on `STATS` in `neg_eval_core.py`.
- **Prices are dated.** Record the price per million tokens and the date it was read; reasoning
  tokens are billed as output.
- **Repeats and perturbations use the model's settled config** from
  [model-parameters.md](model-parameters.md). Changing temperature to provoke variance measures a
  different configuration. `temperature=0` is not deterministic on hosted APIs, and several reasoning
  models refuse the parameter outright.
- **Repeats write to their own tagged files** (`_rep{k}`, `_perturb-{name}`). Written into the main
  checkpoint, resume skips every uid already present and the repeat never runs.
- **The subsample is fixed and shared.** About 300 items **per benchmark** (the user's choice,
  2026-10-12 — per task made bbh and MMLU near-full runs ×7), stratified across its tasks, drawn
  once with a recorded seed, committed as a uid list, the same items for every model — the
  comparison is paired. EmoBench uses all 400 items; NegotiationToM about 300 rows per task.
- **A perturbation must not change the answer.** Shuffling options moves the gold *letter*; match on
  option content. Gold labels are still never rewritten.
- **Scored with the benchmark's one lenient matcher**, the same as accuracy
  ([script-skeleton.md](script-skeleton.md) rule 7).

## Using them to choose models

The criteria inform the user's choice of selected models; they do not make it. The current
selection, and who decided it, is in `PLAN.md`.

1. **Gate on reliability (6).** A model that fails it has an accuracy nobody can believe.
2. **Accuracy against cost (1).** Normalise accuracy within each benchmark (rank, or ÷ the best
   score) before averaging, so no benchmark dominates by scale. A model that another beats on both
   accuracy and cost is dominated.
3. **Separate the rest on 2–5.**

A difference counts only if it survives a paired test on the same items — paired bootstrap, or
McNemar for right/wrong. Two models whose intervals overlap are not ranked.

Criteria 4 and 5 need runs of their own — the design the user chose, how they are run and how
they are analysed: [criteria-runs.md](criteria-runs.md).

**Not yet decided — ask before acting:** the gate thresholds, the weights for any composite score, and
whether criterion 2's wrong-÷-right ratio is pooled over a benchmark's tasks or kept per task — pooled,
the task with most wrong rows dominates it (NegotiationToM gemini: 0.98 pooled, intention alone 1.26).
