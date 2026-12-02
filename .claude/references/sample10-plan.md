<!-- size-budget: 20500 -->
<!-- One job: the 10% sample rerun, split into work packages separate agents can take. Larger than
     the default because each package must stand alone for an agent with no other context. Delete
     this file once the run is recorded and its lasting facts have moved to their references. -->
# 10% sample rerun: plan and work packages

Requested by the user, 2026-11-06. **Fraction changed by the user, 2026-11-30: 5% for the large
benchmarks (BBH, MMLU, DocVQA, NegotiationToM), 10% for EmoBench** ("大的用 5%，小的用 10%"). The 5%
files are `sample5.json` (`build_sample10.py --name sample5`). `sample10.json` stays,
byte-identical, but is not run. **Status, 2026-11-30: WP1–WP7 written and reviewed, waiting for
the user's verification (WP9).** Commits: `9c9a6d2e` WP4b, `efbaf5cc` WP5, `576f0079` WP6, WP7 next.
Nothing is on Quest. The projection from smoke rows (`sample10_report.py --project`, rough) is about
$1.97 for all 21 runs at DeepSeek's peak price and $1.48 off-peak. Open with the user: MMLU's scorer
gives `Final Answer: <B>` 0 ([mmlu.md](benchmarks/tasks/mmlu.md)).

**Decided by the user, 2026-11-15:** fraction **10%**; D1 = **B, today's settled config**; D2 =
**DeepInfra for Qwen and Gemma**. What B means for each model, as the runners must set it:

| Model | Route | Settled config (template: the `PLAN_<Model>` runner in `LLMs-Planning_bench/`) |
|---|---|---|
| GPT | OpenAI | `gpt-5.6-luna`, `reasoning_effort="low"`, `seed=42`, `max_completion_tokens` |
| Gemini | **OpenRouter** (not the native route MMLU and DocVQA were reported on) | `reasoning: {effort: minimal}`, `seed=42`, `max_tokens` |
| Qwen | DeepInfra | `reasoning: {enabled: false}`, `temperature=0`, `seed=42`, `max_tokens=8192`, prompt ceiling, `CutRetry` |
| Gemma | DeepInfra | **no reasoning parameter**, `temperature=0`, `seed=42`, `max_tokens` |
| Deepseek | DeepSeek | `deepseek-flash`, `temperature=0`, `seed=42`, `max_tokens`, prompt ceiling, `CutRetry` (the user's rule of 2026-11-13) |

One prompt per benchmark for all five models — MMLU's `PROMPT_V2` included, so Deepseek leaves v1.
The sample therefore measures a config that differs from several reported numbers; the drift check
(§ How the estimate works) is what says by how much.

**Goal.** Get criteria 1, 2, 3 and 6 ([evaluation-criteria.md](evaluation-criteria.md)) for the
model × benchmark cells that have none, without rerunning whole benchmarks. Run a random 10% of each
sub-benchmark, then scale up to estimate the full benchmark's cost.

**Picking up a package?** Read § Rules for every package and your package. Nothing else is required.

## What runs

| Benchmark | Items | Sample | Strata | Models to run | Calls |
|---|---|---|---|---|---|
| BBH | 4,833 | 252 (5%, `sample5.json`) | 20 tasks | GPT, Gemini, Qwen, Gemma, Deepseek | 1,260 |
| MMLU | 3,943 | 204 (5%) | 13 subjects | GPT, Gemini, Qwen, Gemma, Deepseek | 1,020 |
| DocVQA | 5,349 | 273 (5%) | 9 question types | GPT, Gemini, Qwen, Gemma | 1,092 |
| EmoBench | 400 | 41 (10%) | 8 categories | Gemini, Qwen, Gemma, Deepseek | 164 |
| NegotiationToM | [its page](benchmarks/interpersonal/negotiationtom.md) | 119 of 2,380 dialogues (5%), about 710 rows | 3 tasks | Qwen, Gemma, Deepseek | about 2,120 |

That is 21 runs and about 5,700 calls. **Dollar cost is not known yet**; WP7 projects it from the
smoke rows before anyone submits.

**What does not rerun, and why:**

- **AwareBench:** criteria 1, 2, 3 and 6 are already measured on the full run for all five models.
- **EmoBench GPT; NegotiationToM GPT and Gemini:** already measured on the full run.
- **MultiChallenge, Wonderbread:** their runners write the per-row fields, so WP7 computes these from
  the full-run rows. Keep generation cost and judge cost as separate numbers.
- **Multi-party Goal Tracking:** full run recorded 2026-11-13. Its rows carry tokens, latency and
  attempts, as MultiChallenge's and Wonderbread's do; no criteria have been computed on them yet.
- **PlanBench:** full run on Quest since 2026-11-13, not recorded. Its own 10% pilot (every 10th
  instance, `planbench.md`) is a feasibility run, not this plan's sample.
- **DocVQA Deepseek:** text-only model, cannot take an image.

Criteria 4 and 5 are out of scope. They need repeats and perturbations, which one sampled pass cannot
give ([criteria-runs.md](criteria-runs.md)).

## How the estimate works

- **Sample:** in each stratum take `ceil(0.1 × N)` items at random, seed `20261106`. Every model gets
  the same items, so comparisons are paired.
- **Scale by stratum, not by a flat ×10.** Rounding up makes the true factor differ: 3 of 28 EmoBench
  `emotional_cues` items is ×9.33. Estimated total cost = Σ over strata (sample cost × N / n).
- **Only totals scale.** Whole-run cost, tokens and wall-clock scale up. These are already rates and
  must **not** be multiplied: $ per correct, mean and p95 tokens, latency percentiles, parse and error
  rates, accuracy.
- **Everything is labelled an estimate**, with a bootstrap interval resampled within strata.
  Sub-benchmark numbers are weak where n is small: EmoBench has strata of 3–7 items and DocVQA's
  5% sample two strata of 2. Report the benchmark-level figure and do not rank models on a sub-benchmark.
- **Drift check.** For each cell, compare sample accuracy with the stored full-run rows on the *same
  items*. A gap means the model or config moved since the reported run, so the cost estimate may not
  describe that number. Report it, never overwrite the reported score.

## Decisions for the user (WP0)

Nothing past WP1 starts until D1 is answered: it changes the runners and could change the cost
substantially.

**D1. Which config do the reruns use?** Several reported numbers came from configs other than today's
settled ones:

| Cell | What produced the reported number (read from the runner) |
|---|---|
| MMLU Qwen, DocVQA Qwen | Together, `max_tokens=12000`, no reasoning switch, so thinking was on |
| MMLU Gemma, DocVQA Gemma | Together, `max_tokens` 12500 / 12000, no reasoning switch, so thinking was on |
| EmoBench Qwen | Together, `max_tokens=8192`, no reasoning switch |
| EmoBench Gemma | Together, **`temperature=0.6`**, no reasoning switch |
| MMLU Deepseek, EmoBench Deepseek | no output cap, no reasoning knob exists — except EmoBench's EA half, which is an earlier run at `max_tokens=256` (found 2026-12-01, [emobench.md](benchmarks/interpersonal/emobench.md)) |
| BBH Qwen, BBH Gemma | runner has both Together and DeepInfra configs; which rows came from which must be checked |
| NegotiationToM Qwen, Gemma | Together, reasoning off |
| MMLU, DocVQA Gemini | native Google route; settled route is OpenRouter |

- **A: the reported config (recommended).** The estimate then describes the number in
  `Final_result.xlsx`, which matches the user's design of 2026-10-12 in [criteria-runs.md](criteria-runs.md).
  Cost: it breaks the "reasoning is always capped" rule for these runs, and thinking-on runs may be
  slow and expensive.
- **B: today's settled config.** Cheaper and more uniform, but it estimates a run that was never
  reported, so accuracy may not match the workbook.

**D2. Qwen's route.** The user's rule of 2026-11-04 sends new Qwen runs to DeepInfra, but the reported
numbers were mostly Together. Recommended: DeepInfra, labelled, and also priced at Together's rate from
the same tokens. Latency cannot be converted, so it describes DeepInfra only.

**D3. MultiChallenge and Wonderbread.** Recommended: compute from full-run rows with no sampling, once
each model's judging has finished.

**D4. Where estimates are recorded.** Recommended: `Criteria_results.xlsx` and `Results/results.db`,
flagged as a 10% estimate, never in `Tempo_results.xlsx` or `Final_result.xlsx`.

## Packages and order

```
WP0 decisions → WP1 samples → WP2 BBH ┐
                              WP3 MMLU │
                              WP4 DocVQA ├→ WP8 review → USER VERIFIES → WP9 Quest → WP10 audit
                              WP5 Emo  │                                              → USER CONFIRMS → WP11 record
                              WP6 NEG  ┘
                              WP7 report (parallel; needs smoke rows for its projection)
```

WP2–WP7 can run at the same time because they own different files.

| WP | Who | Owns | Summary |
|---|---|---|---|
| 0 | user + planner | this file | answer D1–D4 |
| 1 | any agent | sample files, builder script | draw the samples |
| 2 | any agent | `bbh_eval_core.py`, `BBH_*` | sampling and fields through the core |
| 3 | any agent | `mmlu_eval_core.py`, `MMLU_*` | same, plus 3 new runners |
| 4 | any agent | `docvqa_eval_core.py`, the four DocVQA runner folders | same, plus 2 new runners |
| 5 | any agent | `EMO_*` | 4 new runners |
| 6 | any agent | `neg_eval_core.py`, `NEG_{Qwen,Gemma,Deepseek}` | tag, opt-in, retries |
| 7 | any agent | `sample10_report.py`, `criteria_report.py` | estimates and cost projection |
| 8 | a **different** agent from the writer | nothing, reports only | adversarial review |
| 9 | **one** agent only | Quest | transfer, prove, submit |
| 10 | any agent | nothing, reports only | monitor, pull, audit |
| 11 | one agent, after the user confirms | pages, workbooks, db | record |

## Rules for every package

- **The planner session decides.** Stop and report rather than deciding a config, a threshold or a
  scope change. End with a `STATUS:` line from [handoffs.md](handoffs.md).
- **No Quest access before WP9.** Local real calls are for `--limit 3` smoke tests only.
- **Existing results stay valid.** With no `--sample`, a changed core must behave exactly as before.
  Output goes to `<model folder>/results_<sample>/` (`results_sample5/`, EmoBench `results_sample10/`), never `results/`: a shared checkpoint would make
  resume skip or mix rows.
- **Every row writes** the fields in [evaluation-criteria.md](evaluation-criteria.md) § Per-row fields.
  Build clients with `max_retries=0` and retry in our own loop, or `n_attempts` and `latency_s` are
  wrong ([script-skeleton.md](script-skeleton.md) §4).
- **Scoring is the benchmark's one lenient matcher**, imported, never copied into a runner.
- **Row keys come from the sample file**, so `idx` keeps indexing the whole task.
- **Git:** pull before work, stage explicit paths only, commit per finished change, push to `origin`
  and `backup`, never `upstream`. Run `python3 .claude/scripts/check_docs.py` first.
- **Done means evidence:** paste the smoke rows or the test output. Non-empty response, parsed,
  scored, usage fields filled.

## WP1 · Draw the samples

**Done for BBH, MMLU and DocVQA, 2026-11-15:** `.claude/scripts/build_sample10.py` writes
`Tasks_benchmarks/{bbh,mmlu,DocVQA}/sample10.json` — at the benchmark root, **not in `data/`**,
where bbh and mmlu would list it as a task. `--check` proves the files byte-identical to a rebuild.
Format `{benchmark, seed, fraction, rule, created, total_N, total_n, strata: {name: {N, n, ids}}}`;
each stratum has its own generator, seeded `"<seed>/<benchmark>/<stratum>"`.

| Benchmark | Stratum | Id |
|---|---|---|
| BBH | file in `data/` | index into the task |
| MMLU | file in `data/` | index into the subject |
| DocVQA | `question_types[0]`; the workbook has no sub-benchmarks, so this is our choice | `questionId` |
| EmoBench | English only: EA `category`, EU `coarse_category` | `qid` |
| NegotiationToM | none needed; sample whole dialogues | `dialogue_id` |

**NegotiationToM:** use the format of `criteria_subsample.json` (`dialogue_ids`), taking the first
**119** (5%, the user, 2026-11-30) of the same `random.Random(42)` order. That makes it a subset of the
existing 150. The 238 written for 10% are superseded.
Record rows per task, because the scaling needs them.

**Done:** counts match § What runs, rerunning the script gives byte-identical files, every id exists in
the data. Commit before WP2–WP6 begin, as they all read these files.

## WP2–WP4 · BBH, MMLU, DocVQA — done 2026-11-19

Written as the package text asked, except where the user's decisions of 2026-11-15 overrode it: Qwen
and Gemma run from new `*_DeepInfra` folders (the legacy folders are untouched), and one prompt per
benchmark replaces "match the reported run's prompt byte for byte". Each benchmark's page holds its
runners, output, exit codes and known limits; the row fields, including the billed ledger shared by
all three cores, are in [evaluation-criteria.md](evaluation-criteria.md) § Per-row fields.

| WP | Page section | Commits | Test | Jobs |
|---|---|---|---|---|
| 2 BBH | [bbh.md](benchmarks/tasks/bbh.md) § The sample rerun | `3c268659` | `test_bbh_sample10.py` ALL PASSED (A–D) | one per model |
| 3 MMLU | [mmlu.md](benchmarks/tasks/mmlu.md) § The sample rerun | `e797ebae`, `d2eb63af` | `test_sample10.py` 37/37 | 5-shard array + `merge_mmlu_shards.py --sample sample10` |
| 4 DocVQA | [docvqa.md](benchmarks/tasks/docvqa.md) § The sample path | `a5f20074`, `9987ec5c`, `a044a395` | `test_docvqa_sample10.py` 109/109 | one per model |

Common to all three: calls run serially on the main thread, where the SIGALRM watchdog works.
Exit 1 means failed or cut rows, so resubmit. Exit 2 means a forced answer to read. Exit 3 means
Qwen or Gemma came back thinking: **archive `results_<sample>/`, do not resubmit**, since the
config is no longer the settled one. Smoke rows are in each folder's `smoke_sample10/`, not
committed.

## WP4b · BBH, MMLU, DocVQA to sample5 (the user, 2026-11-30)

The reviewed sample10 code is reused. Only what selects the sample changes, and without `--sample`
nothing may change.
- MMLU and DocVQA cores: add `sample5` to `SAMPLES`. The BBH core already takes any `sample<N>`.
- Sample-only runners and `sample_parser`: default to `sample5` where a default exists.
  `merge_mmlu_shards.py` takes `--sample sample5`.
- sbatch: `git mv run_*_sample10.sh run_*_sample5.sh`, pass `--sample sample5`, and re-size the
  counts and wall time in the comments (252 / 204 / 273 items).
- Tests: every existing test still passes, plus a check per core that `sample5` loads, selects
  exactly `sample5.json`'s ids, and writes `results_sample5/` / `smoke_sample5/`.
- Smoke: one model per benchmark, `--sample sample5 --limit 1`. Then the benchmark pages' sample
  sections give the new counts.

## WP5 · EmoBench

There is no shared core. Gemini, Qwen, Gemma and Deepseek are standalone scripts.

- Add a new sample runner per folder, on the shape of `EMO_GPT_5.6_Luna/gpt56luna_emo_eval.py`, which
  already writes every field. Swap in the client and parameters D1 selects. Legacy scripts stay as they
  are.
- Keep the upstream prompt and `reasoning_visibility.py`. Show the rendered prompts match the legacy
  script.
- **Check the scorer.** Legacy scripts compare with `==` on the parsed answer. Report whether that equals
  what produced the workbook's numbers before relying on it.
- EU is one item with two answers. Confirm how many calls an item costs; the 164-call figure above
  assumes one.

## WP6 · NegotiationToM

Mostly in place: `neg_eval_core.py` already has `--subsample`, `--tag` and `enable_row_fields()`.

- Add `sample10` to the tag allow-list in `parse_cli`.
- Opt in `NEG_Qwen`, `NEG_Gemma` and `NEG_Deepseek`: call `enable_row_fields()` and set `max_retries=0`
  with five attempts. Older runners stayed out precisely because SDK retries were on.
- Which Gemma folder runs: the reported number names Together, so `NEG_Gemma`, unless D1 says otherwise.
- `criteria_report.py` must not pick these tags up as criteria 4–5 runs.

## WP7 · Report and projection

Write `.claude/scripts/sample10_report.py` to read every `results_sample<N>/` and output
`Results/sample10_estimates.csv` plus a summary. Reuse `usage_criteria()` and `PRICES` from
`criteria_report.py`.

- Add the missing prices with the date read: `qwen3.5-9b@deepinfra` ($0.10/$0.15 from
  [model-calls.md](model-calls.md)), Gemma on Together, Gemini native. Add the `FOLDER_PRICE` rows. An
  unpriced folder is refused, never guessed.
- Apply § How the estimate works: scaling by stratum, intervals, drift check. Legacy rows may have no
  `idx`, so match on question text and report any that do not match.
- Compare tokens only within a model family; compare across families in dollars and seconds.
- Cost comes from the `billed_*` tokens. `billed_cost` and `billed_estimated_cost` are the
  provider's own dollars, a check on the price table. Report format compliance from `has_marker`
  beside `parse_ok` ([evaluation-criteria.md](evaluation-criteria.md) § Traps).
- **Before submit:** use the smoke rows to project each cell's sample cost and full-run estimate, as a
  table for the user. Three rows is a rough guide, so flag it as such, especially for thinking-on cells.
- Compute D3's MultiChallenge and Wonderbread figures here, once judging has finished.
- Test on a small fixture where the correct answer is known by hand, including a stratum where N/n ≠ 10.

## WP8 · Review

Use the `reviewer` role, one pass per package, given the diff and not the writer's conclusion. Attack
these guarantees:

- No `--sample` means identical rows, filenames and prompts to before.
- A sample run cannot write into or resume from `results/`.
- `n_attempts` and `latency_s` are true under retries and under threads.
- The prompt and parameters match D1's choice for every cell.
- A failed row is counted as failed, not scored as a silent 0 that vanishes from the reliability rate.

**Done:** `STATUS: safe-to-run` per package.

## WP9 · Quest

**Blocked until the user says they have verified the scripts. Their call, not an agent's.** One agent
only, to avoid crossed syncs. Follow [quest-cluster.md](quest-cluster.md) and the `quest-sync` and
`submit-run` skills.

- Check `squeue` first. A judging run may be on the same keys — PlanBench's Qwen uses this
  DeepInfra key.
- **DeepInfra's balance first.** PlanBench's Qwen stopped on it on 2026-11-18; Qwen and Gemma here
  draw on the same account. Also, before the first submit: Quest's `.env` files have
  `DEEPINFRA_API_KEY`, `OPENROUTER_API_KEY` and `DEEPSEEK_API_KEY`. **This is a must-check, by key
  name, in bbh, MMLU, DocVQA, EmoBench and NegotiationToM**: a bbh or MMLU runner with its key
  missing sends the OpenAI key to the other provider ([provider-gotchas.md](provider-gotchas.md)).
  Also check that no `results_sample5/` or `results_sample10/` exists there yet.
- Transfer each benchmark as one set, with `md5sum` on both sides. For bbh, MMLU and DocVQA the
  set is the core, every runner, every `run_*_sample5.sh`, `sample5.json` and the test, plus
  `merge_mmlu_shards.py` for MMLU (`git diff --name-only 1cc5bbd5 HEAD -- Tasks_benchmarks/`,
  without the READMEs and the untouched `sample10.json`). EmoBench's set is 11 files: the core,
  `sample10.json`, the test, 4 runners and 4 `run_emo_sample10.sh`; md5-check Quest's README,
  `src/configs/*.yaml`, `reasoning_visibility.py` and `data/` too, since the prompt depends on
  them. NegotiationToM's set is the core, `sample5.json`, `build_sample5.py`, the test, 3 runners
  and 3 `run_neg_sample5.sh`. Check that the new folders exist on Quest (`EMO_*_DeepInfra`,
  `NEG_Qwen_DeepInfra`): the job scripts' log paths point into them. **The pre-submit hook only checks NegotiationToM**, so
  its pass proves nothing elsewhere, and it does not cover `*.json`. On Quest the bbh test's
  Part A prints SKIPPED, because it needs git; only "ALL PASSED" is the full proof.
- Submit one small benchmark and model first, confirm its first rows, then the rest. Per-key limits
  apply; do not stack several models on one key.

## WP10 · Monitor, pull, audit

Use `monitor-run` or `check-run`, then `pull-results` and `audit-results`. Judge by rows written, not job
state. Bad data falls under the standing kill-and-resync authorisation in `CLAUDE.md`, and the report
must say what happened to the rows. Then run WP7's report and **stop for the user**.

## WP11 · Record

Only once the user confirms, and as D4 decided. Rebuild from files on disk with
`build_criteria_workbook.py` and `build_results_db.py`. Move lasting facts into their references, such as
each benchmark's page and [criteria-runs.md](criteria-runs.md), then delete this file and its routing row.
