# PlanBench — benchmark card

<!-- size-budget: 12500 -->
<!-- One benchmark, the template's fields, and the traps found building its runners on 2026-11-09.
     Every count was measured from the local tree that day; the commands are in the code cited. -->

Strategy formulation. Upstream `karthikv792/LLMs-Planning`. **Scored by the VAL validator and
upstream's own text parsers — no LLM in our scoring.** Runners for the five selected models written
2026-11-09, smoke-tested locally. The 10% pilot ran on Quest 2026-11-11 to 11-13 and was recorded as
a pilot; **the full run (2026-11-13 to 11-30) was confirmed by the user and recorded on 2026-12-01**,
replacing it (below; `## Run order` has each model's run).

## Results — full run, recorded 2026-12-01 as `PlanBench`

The user confirmed the five runs on 2026-12-01. Both workbooks and `results.db`, written by
`Results/record_planbench.py` from each model's `results/<slug>_scored.jsonl` (scorer `pb_lenient_v2`;
then `Results/result_rows.py`). It refuses unless every model is scored on the same rows, each
model's scored rows under one config as the rows record it, and the settings stated in
`Results/sheet_notes.py` match that config. Correct of the 15,076 scored rows — the sheet's
highlighted row; per-task cells, each column's settings and its caveats are under the sheet.

| Gemini | OpenAI | Qwen | Gemma | Deepseek |
|--:|--:|--:|--:|--:|
| 6,468 · 0.4290 | 11,926 · 0.7911 | 7,654 · 0.5077 | 8,377 · 0.5557 | 13,901 · 0.9221 |

Qwen wrote 15,564 rows: the 4 missing and its 386 rows under the later wording are all
`obfuscated_deceptive_logistics`, in no row. Its `results/Qwen-Qwen3_5-9B_scored.jsonl` (272 MB) is
**not in git** — over GitHub's 100 MB limit; `plan_scorer.py` rebuilds it from the five shards, which
are. Its `_health_overall.csv` predates the last save (15,568 rows, 21 empty) and the recorder does
not read it. The pilot's numbers, superseded: 653 · 0.4316, 1,189 · 0.7859, 687 · 0.4541,
848 · 0.5605, 1,392 · 0.9200 of 1,513 (scorer v1).

## Paths

| | Path |
|---|---|
| Local | `Transition_processes_benchmarks/LLMs-Planning_bench` |
| Quest | `/gpfs/projects/p32983/Transition_processes_benchmarks/LLMs-Planning_bench` — created by the first sync, 2026-11-11 (it did not exist on 2026-11-09). Holds only what generation reads: `plan_eval_core.py`, the five `PLAN_*` folders, `plan-bench/prompts/`. `.env` was copied **on Quest** from `Awareness_in_LLM/.env`. `/projects/p32983/LLMs-Planning-main` is `cpz1698`'s copy: not ours, not touched |

## Layout — which of upstream's two trees is used

| Tree | What it is | Used? |
|---|---|---|
| `plan-bench/` | the PlanBench paper: 10 tasks, **prompts already generated** in `plan-bench/prompts/<domain>/<task>.json` | **yes** |
| `llm_planning_analysis/` | the README leaderboard: zero-shot task 1 | no — its prompt generator needs Fast Downward, its scorer defaults to a `gpt-4o` translator, and Randomized Mystery has no config |

The two trees share file names and differ in code, so a path alone does not say which ran.

Ours, at the benchmark root: `plan_eval_core.py` (generation: rows, messages, retry/halt harness,
checkpoint, shards, generation health — **never scores**), `plan_scorer.py` (offline scoring),
`setup_scorer.sh` (builds what the scorer needs), and one folder per model holding a ~50-line runner
and `run_plan.sh`. Keys in the root `.env` (gitignored).

| Slot | Folder | Model id | What the runner sets |
|---|---|---|---|
| OpenAI | `PLAN_GPT_5.6_Luna` | `gpt-5.6-luna` | `reasoning_effort="low"` (required), `max_completion_tokens=16384`, `seed=42` |
| Gemini | `PLAN_Gemini_Flash3.5lite_OpenRouter` | `google/gemini-3.5-flash-lite` | `reasoning.effort="minimal"` (fixed), `max_tokens=8192`, `seed=42` |
| Gemma | `PLAN_Gemma_DeepInfra` | `google/gemma-4-31B-it` | no reasoning parameter, `temperature=0`, `max_tokens=4096`, `seed=42` |
| Qwen | `PLAN_Qwen_DeepInfra` | `Qwen/Qwen3.5-9B` | `extra_body.reasoning.enabled=False` (fixed), `temperature=0`, `max_tokens=8192` (**was 4096 — it bound, see Run order**), `seed=42`; prompt ceiling = the **budget sentence of 2026-11-12** (the answer-only instruction tried on 2026-11-13 is archived, see "That rerun's outcome"); **a reply cut at 8,192 is called again, then forced** (`CutRetry`, below); route `deepinfra` on every row; call timeout 900 s a call |
| Deepseek | `PLAN_Deepseek` | `deepseek-flash` | prompt ceiling as a second system message (AwareBench's sentence **plus a 16,384-token budget since 2026-11-12**), `temperature=0`, `max_tokens=16384`, `seed=42`; **a reply cut at 16,384 is called again, then forced** (`CutRetry`) — the forced call hands back its reasoning, thinking disabled, `max_tokens=4096` |

**Every output cap is chosen, not measured** — raised from AwareBench's short-answer caps because an
answer here is a multi-step plan. The pilot's `finish_length` column is the measurement.

Messages: upstream's chat system message (`utils/llm_utils.py`) plus the shipped `query` verbatim;
no `stop` (upstream sent none to chat models). Rows store `query_sha1`, not the prompt.

## Expected counts — the acceptance test

`plan_eval_core.EXPECTED`: 53 prompt files ("slices"), checked against the disk at every load.

| Domain | Tasks shipped | Rows per task | pilot10 per task |
|---|---|--:|--:|
| `blocksworld` | all 10 | 500 | 50 |
| `blocksworld_3` | all 10 + `task_3_plan_verification_with_llm_plans` (99) | 100 | 10 |
| `mystery_blocksworld` | all 10 | 500 | 50 |
| `mystery_blocksworld_3` | 9 (no task 5) | 100 | 10 |
| `logistics` | all 10 (task 5: 12 rows) | 285 | 29 (task 5: 2) |
| `depots` | task 1 only | 500 | 50 |
| `obfuscated_deceptive_logistics` | task 1 (285), task 2 (207) | — | 29, 21 |
| **Total** | 53 slices | **15,568** | **1,563** |

pilot10 = every 10th instance by sorted `instance_id` in every slice (`ceil(n/10)`). Per task,
pooled: t1 228, t2 170, t3 149 (+10), t4 149, t5 112, t6 149, t7 149, t8_1–t8_3 149 each.

## Scoring — `plan_scorer.py`, scorer `pb_lenient_v2`

| Tasks | Headline (`correct`) | How |
|---|---|---|
| 1, 4, 5, 6, 8_1–8_3 | plan valid | upstream text→PDDL parser, then VAL; tasks 4 and 6 against upstream's `new_instance`, task 5 against the generalized instances |
| 2 | valid **and** optimal length | optimal = length of the shipped ground truth (`astar(lmcut())`, unit-cost domains) — no Fast Downward run |
| 3 | verdict valid/invalid (binary) | ported `parse_output`; `acc_w_type` and `acc_w_expl` reported beside it |
| 7 | resulting state equal | upstream `text_to_state`; lenient compares sets (a fact stated twice counts once), upstream mode sorted lists |

`acc` keeps empty responses in the denominator; `acc_answered` is upstream's denominator. One lenient
extraction for every model (`extract()`): cut at the first `[STATEMENT]`, take the last
`[PLAN]…[PLAN END]` block, strip markdown, bullets and step numbers. An empty plan still goes to VAL.
A task-7 state (lenient, `final_state`) is the model's final stated answer. Take the region after
the last `[RESULTING STATE]`, or with no bracketed marker after the last line opening with a
"Resulting State" heading, or else the whole reply. Cut it at the next upper-case prompt marker
(`[PLAN]`, `[STATEMENT]`), not at any `[`. Within it, read the last paragraph that states a fact.
Lines and sentence ends separate facts as `,` and ` and ` do. A clause saying something "no longer"
holds is dropped, as upstream drops one with ` not `, and a lead-in ending in `:` states no fact.
The state is compared with the gold as a set.

**v2, 2026-11-22, the user's decision** ("这个打分稍微宽松一点 所有的model 的结果都打分"). v1 needed the
bracketed marker and parsed the whole reasoning without it. It read a bulleted list as one fact, cut
at a placeholder such as Qwen's "[color]", read "no longer clear" as clear, and compared lists, so a
restated fact counted twice. Two reviewer passes shaped the rule. A whole-region read credited one
wrong Qwen answer from prose fragments, and a first last-paragraph rule still lost answers to the
`[` cut (44 rows, Qwen only), to "no longer" (about 45) and to "clearly:" lead-ins (3). Only task 7
moved. Full set, by-task table, v1 → v2:

| Model | Task 7 correct | Total |
|---|--:|--:|
| Deepseek | 663 → 688 | 0.920 → 0.922 |
| GPT | 418 → 557 | 0.782 → 0.791 |
| Gemma | 395 → 468 | 0.551 → 0.556 |
| Qwen | 19 → 349 | 0.486 → 0.508 |
| Gemini | 349 → 488 | 0.420 → 0.429 |

- **Two rows went 1 → 0, both Gemini blocksworld.** #278's final answer reads "the red block is the
  table", and v1's whole-text parse matched it by coincidence. #209 says "the yellow block is no
  longer clear", where the gold has it clear, so v1's credit was false.
- **Known residuals, not fixed:**
  - Upstream's ` not ` filter drops a whole clause. In Gemini bw3/79, "holding the blue block (the
    hand is not empty)" loses its holding fact.
  - Capitalised mystery facts are not parsed ("Pain object b"): GPT 6, Gemini 2, Gemma 6, Deepseek
    6 and Qwen 2 rows.
  - Explanation fragments (", because the orange block is on top of it") give a malformed fact in a
    few rows.
- The rest of the still-wrong rows the reviewer sampled are genuine errors. Qwen omits a clear or
  on-the-table fact, or calls a held block clear.
- The pilot recorded on 2026-11-13 was scored by v1. The full set was recorded with v2 on 2026-12-01.

**749 of task 7's 1,485 rows cannot score for any answer**, under v1 and v2 alike (reviewer,
2026-11-22). Upstream's own rendering of each gold (`task_utils.get_state_translation`, which wrote
the few-shot answers), fed back through `text_to_state`, returns the gold in only some instances:

| Domain | Instances that parse back to their gold |
|---|--:|
| blocksworld | 500 / 500 |
| blocksworld_3 | 100 / 100 |
| mystery_blocksworld | 80 / 500 |
| mystery_blocksworld_3 | 56 / 100 |
| logistics | 0 / 285 |

- Mystery: `text_to_pddl.py:320` splits on the template `'{} craves {}'`, which never occurs in
  text, so "object a craves object b" becomes `craves_a`.
- Logistics: the parser emits `at_airplane_0_location_1_0`, while the gold has `at_a0_l1-0` plus
  type facts that are never written.
- A perfect model scores 736 / 1,485. These rows are zero by construction, like the obfuscated
  slices, but they sit inside the by-task table. Excluding them or repairing the parsers is the
  user's call.

**Self-test** (`plan_scorer.py --selftest`): upstream's stored GPT-4 responses, blocksworld and
blocksworld_3, all 10 tasks. In `upstream` mode it reproduces upstream's stored verdict on **every
row of 9 tasks**; task 7 differs on 2 of 500 and 2 of 100 (upstream's older state parser, both
directions). Lenient mode changes one task-4 verdict, in the model's favour. From v2 it also
differs from upstream's stored verdict on 18 task-7 rows (bw 15, bw3 3), all read by hand:
- 11 go 0 → 1. v1 read "no longer on the table" as on the table, or counted a restated fact twice.
- 7 go 1 → 0. GPT-4 wrote "X is no longer clear" where the gold has X clear, and upstream's own
  parser had credited it. Mystery, logistics and
depots have no upstream fixture — the pilot is their first test.

Needs VAL and `tarski` 0.7.0, which Quest's shared env lacks: **score locally**, after
`setup_scorer.sh` (VAL built for this platform; Python 3.12 env), with
`.scorer-env/bin/python plan_scorer.py PLAN_<Model> --model <id> --sample pilot10`.

## Output and logs

- generation: `PLAN_<Model>/results_pilot10/<slug>_shard{k}of5.jsonl` (full set: `results/`; a
  `--limit` run: `smoke/`, gitignored), `<slug>_negotiated_params.json`, and per slice
  `<slug>_health.csv` + `<slug>_health_overall.csv` (`complete` 1 = every count met, no empty row,
  no fragment a backend cut off, one config). **`complete` does not cover `finish_length`**: a row
  that hit our output cap is a measurement of whether the cap binds, not a missing row — read that
  column before trusting a number. `<slug>` is the model id with `/`→`-`, `.`→`_`.
- scoring: `<slug>_scored.jsonl`, `<slug>_scores_by_slice.csv`, `<slug>_scores_by_task.csv`.
  **The by-task table leaves out the two `obfuscated_deceptive_logistics` slices** (they score 0 for
  every model, below); the by-slice table keeps them. A plan on which VAL **crashes or prints
  `Error in type-checking!`** is scored invalid with `val_crash` set (a column in both tables); VAL
  silent for any other reason is a `scorer_error` and makes the scorer exit 1, as does a crash share
  above 5% of the plans that reached VAL; a missing PDDL file or VAL aborts it.
- SLURM: `log_<k>.txt` / `.err` per shard in the model folder. Halt markers are tagged by shard
  (`shard2_FAILURE_HALT.txt`). **A shard exits 1 if any of its own rows is empty or interrupted**, so
  `COMPLETED 0:0` is a usable signal; resubmitting the shard retries exactly those rows.
- **A backend-interrupted reply is never an answer**: `finish_reason` `error` (OpenRouter, on HTTP
  200, with a fragment as content) or `insufficient_system_resource` (DeepSeek) is retried, and if
  every attempt ends so the row is written empty.
- **`--slices` is refused without `--limit`**: on a real run it would rewrite the shard file without
  the rows outside the selection. A repair is a plain resubmit of the shard. **SIGTERM is meant to
  save the rows since the last periodic save, and on Quest it never has** (reviewer, 2026-11-19).
  Jobs 9395248 and 8157895 were `scancel`led, and each shard kept only its last multiple of
  `--save-every`, with no `calls:` line after the cancel. At least 24 paid rows were lost on
  2026-11-19. The cause is unestablished: `run_plan.sh` runs python without `exec`, or SIGKILL
  comes first. Locally the handler works. Until it is settled, plan for losing up to `--save-every`
  − 1 rows a shard at any stop, and pass `--save-every 1` where rows take minutes.
- **A reply cut at the cap: called again, then forced — `plan_eval_core.CutRetry`, the user's rule
  of 2026-11-13** ("让他第二次重新跑的时候，不要超出这个思考的上限…如果说他就是不受约束，那就直接回答"),
  on Qwen and Deepseek. A first call that ends at `length` is called again fresh under the runner's
  `RETRY_CEILING` (told it overran, must stay inside the limit, half the budget for reasoning); if
  that is cut too, its text goes back with "give your final answer now" — the forced answer. The
  steps, the row fields and the retry semantics are `CutRetry`'s docstring. **Rows whose first call
  was cut = `cut_retry` in the health file**; forced ones = `forced_answer`. A cut row keeps its
  first call's answer in full (`first_response`): scoring that alone gives the single-call number
  the other three models have. GPT, Gemini and Gemma do not have the retry: 0, 0 and 28 pilot rows
  hit their caps.
- **`--force-cut` calls only the stored rows that ended at `length`** (and any empty one), through
  the runner's `CutRetry` from its first call — for a runner whose config holds a `forced_answer`.
  It accepts rows stored under that config without the `cut_retry`/`forced_answer` keys and no other, copies each shard file to
  `results_archive_before_forced_answer_<date>/` before rewriting it, and carries every kept row
  under the new config: **all five shards must run it**, or the sample holds two configs. A forced
  row says so (`forced_answer`, counted in the health file); **`finish_length` then counts forced
  answers that filled their own cap**, plus second calls cut with nothing to hand back. **The
  truncation rate is the `cut_retry` rows** — a row cut once and answered by the retry ends `stop`
  with no `forced_answer`, so neither `length` nor `forced_answer` counts it (reviewer, 2026-11-13). A
  stored cut row stays in the file until its own call returns an answer. Exits: 1 for an empty row
  or one still cut; **2 for a forced answer that filled its cap or reasoned again**
  (`forced_reasoned`) — read those before scoring.
- **`--carry-prompt-change` resumes across a reworded ceiling — the user's decision of 2026-11-19,
  for Qwen's last full-set rows.** A plain resume refuses any config change. With the flag, a stored
  row whose config differs only in the wording of `prompt_ceiling` or `cut_retry.prompt` is kept,
  under its own stored config; any other difference is still refused, including a ceiling missing
  on one side. Only missing and empty rows are called, under the new wording. The set then holds two
  configs. The health file says so (`configs` 2, `complete` 0), and that is expected. To split the
  rows, read `config.prompt_ceiling` in the shard files: `_scored.jsonl` drops `config`, so join on
  `uid`. `plan_eval_core.load_checkpoint`; not with `--limit`, `--force-cut` or `--health-only`.
  **Every later resubmit of that set needs the flag too.** A plain resume and `--force-cut` both
  refuse a two-config file. Their refusal says "archive and start clean", and following it would
  orphan every paid row. A halt's "a plain resubmit is safe" means with the flag here. The flag
  accepts any non-empty wording, so pin the old wording before using it elsewhere.
- **Upstream's `results/` and `responses/` under both trees carry no model of ours** — not our numbers.

## Run order

1. User verifies the scripts. 2. `quest-sync`: create the Quest folder; send `plan_eval_core.py`,
the five `PLAN_*` folders and `plan-bench/prompts/` (105 MB); copy `.env` on Quest. Generation reads
nothing else. 3. In each `PLAN_*`: `sbatch run_plan.sh` — five shards of the pilot at once (wall
time 4 h; the 15-row local smoke measured median latencies of 1–4 s for GPT, Gemini, Gemma, Deepseek,
about 20–30 min a shard). **Qwen is the long pole**: it writes long visible analysis with
`reasoning` off (pilot shards of 2–17 h, see below). This DeepInfra route's speed varies — see
"Qwen's route speed".
4. `monitor-run`. 5. `pull-results`. 6. Score locally (above); `audit-results`. The full set is
15,568 rows, ~3,100 a shard: size its wall clock from the pilot's `latency_s_median` first.

**Full run submitted 2026-11-13 19:25 CST** (the user: "现在可以开始跑正式的这个plan benchmark了"):
five arrays of five **interleaved** shards (`shard_slice`; 3,113–3,114 rows each), `--sample full`
into `results/`, logs `log_full_<k>.txt` / `.err` so the pilot's `log_<k>` stay. Sized from the
pilot's summed latency ×10, interleaved: GPT ~7 h, Gemini ~3 h, Gemma ~22 h, Deepseek ~13 h, Qwen
~88 h before `CutRetry`'s extra calls and up to ~142 h with them — close to `long`'s 7-day wall; at
the wall the shard loses the rows since its last periodic save (SIGTERM's save does not happen on
Quest, see above), and the same command resumes. Before submitting: no `results/` in
any `PLAN_*` on Quest, 64 files md5-matched (core, both `CutRetry` runners and Qwen's `run_plan.sh`
transferred). A shard file holding rows of another shard is now refused, not silently pruned.

| Model | Job | Partition, limit | Command, in the model's folder on Quest |
|---|---|---|---|
| GPT | 8595422 | normal, 24 h | `sbatch --partition=normal --time=24:00:00 --output=log_full_%a.txt --error=log_full_%a.err run_plan.sh --sample full` |
| Gemini | 8595423 | normal, 12 h | the same, `--time=12:00:00` |
| Gemma | 8595424 | normal, 2 days | the same, `--time=2-00:00:00` |
| Deepseek | 8595425 | normal, 2 days | the same, `--time=2-00:00:00` |
| Qwen | 8595426 | long, 7 days | the same, `--partition=long --time=7-00:00:00` |

**First-rows gate passed, 19:58 (33 min):** every shard of every model writing, 0 empty, one config
each, no halt marker, every `log_full_*.err` empty. Rows: Gemini 3,180, GPT 1,860, Gemma 1,000 (one
`length`, no retry by design), Deepseek 920, Qwen 240. Qwen's `CutRetry` at work: 5 rows cut at
8,192, four answered by the retry in 872–1,319 tokens, one forced in 22 tokens with no reasoning.
All still in blocksworld, the easiest domain — the rates are not yet a finish-time estimate.

**Gemini stopped on OpenRouter credit, 22:09 (2 h 43 min):** all five shards wrote
`shardN_BILLING_HALT.txt` and exited 1 on the second 402 wording ("can only afford 7203"); the
account read `total_credits` 65, `total_usage` 65.11. 15,356 of 15,568 rows, md5-pulled and
committed; one empty row (the call the halt interrupted, retried on resume). **All 213 missing rows
are `obfuscated_deceptive_logistics`** (task 1: 23, task 2: 190), which score 0 by construction
(Traps), so every by-task row is complete. They cost ~$0.2 at its 263 task-1 rows' tokens; once
credit is added the same command resumes. Qwen at 22:28: 1,020 rows, `cut_retry` 87, forced 38 —
plan_optimality cuts 17% of rows against task 1's 1.2%, and ~40% of its retries are cut again.

**GPT finished, 2026-11-14 ~01:50** (job 8595422, all shards `COMPLETED 0:0` in 6 h 19–6 h 29 min):
15,568 rows, 0 empty, no `length`, `complete` 1, every `.err` empty; 18 files pulled md5-identical
and scored. Confirmed by the user 2026-12-01. Its 88 task-3 `parse_fail` (79 in logistics) are replies
that wrote a plan and no verdict — no answer, so wrong, not a formatting penalty. **Deepseek's
`CutRetry` binds on one slice:** at 02:03, 114 rows cut at 16,384, 105 of them in
`logistics/task_2_plan_optimality` (37% of its 285), 62 forced — every forced answer `stop`, 263–819
tokens, no reasoning, none empty.

**Deepseek stopped on DeepSeek balance, 03:40 (8 h 14 min):** all five shards wrote
`shardN_BILLING_HALT.txt` on `402 insufficient_balance_error` and exited 1; `/user/balance` read
`total_balance` −0.04, `is_available` False. 10,025 of 15,568 rows, 0 empty, `cut_retry` 215,
forced 137; md5-pulled (16 files) and committed. The 5,543 missing rows are the rest of
mystery_blocksworld from task 2 on, all of mystery_blocksworld_3 and both obfuscated slices — about
4.9 M prompt and 18.9 M completion tokens at the pilot's per-slice means (the run's own where a
slice has ≥20 rows), ~$12 off-peak to ~$24 peak before `CutRetry`'s extra calls. Spent so far:
14.1 M prompt, 22.9 M completion. Once topped up the same command resumes.

**Gemma finished but one row, 2026-11-14 ~16:30** (job 8595424): shards 0–3 `COMPLETED 0:0` in
20 h 06–20 h 15 min; shard 4 exit 1 after 20 h 59 min on one empty row
(`mystery_blocksworld|task_8_1_goal_shuffling|74`, five calls past the 240 s hard limit; 37 such
timeouts in the run, the rest answered on retry). 15,568 rows, 373 `length` (185 of them
obfuscated); 18 files md5-pulled and scored interim: 8,304 of 15,076 by-task rows (0.551; pilot
0.561). Resubmitting shard 4 alone (`--array=4`) refills the row. Confirmed by the user 2026-12-01.

**Qwen stopped on DeepInfra balance, 2026-11-15 03:05 (31 h 40 min)** — as `FAILURE_HALT`, because
DeepInfra's 402 wording was not a billing signature (provider-gotchas.md § Classifying a refusal;
added to `plan_eval_core.py` the same day, not yet on Quest). 9,252 rows, 45 empty (retried on
resume), `cut_retry` 609, forced 337; 11 `length` rows are forced answers that filled the 4,096
cap, so shards will exit 2 at the end. 16 files md5-pulled. 6,361 rows left: 4,947
mystery_blocksworld, 900 mystery_blocksworld_3, 492 obfuscated, 22 logistics — ~11.9 M prompt,
21.7 M completion at the run's per-slice means, **~$4.5 at DeepInfra's $0.10/$0.15** (read
2026-11-15); spent so far 15.4 M / 25.9 M, ~$5.4.

**Resumed 2026-11-15 16:38 after the user topped up all three accounts** ("接着上次没有跑完的跑就可以";
OpenRouter 9.89 left, DeepSeek 19.95, DeepInfra answered a probe): `plan_eval_core.py` transferred,
64 files md5-matched; each model's original command plus `--open-mode=append` so the first logs
stay — Gemini 8870964, Deepseek 8870965, Qwen 8870966 (long, 7 days), Gemma 8870967 (`--array=4`).
Every shard cleared its own halt marker and called only the missing rows. **Gemini and Gemma were
complete by 16:49:** 15,568 rows each, 0 empty, `complete` 1, one config; pulled md5-identical and
scored — Gemini 6,329 / 15,076 (0.420), Gemma 8,304 / 15,076 (0.551). Confirmed by the user 2026-12-01.

**Deepseek 14 rows short on DeepSeek balance again, 2026-11-16 00:35** (job 8870965, 7 h 05–7 h 57
min): shards 0 and 4 `COMPLETED 0:0`, shards 1–3 `shardN_BILLING_HALT.txt` and exit 1, balance −0.00.
15,554 of 15,568 rows, 0 empty, one config, `cut_retry` 437, forced 279; one forced answer filled its
4,096 cap (mystery_blocksworld_3 task 2, shard 3), so shard 3 exits 2 once resumed. **The 14 missing
rows are all obfuscated_deceptive_logistics task 2**, outside the by-task table, so the score is
already final: **13,876 / 15,076 (0.920; pilot 0.920)**. 18 files md5-pulled. The $19.95 covered
5,529 rows; DeepSeek's peak window (01–04 and 06–10 UTC on weekdays, 19:00–22:00 and 00:00–04:00 CST)
doubled the price of most of the second half.

**Deepseek complete, 2026-11-18 17:08**, after the user's top-up (balance 1.91). The 64 files were
md5-matched first. Job 9292805 used `--array=1-3`, `--open-mode=append` and `--time=04:00:00` and
called only the 14 missing rows. Every one was cut twice and then forced, with 299–585-token answers.
Shards 1–2 finished `COMPLETED 0:0` in 10–20 min. Shard 3 exited 2 after 39 min: its one forced answer
that filled the cap is a "feast / overcome" loop with no `[PLAN END]`, scored wrong.
- 15,568 rows, 0 empty, `complete` 1, one config.
- `cut_retry` 451, forced 293.
- One `reasoning_content` fallback: blocksworld task 3 #38 in the first run, which stopped with empty
  content.

The 18 files were md5-pulled and rescored. The score is unchanged at **13,876 / 15,076 (0.920)**. Confirmed by
the user 2026-12-01.

**Qwen at 9,627 rows the same hour** (job 8870966, all five shards running): 2 empty rows, 30
`length` rows that are all forced answers filling the 4,096 cap (20 in mystery_blocksworld task 1).
Since the resume the route has streamed about 24 tokens/s a stream, half the first run's rate, and
answered some calls with `429 engine_overloaded` (provider-gotchas.md § Classifying a refusal). The
two empty rows are mystery task 1 rows that spent all five attempts on it; the shard's resubmit refills
them. Mystery task 1 cuts 63% of rows and averages 355 s a row. About 5,900 rows are left, which is
3–4 days at this speed and within the 7-day wall.

**Qwen stopped on DeepInfra balance again, 2026-11-18 23:48** (job 8870966, 3 d 7 h). All five
shards wrote `shardN_BILLING_HALT.txt` and exited 1. The 402 "positive balance" wording was classified
as billing this time.
- State: 14,984 rows, 26 empty (429 or timeout on every attempt), 73 `length`, `cut_retry` 3,216,
  forced 2,256, one config. 16 files md5-pulled.
- 610 rows left. 130 count toward the score: the tails of mystery_blocksworld and
  mystery_blocksworld_3, plus the 26 empty rows. 480 are obfuscated_deceptive_logistics, outside the
  by-task table.
- Expected spend: about 4.0 M prompt and 6.9 M completion tokens, with the obfuscated rows guessed at
  12k each because the run has too few of them. That is about $1.4–2.5.

**Qwen resumed 2026-11-19 14:24, then stopped at 19:19 to change the prompt** (job 9395248, `long`,
`--open-mode=append`; 64 files md5-matched first).
- In 4 h 55 m it wrote 194 rows and refilled all 26 empty ones. That is about 40 rows an hour. Nearly
  every row hit the 8192 cap, was retried, and hit it again.
- The user then had the ceiling name a budget: reasoning under 4000 tokens, under 2000 on the retry
  (`PLAN_Qwen_DeepInfra/qwen_di_plan_eval.py`). It applies to the rows still to run, not to a rerun.
- The last periodic saves left 15,178 rows: 0 empty, 78 `length`, `cut_retry` 3,346, forced 2,370,
  one config. 16 files md5-pulled. At least 24 rows answered after those saves were lost, because
  `scancel` did not trigger the final save (above). All of them were obfuscated rows.
- **All 390 rows left are obfuscated_deceptive_logistics**: 183 of task 1 and all 207 of task 2,
  outside the by-task table. **So every scored row ran under the original wording**, and Qwen's score
  is final now, as Deepseek's was at 15,554.
- The 390 rows are resubmitted with `--carry-prompt-change --save-every 1` (above). The set they
  finish will hold two configs, and only these two unscored slices carry the new one.

**Qwen's tail, 2026-11-22 to 11-30, closed by the user's decision: the rest count as 0.**
- Job 9937792 ran. On 11-23, DeepInfra returned 429 "Model busy" and timed out at 900 s, and shards
  1, 3 and 4 wrote `FAILURE_HALT` after 10 failed rows in a row. They were resubmitted as job
  3600264 once a probe passed.
- By 11-24 all 15,568 rows were written, 21 of them empty. These were obfuscated rows where every
  call hit the 900 s limit five times.
- A refill (job 4321496) was cancelled after 4 minutes on the user's word: "qwen的这些不用管 按照0分计算".
- **Final: 15,564 rows, 15 empty and 4 missing, all obfuscated (unscored).** Two configs, as
  declared: 386 rows under the new wording, 370 of them cut and 359 forced. 18 files md5-pulled.
  Score unchanged, 7,654 / 15,076 (0.508, scorer v2).
- **Why rows went missing (a known limit, not fixed):** a resume keeps an empty row out of the
  records until its call returns. With `--save-every 1`, the first refilled row's save rewrote shards
  3 and 4 without their two still-empty rows. Only content-free rows can vanish this way, and the
  next resume calls them again.

Once topped up, resubmit all five shards on `long` with `--open-mode=append`.

**Pilot submitted 2026-11-11 14:44** (arrays 8157873 GPT, 8157875 Gemini, 8157876 Gemma, 8157877
Deepseek, 8157878 Qwen; 64 files md5-matched, Quest `load_rows` gave 1,563 / 15,568 unique uids).
Observed in the first 40 minutes: **Gemini finished** all five shards in 15–17 min (1,563 rows,
0 empty, `finish_length` 0, `complete` 1); GPT's shards 0 and 1 within 36 min. **Shard cost is not
even.** The mystery_blocksworld shards (shard 3 = mystery only) write long answers — Gemma 692
tokens, 44 s a call, on a prompt where the 15-row smoke had medians of 1.6 s — and DeepInfra hung
calls on Gemma and Qwen (`TIMEOUT 1/5`, 240 s / 600 s) that the retry absorbs. A shard that does not
fit its wall time stops at its last periodic save (see above); resubmit only that index with a longer
limit (`sbatch --array=3 --time=… run_plan.sh`, command-line options override the `#SBATCH` lines).

**Where it ended up, 2026-11-11 22:30.** GPT and Gemini: 1,563 rows each, 0 empty. Gemma: shard 4
reached its 4 h wall at 280/311 and was resumed unchanged (job 8215431, 1 h 09 min): 1,563 rows, 0
empty, `complete` 1. Deepseek: 1,563 rows, **11
empty** — all `task_2` (logistics 1, mystery_blocksworld 4, obfuscated 6), each five attempts that
spent all 16,384 tokens on reasoning; shards 2–4 exit 1 for that reason by design. The user first
accepted them as no-answer rows, then on 2026-11-12 had the token budget added to the prompt and the
pilot rerun — see the next paragraph. Cap hits elsewhere: Deepseek 17 rows (1.1%), Gemma 28 (1.8%).

**Deepseek's prompt ceiling now states the budget, and it does not bind the reasoning.** The
second system message was AwareBench's "Think briefly…" sentence; the user asked for the 16,384-token
budget to be added, as for Qwen, and the pilot rerun (job 8436559). The run without the budget is kept
as `results_archive_ceiling_without_budget_20261112`. Probe on 23 rows before the rerun: **10 of the 11
empty rows were empty again**, with `reasoning_tokens` still 16,384; 3 of 6 rows that had returned a
partial answer now returned none; 6 of 6 previously correct rows stayed correct (median 1,082
tokens). Its reasoning is hidden and the request does not reach it. The levers left are a larger
`max_tokens` or accepting the rows as no-answer; neither has been tried.
**The rerun confirmed the probe** (pulled and scored 2026-11-13): 1,563 rows, one config, **17 empty
(was 11)** — all `task_2` again (mystery_blocksworld 9, obfuscated 7, logistics 1), 9 of them the
same rows — and 20 `finish=length` in all (was 17): those 17 and 3 whose plan was cut after ~16,100
reasoning tokens; reasoning tokens median 1,113 (was 1,185). Scorable
slices: 1,392 of 1,513 correct against 1,377 without the budget, with 33 rows turning correct and 18
turning wrong, so the difference is the route's own variation as much as the sentence.

**Those 20 rows were to get a forced answer** (the user, 2026-11-13: "如果到了那个上界依然没有想出来就直接
回答"), written and smoke-tested (two `task_2` rows forced, `stop` in 49–592 tokens) but never run:
**the same day the user put a retry before it** ("让他第二次重新跑的时候，不要超出这个思考的上限") —
`CutRetry`, above — **and started the full run with it**. The full set contains every pilot row, so
the pilot's cut rows are not repaired on their own.

**Qwen's 4,096 cap bound, and the run was replaced.** Stopped at 7 h 42 min with 760 rows, 0 empty:
**227 (29.9%) `finish=length`, only 13 of them with `[PLAN END]`** — mystery_blocksworld 132 of 180,
logistics 44 of 66, depots 12 of 37, blocksworld 36 of 367. The truncated replies are long chain of
thought cut mid-sentence (no repetition loops; at 480 rows the other replies' completion tokens had
median 1,168, p90 2,940). Per-shard latency median 59 s (easy blocksworld shard) to 276 s (mystery shard), 5
shards. The user raised the cap to 8,192 on 2026-11-11 (timeout 600→900 s, wall time 16→48 h) and
the 760 rows (with their logs) were archived on Quest as `results_archive_max_tokens4096_*`, not
mixed in, and Qwen was resubmitted as job 8223099 (5 shards, 4 h 19 min to 17 h 30 min, all
`COMPLETED 0:0`). Local smoke at 8,192 on two mystery_blocksworld rows: both ended `stop` with
`[PLAN END]`, at 2,612 and 5,293 tokens (185 s, 315 s) — the second is one a 4,096 cap would have cut.

**The 8,192 cap still binds, audited 2026-11-12.** 1,563 rows, 0 empty, one config, but 394
`finish=length` — 349 of the 1,513 rows in scorable slices (23.1%), **252 of 500 in
mystery_blocksworld**, 40 of 263 in logistics, 15 of 500 in blocksworld. Those rows score 4.9% against
54.6% for the rows that finished, and only 53 of the 349 reached `[PLAN END]`. They are long thought
cut short, not loops (mean share of the most repeated line 1.6%). Raising 4,096→8,192 rescued 104 of
the 227 rows the old run had truncated (36 of them correct); 123 still hit the cap. So **Qwen's
PlanBench number is a lower bound set by the cap**, and a cap that does not bind (≥16 k, as GPT and
Deepseek have) is 5–23 min for a reply that fills it (16,384 tokens at 52 down to 12 tokens/s). At
`temperature=0, seed=42` the route is not reproducible: of the 533 rows that had finished under the
old cap, only 60 came back with identical text.

**Prompt ceiling added to Qwen on the user's instruction, 2026-11-12.** A second system message tells
it the whole reply must fit 8,192 tokens, to stop re-checking, and to answer as soon as it has a
solution (`prompt-ceiling.md`; a request, not a limit). It changes the prompt, so **the Qwen results
with and without it are two configurations**: the run without it is kept, not mixed in, as
`results_archive_max_tokens8192_noceiling_20261112` (Quest and local). Probe on 20 rows, same
parameters, before the rerun: of 12 rows the old run had cut at 8,192, **5 still hit the cap** (was
12) and 3 were correct (was 1); 4 rows it had answered correctly stayed correct. Several finished
at 6,700–7,300 tokens and were still wrong, so it shortens the tail without removing it.
**The rerun with the ceiling** (job 8432297, shards 2 h 03 min to 13 h 25 min, all `COMPLETED 0:0`;
pulled and scored 2026-11-13): 1,563 rows, 0 empty, one config. `finish=length` 367 (was 394) — 320
of the 1,513 scorable rows (was 349), **mystery_blocksworld still 233 of 500** (was 252). Correct 687
of 1,513 against 653 without it, but **366 rows changed verdict between the two runs** (200 turned
correct, 166 turned wrong), so +34 is small beside what the route varies by on its own. It is
cheaper: summed latency 40.1 h against 57.7 h, median reply 2,385 tokens against 2,717. Task 7 fell
to 2 of 149 (was 11). The cap still binds, so the number is still a lower bound.

**Qwen's long answers shortened by an answer-only instruction, 2026-11-13 — and its plans lost with
them (rerun below).** Asked why the cap kept
binding, I tried the other ways of switching thinking off on a short and a long (mystery) prompt:
`reasoning.enabled=False`, `chat_template_kwargs.enable_thinking=False` and `reasoning_effort="none"`
all gave the identical reply (784 tokens on the short one), and with no switch the thinking goes to
`reasoning_content` and `content` stays empty. So the switch works; with thinking off this model
writes a long analysis in the answer, which is its own style, and a budget sentence barely moves it.
What did: *"Do not explain, analyse or think step by step. Reply with the final answer only, in
exactly the format the task asks for. Your whole reply must fit within 8192 tokens."* On 60 rows (24
that the budget run had truncated, 36 stratified others), against that run's own result on the same
rows: truncated 24 → 2 of the 24 (3 of 60), median reply 4,645 → 64 tokens, median latency minutes → 4
s, correct 19 → 23 of 60 (6 of the 24 against 1; 17 of the 36 against 18 — within the route's
variation). "At most ten short lines of reasoning" did worse (16 correct, 5 truncated). The 3 rows
that still hit 8,192 are plan-writing rows (tasks 1, 2 and 4) that cycle through the same actions
without stopping — it looks like greedy decoding looping, which the cap catches. **Qwen is now measured as a model that answers directly, like Gemma
and Gemini**, not as one that reasons in its answer; the two earlier configurations are kept as
`results_archive_max_tokens8192_noceiling_20261112` and `results_archive_budget_prompt_20261113`.
Rerun: job 8538373, `--time=06:00:00`.

**That rerun's outcome, 2026-11-13: the cap almost stopped binding and the score fell.** Five shards
`COMPLETED 0:0` in 0.6–2.8 h; 1,563 rows, 0 empty, one config; pulled md5-identical and scored.
Against the budget-prompt run on the same rows: `length` 367 → 90 rows, median reply 2,385 → 62
tokens, summed latency 40.1 → 6.5 h — and **correct 687 → 448 of 1,513 (0.454 → 0.296)**, 144 rows
turned correct and 383 turned wrong. The loss is in the tasks that write a plan: task 1 64 → 7,
task 2 35 → 8, task 4 99 → 14, task 5 39 → 5, task 6 74 → 23, task 8_3 94 → 57 (8_1 96 → 122, 8_2
76 → 97, task 3 and 7 unchanged). It is not the reader: of the 325 plan rows that turned wrong, 296
ended `stop` with a plan extracted, and VAL rejects the plan (4 read by hand — a short, plausible,
wrong plan). On the 1,193 rows the budget run did not cut, 664 → 382; on the 320 it cut, 23 → 66.
The 60-row probe's "17 of the 36 against 18" did not carry over. The two earlier runs differed by
166 and 200 rows, so 383/144 is not the route's variation. Of the 90 rows still cut, none is correct
and 77 are loops (under 30% distinct lines in their last 60). Plan-writing tasks together: Qwen 114
of 907 (was 405), against Deepseek 877, GPT 724, Gemma 463, Gemini 300. **Which configuration is Qwen's is
not decided** — answer-only (0.296, 5.8% cut) or the archived budget-prompt run (0.454 as a lower
bound, 23.5% cut), whose 367 cut rows a forced answer could then fill. The user's call — **made the
same day: the budget-prompt configuration, a cut row called again under a stricter ceiling and then
forced** (`CutRetry`). The answer-only run is archived as `results_archive_answer_only_20261113`.

**Qwen's route speed is not a constant.** Tokens/s over rows of at least 300 tokens: median 13.9 in the
4,096 run (p10 7.8, p90 57), 30.9 in the 8,192 run (p10 16.9, p90 56), hourly medians 16–88. The same
prompt (idx 0) streamed 11 tokens/s while five of our shards ran, and 52 tokens/s twice afterwards
with none. Replies under 60 tokens took a median 1.8 s, which is why shorter benchmarks felt fast. For
scale, medians on the other routes: Gemma on DeepInfra 23, GPT 98, Deepseek 164, Gemini 293. How much
is our own five streams and how much is DeepInfra's load at the hour is **not separated**. The
pilot's shards took 4.3, 7.3, 13.5, 16.0 and 17.5 h, so the full set (10× the rows) is 43–175 h a
shard at 5 shards.

## Showing reasoning

`plan-bench/README.md` is silent: no line asks for or forbids reasoning, and `plan-bench` has no
reasoning mode to switch (chain of thought exists only as `llm_planning_analysis`'s separate
`t1_cot` task, out of scope). Upstream's mode is the shipped prompt, unchanged, so there is nothing
for a runner to resolve at run time. Hidden reasoning is still capped per `model-parameters.md`.

## Traps

- **Upstream's obfuscated parsers are broken.** `text_to_plan_obfuscated` subscripts `dict_keys` and
  reads `data['actions']['action']`; upstream's bare `except` scores every resulting crash as a wrong
  plan. We import it unchanged, so both `obfuscated_deceptive_logistics` slices (task 1 and 2) score
  **0 for every model by construction**, with `parse_error` `TypeError` filled — seen on all five
  models' smoke rows, where GPT, Deepseek and Gemma wrote exactly the ground-truth plan and scored 0.
  Fixing the first line alone would hit a `KeyError` on the next (the yaml has no `'action'` key).
  The by-task tables leave these slices out; the by-slice tables show them. Whether to repair the
  parser or drop the slice is the user's call. `text_to_state_obfuscated` has a second bug
  (`obj.strip.isdigit()`).
- **49 of `blocksworld_3/task_3_plan_verification_with_llm_plans`'s 99 golds are `null`.** In
  `plan-bench/prompts/` the other 50 read "The above plan is invalid…"; on the null ones
  `parse_output` crashes (`AttributeError: 'NoneType' … 'split'`) and the row scores 0 with
  `parse_fail` 1 — the same instances for every model (pilot ids 2, 22, 72 on all four scored).
  Whether null means the LLM plan is valid is **unestablished**: VAL on the plan inside each query
  would settle it. Until the user decides, that task's accuracy is out of 99 with 49 unscorable.
- **A missing VAL scores everything 0 upstream** (`validate_plan` checks for "Plan valid" in empty
  output). `plan_scorer.validate` raises instead.
- **VAL crashes on malformed plans — upstream's Linux binary too.** The first scoring pass of the
  pilot stopped on 42 of 6,252 plans (0.7%) where VAL died with SIGSEGV (empty output) or printed
  `Error in type-checking!`. The shipped Linux `validate`, run on Quest on the same 42 inputs, gave the
  same two outcomes (exit 139 on 21, 255 with the message on 21), so it is not our macOS build. All 42
  plans had a defect of their own: unbalanced parentheses, wrong arity, or an object the problem does
  not have (Qwen's 21 were truncated rows that invented objects `f`–`i`). Upstream scores them wrong
  too. Treated as an invalid plan with `val_crash`, not as a `scorer_error`.
- **Upstream's stored results are not a reference.** Some prompt files were regenerated after them:
  task 3's ground truth differs on 381 of 500 rows. The self-test compares only matching rows.
- **Upstream scores only answered rows**; ours keeps empties in `acc`.
- **An empty plan can be right** (task 6: the event already achieved the goal) — never short-circuit
  it to wrong.
- `utils/__init__.py` reads `OPENAI_API_KEY` at import, and `evaluate_plan` runs Fast Downward on
  every instance; the scorer avoids both.
- The shipped `planner_tools/VAL/validate` is Linux-only; building in place would overwrite it.
- `tarski` 0.7.0 needs Python ≤3.12 (`typing.io`).
- Upstream's `.gitignore` has `*/*.sh`; `!PLAN_*/run_plan.sh` re-includes ours.
- The README leaderboard (zero-shot, `gpt-4o` extraction) is not comparable with these numbers.
