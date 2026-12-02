<!-- size-budget: 10200 -->
<!-- Raised from 6000 on 2026-11-30 for § The 10% sample rerun, which holds what is EmoBench's own
     about it; WP11 of sample10-plan.md trims it once the run is recorded. -->
# EmoBench — benchmark card

Affect management. Upstream `Sahandfer/EmoBench`. No LLM judge — multiple-choice accuracy. Six
providers have results.

## Paths

| | Path |
|---|---|
| Local | `Interpersonal_processes_benchmarks/EmoBench` |
| Quest | `/gpfs/projects/p32983/Interpersonal_processes_benchmarks/EmoBench` — moved from the flat `EmoBench-master/` on 2026-08-23; that old name is stale |

## Layout

```
EmoBench/
├── EMO_{Gemini_Flash2.5,Gemma,Qwen,Deepseek,XAI}/  <provider>_emo_eval.py · run_emobench.sh · results/
├── EMO_Gemini_Flash3.5lite_{Google,OpenRouter}/    two routes to one model, written 2026-08-22
├── EMO_{Qwen,Gemma}_DeepInfra/             the 10% sample's Qwen and Gemma only (below)
├── OpenAI_result/                          the sixth provider, named differently
├── data/EA.jsonl · data/EU.jsonl           the two tasks
├── emo_sample_core.py · sample10.json · test_emo_sample10.py    the 10% sample only
├── src/ · Output template/                 vendored upstream, and the result templates
└── EMO_SCRIPT.md
```

There is no shared core for the full runs — each legacy runner is self-contained, so unlike
NegotiationToM it can be transferred alone. The sample runners are the exception: they import
`emo_sample_core.py` and travel with it.

## Expected counts

**200 scored items per task, 400 total.** Each `data/*.jsonl` holds 400 lines, but **half are
Chinese and every runner filters to `language == "en"`** — a run of 200 per task is complete, not
truncated. Confirmed against the finished 2.5 run: 200 rows in each of `results/EA` and `results/EU`
(verified 2026-08-22). Tasks are `EA` and `EU`.

Counting the file instead of the English subset is the mistake here: it makes a finished run look
half done.

## Output and logs

```
<MODEL>/results/<EA|EU>/<model>_en.csv · <model>_en.jsonl · <model>_en_overall.csv
log.txt · log.err                         (the sbatch scripts write these fixed names)
```

The log filenames are fixed rather than per-shard: a second job in the same folder overwrites the
first one's log.

**Not every `results*` folder is a result.** In `EMO_Gemini_Flash3.5lite_Google/`, `results/EU` is an
incomplete 180-of-200-row run from 2026-08-22 (pulled from Quest 2026-10-05 so it does not live only
there), `results_archive_*` are superseded, and the sweep arms are `results_sw{A–E}`. In
`EMO_GPT_5.6_Luna/`, `results/` is the reported run at the settled `low` (2026-10-12, 400 rows);
`results_default` is the `medium` arm, kept as its own Tempo column, and `results_eLow` /
`results_eNone` are the August EU-only sweep arms. On Quest,
`EMO_Gemini/` is the pre-rename copy of `EMO_Gemini_Flash2.5/`, byte-identical. Which folder a
reported number came from is under the workbooks' `Emo` sheet (`Results/sheet_notes.py`).

## Run order

`sbatch run_emobench.sh` per model folder. The script pins the model on the command line and runs
`--task all --save-every 20` under `--partition=long`, `--time=24:00:00`, 8 GB.

Stability and robustness runs (`run_criteria.sh`, `results_<tag>/`): [criteria-runs.md](../../criteria-runs.md).

## The 10% sample rerun — written 2026-11-30, not submitted

Criteria 1, 2, 3 and 6 for four models on 41 of the 400 English items (`sample10.json`; 10% for
EmoBench, the user, 2026-11-30). GPT's come from its full run. Method:
[sample10-plan.md](../../sample10-plan.md). **Today's settled config (D1 = B), not the one behind
the reported numbers**, so accuracy may drift from the workbook.

| Model | Folder | Runner | Config |
|---|---|---|---|
| Gemini | `EMO_Gemini_Flash3.5lite_OpenRouter`, beside the legacy runner | `gemini35lite_or_emo_sample.py` | effort `minimal`, `max_tokens=2048`, seed 42 (also the reported run's) |
| Qwen | `EMO_Qwen_DeepInfra` (new; `EMO_Qwen` untouched) | `qwen_di_emo_sample.py` | reasoning off, `temperature=0`, `max_tokens=8192`, seed 42, ceiling + CutRetry |
| Gemma | `EMO_Gemma_DeepInfra` (new; `EMO_Gemma` untouched) | `gemma_di_emo_sample.py` | no reasoning parameter, `temperature=0`, `max_tokens=4096`, seed 42 |
| Deepseek | `EMO_Deepseek`, beside the legacy runner | `deepseek_emo_sample.py` | `deepseek-flash`, `temperature=0`, `max_tokens=16384`, seed 42, ceiling + CutRetry |

- **Strata** `EA/<category>` (5 each of 50) and `EU/<coarse_category>` (5, 3, 6, 7). Ids are `qid`,
  which repeats across EA and EU, so the stratum carries the task. `build_sample10.py --check`.
- **One call per item.** An EU item asks both questions in one prompt and gets `answer_q1` and
  `answer_q2` back in one JSON object: 41 items, 41 calls, plus a cut row's CutRetry calls.
- **One prompt, one scorer, one harness: `emo_sample_core.py`.** The prompt is upstream's as every
  legacy runner sends it, checked for all 400 items against each one's own builders. A ceiling is a
  second system message after upstream's. The scorer is the legacy rule: letter `strip().upper()`
  `==` gold, EU needing both. It reproduces every EmoBench number in both workbooks from the stored
  rows of gemini, gpt, qwen, gemma and deepseek (2026-11-30). Every stored answer is one letter or
  empty, so a more lenient matcher would move none.
- **Output:** `results_sample10/<EU|EA>/<slug>_en.{jsonl,csv}`, `_en_overall.csv` (a row per
  stratum, then `Overall` — plain sample accuracy, not the estimate) and
  `<slug>_negotiated_params.json`. A `--limit` run writes `smoke_sample10/`, and nothing writes
  `results/`. Rows carry the per-row fields and billed ledger
  ([evaluation-criteria.md](../../evaluation-criteria.md)), the config, `use_cot` and its README line.
- **Exit codes:** 1, a row failed or (Qwen, Deepseek) is still cut, so resubmit and resume calls
  exactly those, keeping their bill. 2, a forced answer reasoned or filled its cap: read it. 3, Qwen
  or Gemma returned reasoning (`sample10_THINKING_HALT.txt`): archive `results_sample10/`, do not
  resubmit.
- **Test:** `test_emo_sample10.py` — legacy files pinned by md5 and git (git SKIPPED on Quest),
  prompts, each runner's 41-call run against a fake `openai`, the scorer, the harness.
- **Run order:** `run_emo_sample10.sh` per folder, one serial job, absolute paths, `--save-every
  1`, logs `log_sample10.*` appended. **Not on Quest.** `EmoBench/.env` has no `DEEPINFRA_API_KEY`
  locally (the smokes passed it in the environment); Quest's is unchecked.
- **Known limits:** the harness is MMLU's, so its stop windows apply
  ([mmlu.md](../tasks/mmlu.md), Known limits). Deepseek's `reasoning_content` fallback is prose the
  JSON parser seldom reads, so it counts as a parse failure.

## Reasoning: upstream has a flag for it

`--use_cot` (upstream `src/main.py:32`, documented in its README) is a **supported condition, not a
prompt edit**. `src/utils.py::get_response_format` swaps `response.yaml`'s `base` statement for
`cot` and prepends a `"reasoning"` key to the JSON conditions, so the model returns its reasoning as
data. Upstream also raises its own output cap from 50 to 2048 tokens for that branch.

**It is off by default upstream, and the five finished providers ran without it** — a CoT run and a
non-CoT run are different conditions and do not share a results table. The author did not merely
stay silent: the default `base` statement says *"Do not provide any additional information or
explanations"*.

The flash-lite runners **do not hardcode that answer**. They call `reasoning_visibility.resolve()`
(in this benchmark folder), which reads `README.md:79` — *"`--use_cot`: enables chain-of-thought
reasoning. Defaults to `False`."* — and returns both the value and the line, which is written onto
every row as `use_cot_source`. `--use-cot` / `--no-use-cot` override it and are recorded as the
source instead. With the flag unset, the prompt is byte-identical to the 2.5 runner's for EA and EU,
checked rather than assumed.

Two things this changes for a runner:

- **Hidden thinking and visible reasoning are separate.** A thinking cap at the API bounds the
  invisible half; CoT makes the model write the visible half. Capping one does not suppress the
  other, so record both.
- **CoT makes the JSON fragile.** The reasoning lands inside a string field, and a model that emits
  a raw newline there breaks `json.loads`. Verified: quotes survive, unescaped newlines do not. Those
  rows must be counted as parse failures rather than scored zero.

## Its own traps

- **The reported Deepseek column holds two configurations** (found 2026-12-01, from the rows and git).
  Its EU rows are the uncapped rerun of 2026-05-26 (`4e199cda`); its EA rows are the first run at
  `max_tokens=256` (`d6c08aad`), byte-identical to that commit and kept when the rerun resumed (each
  EA shard logged "50 done, 0 remaining"). The cap left 34 EA replies empty and 3 cut: 37 of 200
  scored wrong, so EA 0.65 is 130 / 200, and 0.80 over the 163 answered. Not rerun; stated under the
  workbook's `Emo` sheet. Gemma's column ran at `temperature=0.6`, no seed, no output cap.
- **`EMO_SCRIPT.md` is not about EmoBench.** Despite living in this folder, it is a repo-wide script
  analysis — its first sections cover BBH and DocVQA. It also points at `../CLAUDE.md`, a path that
  does not exist. Read it for the client/retry comparison table, not as EmoBench documentation — and **not for its BBH section, which was marked superseded on 2026-08-29** when every filename in it stopped existing. bbh's live record is `../tasks/bbh-parameters.md`.
- **The model name is passed on the command line, not read from the script name.** `run_emobench.sh`
  in `EMO_Gemma/` carries `--model google/gemma-4-31B-it`; changing the folder does not change the
  model, and a copied folder that keeps the old `--model` silently evaluates the wrong one.
