# NegotiationToM — benchmark card

<!-- size-budget: 14000 -->
<!-- One job — the operational card. Over the 5 KB nudge since 2026-10-05, when the results table
     arrived: eight runs in two generations plus a Gemma caveat that changes how one cell is read.
     Raised to 14000 on 2026-11-30 for the 5% sample rerun's section; it moves to its record and
     shrinks once that run is recorded (sample10-plan.md § WP11). -->

Conflict management, under interpersonal processes. Upstream `HKUST-KnowComp/NegotiationToM`. No LLM
judge — scored by exact match and micro/macro F1. Six providers have results. This is the benchmark
the generic references were originally written around, so anything here that reads like a universal
truth is not one.

## Paths

| | Path |
|---|---|
| Local | `Interpersonal_processes_benchmarks/NegotiationToM` |
| Quest | `/gpfs/projects/p32983/Interpersonal_processes_benchmarks/NegotiationToM` |

**Quest was moved to match local on 2026-08-23**; before that it was flat at
`/gpfs/projects/p32983/NegotiationToM`. Anything still naming the old path is stale — that mismatch
is what blinded the pre-submit gate, whose contract is in [../quest-cluster.md](../../quest-cluster.md).

## Layout

```
NegotiationToM/
├── NEG_{GPT,Gemini,XAI,Qwen,Gemma,Deepseek}/
│   ├── <provider>_neg_eval.py     thin runner: supplies only its own call_api
│   ├── run_negotiation.sh         sbatch, full run
│   ├── run_pilot.sh               sbatch, 10% of the data
│   └── results/
├── NEG_{Qwen,Gemma}_DeepInfra/    the DeepInfra route; Gemma's also holds the 2026-08 speed comparison
├── neg_eval_core.py               the shared core every runner imports
├── preflight.py                   the one sanctioned route to a provider API
├── merge_neg_results.py
├── criteria_subsample.json · sample5.json · build_sample5.py · test_neg_sample5.py
└── NegotiationToM.json            the data
```

**Sync the core and the runners together, or not at all.** A runner transferred without
`neg_eval_core.py` dies at import; a core transferred without the runners breaks whichever one used a
signature that changed. Check the whole set, not the file you edited: on 2026-07-29 a check found 6
of 32 files stale when only Qwen was suspected.

The concrete sync check for this benchmark — the generic principle and its two silent failure modes
are in [../quest-cluster.md](../../quest-cluster.md):

```bash
cd Interpersonal_processes_benchmarks/NegotiationToM
setopt null_glob
FILES=(*.py NEG_*/*.py NEG_*/*.sh); FILES=(${(u)FILES})
md5 -r "${FILES[@]}" | awk '{print $2, $1}' | sort -k1,1 > /tmp/l.md5
ssh quest "cd /gpfs/projects/p32983/Interpersonal_processes_benchmarks/NegotiationToM && md5sum ${FILES[*]}" \
  | awk 'NF==2{print $2, $1}' | sort -k1,1 > /tmp/q.md5
join -j1 -o 0,1.2,2.2 /tmp/l.md5 /tmp/q.md5 | awk '$2!=$3{print "DIFFER  " $1}'
join -v1 -j1 /tmp/l.md5 /tmp/q.md5      | awk '{print "MISSING ON QUEST  " $1}'
```

## Expected counts

A full run is **14,138 rows**: desire 4,760 + belief 4,760 + intention **4,618**.

- **intention at 4,760 means a known bug has returned** — odd-length dialogues annotate one target
  utterance, not two.
- `scored_rows` is **4,604** for desire and belief: 156 rows per task are excluded because their gold
  is the sentinel `"None"`, which marks an unannotated sample rather than "wants nothing".
- `All_EM` at 0.04–0.09 is **expected**, not a defect: it ANDs all of a dialogue's rows (usually 6), and
  intention gets no partial credit there even though its F1 does.
- **`All_EM` is a separate metric, not this benchmark's total.** It is not the mean of the four columns
  above it, and upstream defines no overall score. Report it beside them; never use it as the
  benchmark's result when averaging or ranking models across benchmarks. The user's rule, 2026-11-06.
  The sheet's highlighted `Overall Score` row is ours: [results-db.md](../../results-db.md), last section.

These are NegotiationToM's counts only. The workflows read each benchmark's counts from its own
page; never pass these for another one.

## Results — all five selected models recorded, last 2026-11-06

Recomputed from the per-shard `.jsonl` and equal to every `NEG_*/results/<slug>_negotiation_overall.csv`.
Every run: 14,138 rows, **0 empty responses**, 0 duplicate uids.

| Slot | Folder · model | Desire | Belief | Micro F1 | Macro F1 | All_EM | In `Final_result` |
|---|---|---|---|---|---|---|---|
| OpenAI | `NEG_GPT_5.6_Luna` · `gpt-5.6-luna`, effort low | **0.6520** | **0.6405** | 0.5215 | 0.5012 | 0.0765 | yes |
| Gemini | `NEG_Gemini_Flash3.5lite_OpenRouter` · `gemini-3.5-flash-lite`, effort minimal | 0.6366 | 0.5973 | 0.5195 | 0.4744 | **0.0853** | yes |
| Deepseek | `NEG_Deepseek` · `deepseek-reasoner` | 0.6234 | 0.6197 | 0.4980 | 0.4742 | 0.0534 | yes |
| Gemma | `NEG_Gemma` · `gemma-4-31B-it`, reasoning off | 0.6494 | 0.5007 | 0.5345 | 0.5064 | 0.0773 | yes — belief caveat |
| Qwen | `NEG_Qwen` · `Qwen3.5-9B`, reasoning off | 0.5888 | 0.5374 | 0.4860 | 0.3992 | 0.0408 | yes |
| XAI | `NEG_XAI` · `grok-3-mini` | 0.5393 | 0.5510 | **0.5382** | **0.5366** | 0.0702 | no — XAI out since 2026-10-05 |
| — | `NEG_Gemini` · `gemini-2.5-flash` | 0.5315 | 0.5593 | 0.5369 | 0.5133 | 0.0647 | no — superseded |
| — | `NEG_GPT` · `gpt-4o-mini` | 0.5046 | 0.4522 | 0.4194 | 0.3376 | 0.0034 | no — superseded |

`gpt-5.6-luna` ran 2026-10-12 (job 9644711; 0 empty, 0 truncated, one negotiated config on every
shard) and is recorded. `gemini-3.5-flash-lite` ran as job 9682468 (finished 2026-10-13; 0 empty,
0 truncated, one negotiated config on every shard) and was recorded when the user confirmed it on
2026-11-06. Three of its rows stayed unparseable after 3 attempts and 8 intention rows have an empty
label list; all are scored wrong.

**Gemma's belief is a thinking-off number.** Paired on 463 uids against an archived reasoning-on
pilot, belief was 0.6177 on and 0.4903 off (McNemar p=1.2e-08). Off is Gemma's settled config on
every sheet, so the user reported it as is on 2026-10-05; the caveat is in the notes under its sheet
and in `ISSUES.md`. Qwen is off too and has not been measured for the same effect.

Per-metric cells and their sources live in the two workbooks' `NegotiationToM` sheets.

## Output, logs and markers

```
results/pilot/<task>/*.jsonl                pilot
results/<task>/<model>_shard{N}of{M}.jsonl  full run — the shard tag is mandatory
results_sample5/<task>/<model>.jsonl        the 5% sample rerun, beside results/ (smoke: smoke_sample5/)
log_pilot.txt · log_shard%a.txt · log_sample5.txt · .err
NEG_*/*_HALT.txt                            check these before grepping any log; a criteria
                                            run's are prefixed with its tag (rep1_BILLING_HALT.txt)
```

Tasks are `desire`, `belief`, `intention`.

## Run order

`preflight.py` → `sbatch run_pilot.sh` → review the pilot → `sbatch run_negotiation.sh` →
`bash run_merge.sh` if sharded.
Then, for stability and robustness, `sbatch run_criteria.sh` in the same folder once the full run has
finished — `--subsample criteria_subsample.json`, outputs in `results/<tag>/`: [criteria-runs.md](../../criteria-runs.md).

## The 5% sample rerun — written 2026-11-30, not submitted

Criteria 1, 2, 3 and 6 for Qwen, Gemma and Deepseek (GPT and Gemini have them from their full runs).
`sample5.json`: the first 119 of the seed-42 order, so a prefix of `criteria_subsample.json`;
238 desire + 238 belief + 233 intention = **709 rows**, 232 / 232 / 233 scored. `build_sample5.py
--check` proves the file, the order and the counts. Method and decisions:
[sample10-plan.md](../../sample10-plan.md). **It runs today's settled config (D1 = B), not the
reported runs'.**

| Model | Folder · runner | Config |
|---|---|---|
| Qwen | `NEG_Qwen_DeepInfra` (new; `NEG_Qwen` untouched) · `qwen_di_neg_sample.py` | DeepInfra, `reasoning: {enabled: false}`, `max_tokens=8192`, prompt ceiling, `CutRetry` |
| Gemma | `NEG_Gemma_DeepInfra` · `gemma_di_neg_sample.py` | DeepInfra, no reasoning parameter, `max_tokens=4096` |
| Deepseek | `NEG_Deepseek`, beside the legacy runner · `deepseek_neg_sample.py` | `deepseek-flash`, `max_tokens=16384`, prompt ceiling, `CutRetry` (forced answer: thinking disabled) |

All three: `temperature=0`, `seed=42` (negotiated, required as asked), SDK retries off, five
attempts in the core's `sample_call`. Ceiling texts are the bbh and MMLU sample runners', verbatim.

- **`--tag sample5` runs `sample5.json` only, into `results_sample5/`**, never `results/`;
  `smoke-sample5` takes a subset of it, into `smoke_sample5/`. The runners refuse every other
  invocation, and the legacy runners refuse these tags. A missing provider key stops a runner
  before any client exists. `run_config.json` holds the runner's config too, so a resume under
  other parameters or ceiling texts is refused. Markers are `sample5_*_HALT.txt`.
- **Row fields**: the six of evaluation-criteria.md plus `failed`, `ts`, `seed`, `served_model`,
  `cut_retry_runner`, `reasoning_chars`, `think_tag_calls`, `attempts_without_usage`,
  `billed_estimated_cost`, `reasoning_fallback_calls`, `halted`, `cut_retry` / `forced_answer`
  with `first_*` / `retry_*` / `forced_*`, and `prior_*`. **Unlike bbh's, this core's token fields
  are already billed sums** (every request that returned usage, CutRetry stages included), and
  `n_attempts` counts every HTTP request.
- **Exit codes**: bbh's 0 / 1 / 2 / 3, from `sample_audit` and the halts.
  - **1**: a failed row (no response), or for Qwen and Deepseek an unfinished one (ended `length`
    with no forced answer). Resubmit: resume calls exactly those again. Until a new row replaces
    one, it stays in every save, and `prior_*` carries what the earlier runs spent. Also exit 1: a
    BILLING, QUOTA or FAILURE halt, and a refusal at start (another config, rows without
    `run_config.json`, the wrong subsample).
  - **2**: a forced answer that filled its cap or reasoned again. Read those rows.
  - **3**: Qwen or Gemma came back thinking. Do not resubmit.
  - **A Gemma row cut at `max_tokens` is done**, as in bbh: there is no CutRetry to give it, so it
    keeps `finish_reason` `length`, counts in the audit's `length` column, and is never re-billed.
    `sample_row_done(row)` reads the row's `cut_retry_runner` to tell the two apart.
  - Where this differs from bbh: SIGTERM exits 143, and argparse's own usage errors exit 2.
- **The row in flight at a halt or SIGTERM is written failed**, with every call it paid for and
  `halted` naming the stop (`BILLING`, `THINKING`, `SystemExit: 143`). Saves are atomic. A request
  still open when SIGTERM lands is not counted in `n_attempts` (bbh counts it); it returned no
  usage, so the tokens are unaffected.
- **A thinking reply halts with exit 3** (`sample5_THINKING_HALT.txt`). A new run never clears that
  marker. It refuses to start, exit 3, while the marker exists or a stored row shows thinking.
  Archive the folder and ask before deleting the marker.
- **Known limit, not fixed:** a watchdog timeout inside a CutRetry stage restarts the row from its
  first stage, so that row bills its first cut twice.
- **Without the sample tag nothing changed**: `test_neg_sample5.py` Part A runs the core at
  `6d050464` and this one side by side — six invocations, row fields on and off, a resume — and
  their files are byte-identical. Part A needs git, so on Quest it prints SKIPPED. Parts B and C
  cover the sample path and the review's fixes. The one change every run sees is that DeepInfra's
  402 ("positive balance") now halts as billing.
- **Smoke, 2026-11-30**, three times (before and after each review round), dialogue `566-5`, 5 rows
  a model. Every row was answered and parsed, none cut. Per row: Qwen 0.3–1.9 s and 11–15 output
  tokens; Gemma 0.35–2.2 s and 11–16; Deepseek 1.9–24 s and 166–2,594 (reasoning 149–2,579). With
  seed 42, Deepseek's answers repeated but its token counts did not.
- **Run order**: the user verifies. Then one transfer: the core, the three runners, the three
  `run_neg_sample5.sh`, `sample5.json`, `build_sample5.py` and the test, with `md5sum` on both
  sides. Then `sbatch run_neg_sample5.sh` per model, from anywhere. **Not on Quest.** The local
  `.env` here has no `DEEPSEEK_API_KEY`; Quest's has not been checked for it or for `DEEPINFRA_API_KEY`.

## Its own traps

- **Verify from the `.jsonl`, not the `.csv`.** Reasoning models emit newlines inside `raw_response`,
  so `cut -d, -f1` on the CSV mis-parses and can report *more* unique uids than rows. That false
  alarm looked model-specific and nearly triggered a needless re-run.
- **A finished job proves nothing about usable data.** Grok's five shards all exited `COMPLETED 0:0`
  with a perfect 14,138 rows while belief and intention were 100% empty — its credits had run out.
  Report the non-empty `raw_response` rate and the null-`pred` count, not row counts.
- **Qwen needs `reasoning={"enabled": False}`.** A pilot burned 3h10m for 315 rows and 105 empty
  responses because that fix never left the laptop.

## Where the rest lives

`negotiation.md` (current results, the silent-failure catalogue, reasoning-token cost) ·
`DATA_NOTES.md` (cutoff tiling, the sentinel, expected counts) · `ISSUES.md` (what broke, what was
rejected, what shipped, the false alarms) · `Negotiation_script.md` (what each task *means*; its file
listings go stale — verify them against the tree).
