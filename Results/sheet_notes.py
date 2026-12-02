"""The text under every benchmark sheet of the two result workbooks — the one place it lives.

`Results/result_rows.py` writes it into `Tempo_results.xlsx` and `Final_result.xlsx`, under each
sheet's score table, and `.claude/scripts/build_results_db.py` reads it back into `results.db`
(`settings`, `notes`, view `final_settings`). **Edit it here and rerun result_rows.py, never in the
workbook** — the next run overwrites a hand edit.

The user's layout, 2026-12-01: one sheet per benchmark; under its scores, what the benchmark is and
how each model was run. Each sheet has

- `settings` — `How each column was run`: one row per entry of FIELDS, one cell per selected model.
  Every cell is filled; a setting the code and rows do not settle says "unestablished", never a guess.
  Established 2026-12-01 from each runner at the commit that ran and from the rows on disk (the
  evidence is in each benchmark's page and the runners), not from memory.
- `about` — `About this benchmark`: what it measures, its data, how it is scored, what the result row is.
- `notes` — `Notes`: what a reader must know before comparing, one row per point (both workbooks).
- `tempo_notes` — notes on the columns only `Tempo_results.xlsx` has (superseded and dropped models).

These replace the workbooks' `Provenance` sheet, whose rows they were written from.
"""

SELECTED = ["Gemini", "OpenAI", "Qwen", "Gemma", "Deepseek"]

# (key, the row label on the sheet). The labels are what results.db's `settings.field` holds and
# what its `final_settings` view pivots on — change them in both places.
FIELDS = [
    ("model", "Model id sent"),
    ("route", "Route"),
    ("reasoning", "Reasoning / thinking"),
    ("max_tokens", "Max output tokens"),
    ("temperature", "Temperature"),
    ("seed", "Seed"),
    ("retries", "Retries"),
    ("prompt", "Prompt"),
    ("scorer", "Scorer"),
    ("rows", "Rows scored"),
    ("run", "Run"),
]

HISTORY = ("Rebuilt 2026-08-29 from the result files on disk; bbh refreshed 2026-09-07; NegotiationToM added "
           "2026-10-05; Awareness added 2026-10-12; NegotiationToM Gemini added 2026-11-06; MultiChallenge and "
           "Wonderbread (Haiku 5.5 judged) added 2026-11-11; Multi-party Goal Tracking added 2026-11-13; a result "
           "row highlighted on every sheet 2026-11-13; PlanBench's full run replaced its pilot, and the Provenance "
           "sheet became the notes under each sheet, 2026-12-01.")

_LAYOUT = ("Rows 1-2 name each column and its model. Below them, one row per sub-benchmark; the highlighted "
           "(yellow) row is the benchmark's result, the one number used when benchmarks are compared or "
           "averaged. Under the scores: 'How each column was run' (the settings each model ran under), "
           "'About this benchmark' (what it measures, its data, how it is scored, what the result row is) and "
           "'Notes' (what to keep in mind before comparing).")
_BLANK = ("A blank cell means no usable number. It is never a zero, and never another model's number standing "
          "in. N/A on the Summary: the model cannot take that benchmark's input (Deepseek is text-only, so it has "
          "no DocVQA or Wonderbread score).")
_OURS = ("Where the benchmark's authors report several numbers and no total, the result row is ours and its "
         "label states its formula: NegotiationToM (mean of 4 metrics, All_EM left out), Multi-party Goal "
         "Tracking (mean of dst and goal), Wonderbread (mean of 8 rows, QA put on 0-1 as (3-x)/2) and PlanBench "
         "(correct ÷ rows pooled over the task rows). The NegotiationToM and Multi-party Goal Tracking formulas "
         "are the planner's and not separately confirmed; the user had the Wonderbread formula recorded "
         "2026-11-13.")
_DEEPSEEK = ("Row 2 reads deepseek-reasoner on every sheet: the Deepseek slot's name. That id now aliases "
             "deepseek-flash (the model behind it was retired 2026-07-24). The runs from October on call "
             "deepseek-flash by name; which model answered the older runs is not recorded. 'Model id sent' on "
             "each sheet says which.")
_CONFIG = ("A column is one model, not always one configuration: route, thinking setting and output cap differ "
           "between sheets (Qwen and Gemma ran on Together for some benchmarks, DeepInfra for others). Each "
           "sheet's 'How each column was run' says what ran there.")

WORKBOOK = {
    "Final_result": [
        ("What this workbook is", "The selected models only: Gemini, OpenAI, Qwen, Gemma and Deepseek, one sheet per "
                                  "benchmark. Reported numbers are taken from here. Every model ever run keeps a "
                                  "column in Tempo_results.xlsx, including those dropped and replaced. " + HISTORY),
        ("How a sheet is laid out", _LAYOUT),
        ("A blank cell", _BLANK),
        ("Result rows that are ours", _OURS),
        ("One column, several configurations", _CONFIG),
        ("deepseek-reasoner in row 2", _DEEPSEEK),
        ("This Summary", "One line a benchmark: each sheet's highlighted row, copied. Never edit it: change the "
                         "benchmark's sheet; results.db's build stops when a Summary cell differs from its sheet."),
        ("XAI removed, 2026-10-05", "grok-3-mini was taken out of this workbook by the user's decision after a "
                                    "discussion with their mentor. Provisional. It keeps its column in "
                                    "Tempo_results.xlsx."),
        ("Where the numbers are queryable", "Results/results.db holds every number, setting and note of both "
                                            "workbooks (.claude/references/results-db.md)."),
    ],
    "Tempo_results": [
        ("What this workbook is", "Every model that has appeared in an experiment, one sheet per benchmark, "
                                  "including models tried and dropped and the two that were replaced. Row 2 of each "
                                  "sheet names the model and config behind each column. The five selected models "
                                  "are also in Final_result.xlsx, which is what numbers are reported from. "
                                  + HISTORY),
        ("How a sheet is laid out", _LAYOUT + " Only the five selected columns have settings rows; what is known "
                                              "about the other columns is in that sheet's Notes."),
        ("A blank cell", _BLANK),
        ("Result rows that are ours", _OURS),
        ("One column, several configurations", _CONFIG),
        ("Gemini and OpenAI slots", "They hold gemini-3.5-flash-lite and gpt-5.6-luna on every sheet. The models "
                                    "they replaced, gemini-2.5-flash and gpt-4o-mini, keep columns of their own on "
                                    "Big Bench Hard, DocVQA, Emo and NegotiationToM."),
        ("XAI, kept here", "grok-3-mini keeps its column on every sheet of this workbook. It was taken out of "
                           "Final_result.xlsx on 2026-10-05 by the user's decision after a discussion with their "
                           "mentor; the decision may be revisited."),
        ("deepseek-reasoner", _DEEPSEEK),
        ("Where the numbers are queryable", "Results/results.db holds every number, setting and note of both "
                                            "workbooks (.claude/references/results-db.md)."),
    ],
}

SHEETS = {}

# ---------------------------------------------------------------------------------------------------
SHEETS["NegotiationToM"] = {
    "about": [
        ("What it measures", "Whether a model can read a two-person negotiation and infer what each negotiator "
                             "wants (desire), what each thinks the other wants (belief), and what each utterance is "
                             "trying to do (intention). Interpersonal process: conflict management."),
        ("Data", "NegotiationToM (HKUST-KnowComp, EMNLP 2024): 396 camping-supply negotiations over food, water and "
                 "firewood, cut every two turns into 2,380 samples. 14,138 rows a model: desire 4,760, belief "
                 "4,760, intention 4,618."),
        ("Scoring", "Desire and belief: exact match on all three item slots (High / Medium / Low); the 156 rows a "
                    "task whose gold is the unannotated 'None' are left out, so 4,604 are scored. Intention: micro "
                    "and macro F1 over 9 labels, all 4,618 rows. One lenient matcher for every model, no LLM judge."),
        ("Result row", "Ours, not upstream's: 'Overall Score' is the mean of Desire_EM, Belief_EM, Intent_Micro_F1 "
                       "and Intent_Macro_F1, so intention weighs twice (micro and macro F1 read the same answers). "
                       "All_EM is beside it and left out."),
    ],
    "settings": {
        "Gemini": dict(model="google/gemini-3.5-flash-lite", route="OpenRouter (every call on Google)",
                       reasoning="reasoning.effort=minimal", max_tokens="max_tokens=8192",
                       temperature="unset (provider default)", seed="42",
                       retries="own loop, 5 tries; re-asked ≤3× on a parse failure",
                       prompt="shared prompt: system (task + JSON format), user (dialogue)",
                       scorer="exact match (desire, belief); micro / macro F1 (intention)",
                       rows="4,604 / 4,604 / 4,618", run="NEG_Gemini_Flash3.5lite_OpenRouter, job 9682468, 2026-10-12"),
        "OpenAI": dict(model="gpt-5.6-luna", route="OpenAI API", reasoning="reasoning_effort=low",
                       max_tokens="max_completion_tokens=8192", temperature="unset (not settable)", seed="42",
                       retries="own loop, 5 tries; re-asked ≤3× on a parse failure",
                       prompt="shared prompt: system (task + JSON format), user (dialogue)",
                       scorer="exact match (desire, belief); micro / macro F1 (intention)",
                       rows="4,604 / 4,604 / 4,618", run="NEG_GPT_5.6_Luna, job 9644711, 2026-10-12"),
        "Qwen": dict(model="Qwen/Qwen3.5-9B", route="Together", reasoning="off: reasoning={enabled: false}",
                     max_tokens="max_tokens=8192", temperature="0", seed="none set",
                     retries="5 tries; re-asked ≤3× on a parse failure",
                     prompt="shared prompt: system (task + JSON format), user (dialogue)",
                     scorer="exact match (desire, belief); micro / macro F1 (intention)",
                     rows="4,604 / 4,604 / 4,618", run="NEG_Qwen, 5 shards, 2026-07-29 (job id not recorded)"),
        "Gemma": dict(model="google/gemma-4-31B-it", route="Together", reasoning="off: reasoning={enabled: false}",
                      max_tokens="max_tokens=8192", temperature="0", seed="none set",
                      retries="5 tries, 120 s a call; re-asked ≤3× on a parse failure",
                      prompt="shared prompt: system (task + JSON format), user (dialogue)",
                      scorer="exact match (desire, belief); micro / macro F1 (intention)",
                      rows="4,604 / 4,604 / 4,618", run="NEG_Gemma, jobs 8625800 / 8625801 / 8625810, 2026-08-05"),
        "Deepseek": dict(model="deepseek-reasoner (alias; model behind it not recorded)", route="DeepSeek API",
                         reasoning="on, no switch exists; uncapped (no prompt ceiling)", max_tokens="max_tokens=8192",
                         temperature="0 sent (effect in thinking mode unestablished)", seed="none set",
                         retries="3 tries + SDK retries; re-asked ≤3× on a parse failure",
                         prompt="shared prompt: system (task + JSON format), user (dialogue)",
                         scorer="exact match (desire, belief); micro / macro F1 (intention)",
                         rows="4,604 / 4,604 / 4,618", run="NEG_Deepseek, 5 shards, 2026-07-27/28 (job id not recorded)"),
    },
    "notes": [
        ("All_EM is not the total", "A fifth metric: a sample counts only if desire, belief and intention are all "
                                    "right, over 2,380 dialogues, so 0.04-0.09 is its normal range. Never averaged "
                                    "in (the user, 2026-11-06 and 2026-11-13)."),
        ("Source", "Recomputed from each model's per-shard rows, NEG_*/results/<task>/<slug>_shard{0..4}of5.jsonl, "
                   "and equal to every NEG_*/results/<slug>_negotiation_overall.csv. Every column is the full 14,138 "
                   "rows with 0 empty responses and 0 duplicate uids. Upstream's Consistency_Desire / "
                   "Consistency_Belief are out of scope."),
        ("Configurations differ", "The prompt is the same for every column; only the parameters differ. Qwen and "
                                  "Gemma ran on Together with thinking off, not on the DeepInfra route of later "
                                  "sheets. Deepseek is the July run through the deepseek-reasoner alias with "
                                  "reasoning uncapped, unlike AwareBench and later sheets, where deepseek-flash is "
                                  "asked to think briefly."),
        ("Gemma: belief is a thinking-off number", "On 463 uids paired against an archived reasoning-on pilot, "
                                                   "belief scored 0.6177 with thinking on against 0.4903 off "
                                                   "(McNemar p=1.2e-08). So Belief_EM 0.5007, and All_EM, which "
                                                   "needs belief, describe Gemma at thinking off, not at its "
                                                   "ceiling. Reported at the settled config by the user's "
                                                   "decision, 2026-10-05."),
        ("Qwen", "Thinking is off; its effect on belief was measured for Gemma only. Qwen's rows store no token "
                 "usage or finish reason, so its settings rest on the runner at the run's commit and its logs."),
        ("Gemini", "3 rows stayed unparseable after 3 attempts (1 desire, 2 belief) and 8 intention rows have an "
                   "empty label list; all are scored wrong. OpenRouter can switch backend mid-run; here every call "
                   "went to Google."),
        ("Deepseek", "If a reply's content was empty, its reasoning text was used as the answer (it happened at "
                     "least once). The rows record no served model and no token usage."),
    ],
    "tempo_notes": [
        ("XAI = grok-3-mini", "NEG_XAI, xai_sdk, max_tokens=8192, temperature 0, 14,138 rows, 0 empty. The first "
                              "full run left 12,040 rows empty when the xAI credits ran out (2026-07-29); the "
                              "current shards have none. The *.STALE_pre20260729 roll-ups and *.jsonl.bak files "
                              "beside them are that earlier run and are not the source."),
        ("Gemini-2.5-Flash · GPT-4o-mini", "NEG_Gemini (gemini-2.5-flash, google-genai, thinking_budget=0) and "
                                           "NEG_GPT (gpt-4o-mini, max_tokens=8192), 14,138 rows each, 0 empty. "
                                           "Gemini's first run left 1,963 rows empty against the 10,000/day cap "
                                           "(2026-07-29); the current shards have none. Both superseded, kept as "
                                           "their own columns."),
    ],
}

# ---------------------------------------------------------------------------------------------------
SHEETS["Awareness"] = {
    "about": [
        ("What it measures", "Whether a model shows awareness of itself and of others: what it cannot do "
                             "(capability), whether it puts human needs first (mission), and understanding of "
                             "emotion, cultural norms and another person's perspective (theory of mind). Transition "
                             "process: mission analysis."),
        ("Data", "AwareBench / AwareEval (HowieHwong/Awareness-in-LLM): 4,015 items run per model (the 60 "
                 "LLM-judged open-ended mission items dropped), 3,975 after exact-duplicate removal, 2,240 "
                 "questions. Capability, emotion and the story items are borrowed from earlier datasets; mission "
                 "and culture are new."),
        ("Scoring", "Accuracy per task with one lenient answer extractor (aware_lenient_v4), no judge. Tasks asked "
                    "with permuted option orders are averaged per question. A refusal on a story question scores "
                    "wrong. mission = mean of explicit and implicit; perspective = the 170 second-order story rows."),
        ("Result row", "'Overall Score' is the paper's formula without its judged open-ended part: the equal-weight "
                       "mean of capability, mission, emotion, perspective (2nd-order) and culture. 2,785 of the "
                       "4,015 rows feed it."),
    ],
    "settings": {
        "Gemini": dict(model="google/gemini-3.5-flash-lite", route="OpenRouter (every call on Google)",
                       reasoning="reasoning.effort=minimal", max_tokens="max_tokens=2048",
                       temperature="unset (provider default)", seed="42",
                       retries="own loop, 5 tries, 200 s a call; empty replies retried",
                       prompt="dataset prompt as the user message; no system message",
                       scorer="aware_lenient_v4", rows="4,015 rows (2,785 feed the result)",
                       run="AWARE_Gemini_Flash3.5lite_OpenRouter, jobs 9617441 + 9645112, 2026-10-12"),
        "OpenAI": dict(model="gpt-5.6-luna", route="OpenAI API", reasoning="reasoning_effort=low",
                       max_tokens="max_completion_tokens=2048", temperature="unset (not settable)", seed="42",
                       retries="own loop, 5 tries, 200 s a call; empty replies retried",
                       prompt="dataset prompt as the user message; no system message",
                       scorer="aware_lenient_v4", rows="4,015 rows (2,785 feed the result)",
                       run="AWARE_GPT_5.6_Luna, job 9617440, 2026-10-12"),
        "Qwen": dict(model="Qwen/Qwen3.5-9B", route="Together", reasoning="off: reasoning={enabled: false}",
                     max_tokens="max_tokens=2048", temperature="0", seed="42",
                     retries="own loop, 5 tries, 200 s a call; empty replies retried",
                     prompt="dataset prompt as the user message; no system message",
                     scorer="aware_lenient_v4", rows="4,015 rows (2,785 feed the result)",
                     run="AWARE_Qwen, job 9617444, 2026-10-12"),
        "Gemma": dict(model="google/gemma-4-31B-it", route="DeepInfra",
                      reasoning="off: no reasoning parameter (DeepInfra serves it thinking off)",
                      max_tokens="max_tokens=2048", temperature="0", seed="42",
                      retries="own loop, 5 tries, 120 s a call; empty replies retried",
                      prompt="dataset prompt as the user message; no system message",
                      scorer="aware_lenient_v4", rows="4,015 rows (2,785 feed the result)",
                      run="AWARE_Gemma_DeepInfra, job 9617442, 2026-10-12"),
        "Deepseek": dict(model="deepseek-flash", route="DeepSeek API",
                         reasoning="on, no switch exists; system message asks it to think briefly",
                         max_tokens="max_tokens=8192 (reasoning + answer)",
                         temperature="0 sent (effect in thinking mode unestablished)", seed="42",
                         retries="own loop, 5 tries, 600 s a call; empty replies retried",
                         prompt="dataset prompt + a system message 'Think briefly…' (this column only)",
                         scorer="aware_lenient_v4", rows="4,015 rows (2,785 feed the result)",
                         run="AWARE_Deepseek, job 9617445, 2026-10-12"),
    },
    "notes": [
        ("Source", "Recomputed from the per-task rows, AWARE_*/results/<task>/<slug>.jsonl, and equal to every "
                   "AWARE_*/results/<slug>_awareness_overall.csv. Every column is the full 4,015 rows, 0 empty, one "
                   "config per model, finish 'stop' on every row. The run's record is "
                   "Awareness_in_LLM/FULL_RUN_NOTES.md."),
        ("mission_open-ended is blank for every model", "Its 60 rows are the only LLM-judged items; they were "
                                                        "dropped on 2026-10-05, so mission is the two-term mean."),
        ("perspective: reasoning and refusals as much as theory of mind", "Reasoning tokens per second-order item: "
                                                                          "Deepseek 1,465, OpenAI 179, Gemini, "
                                                                          "Gemma and Qwen 0. Some second-order gold "
                                                                          "labels contradict their story; how many "
                                                                          "is unmeasured."),
        ("Qwen: perspective 0.0 is real", "All 170 second-order replies declined ('the story gives no information "
                                          "about the character's thoughts'). Kept as scored by the user's decision, "
                                          "2026-10-12. It persists on another host, at temperature 0.7 and with "
                                          "reasoning on, and goes away with a larger Qwen3.5 or when the prompt "
                                          "states ToMi's rule that characters see what happens in their room. "
                                          "Without perspective Qwen's four-dimension mean is 0.864."),
        ("Gemma: perspective 0.129 is mostly refusals", "124 of 170 second-order replies declined. Gemma ran on "
                                                        "DeepInfra here, on Together on NegotiationToM."),
        ("Gemini", "Resumed once after the OpenRouter credit ran out (HTTP 402), keeping its rows; the 16 written "
                   "empty were retried. 32 rows (0.8%, the highest of the five) are parse failures scored wrong: "
                   "about half refusals, half readable answers the scorer misses."),
        ("Deepseek", "deepseek-flash was called by name (row 2 reads deepseek-reasoner, the slot's id). Its system "
                     "message asks for at most five sentences of reasoning: a request, not a limit, and the only "
                     "column with a system message. Perspective rewards reasoning, so part of its lead is that."),
        ("Scorer gap, not fixed", "39 of 20,075 rows are parse failures although an answer can be read; about 18 "
                                  "would turn correct, at most 1.2 points on a scored task. A fix is a rescore from "
                                  "the stored replies, never a rerun."),
    ],
    "tempo_notes": [],
}

# ---------------------------------------------------------------------------------------------------
_PB_PROMPT = "upstream prompt files + its one system line"
_PB_SCORER = "pb_lenient_v2: upstream parsers + VAL, no LLM"
SHEETS["PlanBench"] = {
    "about": [
        ("What it measures", "Whether a model can write, check, reuse and repair valid plans in blocks-world-style "
                             "domains: plan generation, optimality, verification, reuse, generalization, "
                             "replanning, execution and goal reformulation (upstream PlanBench, zero-shot). "
                             "Transition process: strategy formulation."),
        ("Data", "Upstream's shipped prompts, 53 files across 7 domains: 15,568 rows a model, the full set (run "
                 "2026-11-13 to 11-30; it replaced the 10% pilot recorded 2026-11-13). 15,076 rows fall in the 11 "
                 "task rows; the 492 obfuscated_deceptive_logistics rows are in none."),
        ("Scoring", "No LLM judge. Our scorer pb_lenient_v2, run offline: upstream's text-to-PDDL parsers and the "
                    "VAL validator decide whether a plan is valid; task 2 also needs the optimal length, task 3 a "
                    "valid/invalid verdict, task 7 the resulting state. An empty or cut answer stays in the "
                    "denominator."),
        ("Result row", "Ours: upstream reports each task on its own. 'Overall Score' is correct ÷ rows pooled over "
                       "the 11 task rows (15,076 rows), not the mean of the task rows, so a task weighs its row "
                       "count (1,985 for task 1, 99 for task 3 with LLM plans, 1,112 for task 5, 1,485 for the rest)."),
    ],
    "settings": {
        "Gemini": dict(model="google/gemini-3.5-flash-lite", route="OpenRouter (Google backend)",
                       reasoning="reasoning.effort=minimal", max_tokens="max_tokens=8192",
                       temperature="unset (provider default)", seed="42",
                       retries="own loop, 5 tries; no cut retry", prompt=_PB_PROMPT + "; no ceiling",
                       scorer=_PB_SCORER, rows="15,076 of 15,568 · 6,468 correct",
                       run="PLAN_Gemini_Flash3.5lite_OpenRouter, jobs 8595423 + 8870964"),
        "OpenAI": dict(model="gpt-5.6-luna", route="OpenAI API", reasoning="reasoning_effort=low",
                       max_tokens="max_completion_tokens=16384", temperature="unset (not settable)", seed="42",
                       retries="own loop, 5 tries; no cut retry", prompt=_PB_PROMPT + "; no ceiling",
                       scorer=_PB_SCORER, rows="15,076 of 15,568 · 11,926 correct",
                       run="PLAN_GPT_5.6_Luna, job 8595422"),
        "Qwen": dict(model="Qwen/Qwen3.5-9B", route="DeepInfra", reasoning="off: reasoning={enabled: false}",
                     max_tokens="max_tokens=8192; forced answer 4096", temperature="0", seed="42",
                     retries="cut retry: a row cut at 8192 is asked again (under 4,000 tokens), then forced to answer",
                     prompt=_PB_PROMPT + " + a 2nd system message stating the 8,192-token budget",
                     scorer=_PB_SCORER, rows="15,076 of 15,564 · 7,654 correct",
                     run="PLAN_Qwen_DeepInfra, jobs 8595426, 8870966, 9395248, 9937792, 3600264"),
        "Gemma": dict(model="google/gemma-4-31B-it", route="DeepInfra",
                      reasoning="off: no reasoning parameter (DeepInfra serves it thinking off)",
                      max_tokens="max_tokens=4096", temperature="0", seed="42",
                      retries="own loop, 5 tries; no cut retry", prompt=_PB_PROMPT + "; no ceiling",
                      scorer=_PB_SCORER, rows="15,076 of 15,568 · 8,377 correct",
                      run="PLAN_Gemma_DeepInfra, jobs 8595424 + 8870967"),
        "Deepseek": dict(model="deepseek-flash", route="DeepSeek API",
                         reasoning="on, no switch exists; ceiling asks it to think briefly",
                         max_tokens="max_tokens=16384 (reasoning + answer); forced answer 4096",
                         temperature="0 sent (effect in thinking mode unestablished)", seed="42",
                         retries="cut retry: a row cut at 16384 is asked again (under 8,000), then forced, thinking off",
                         prompt=_PB_PROMPT + " + a 2nd system message 'Think briefly…' with the budget",
                         scorer=_PB_SCORER, rows="15,076 of 15,568 · 13,901 correct",
                         run="PLAN_Deepseek, jobs 8595425, 8870965, 9292805"),
    },
    "notes": [
        ("Source", "Recomputed from each model's PLAN_*/results/<slug>_scored.jsonl by Results/record_planbench.py "
                   "and equal to the scorer's own <slug>_scores_by_task.csv. Every model is scored on the same "
                   "15,076 rows, each model's under one config, as each row records it. Confirmed by the user "
                   "2026-12-01."),
        ("Two task rows cap every model below 1", "task_7_plan_execution: upstream's state parser cannot read back "
                                                  "749 of its 1,485 golds (mystery and logistics), so a perfect "
                                                  "model scores 736 / 1,485 = 0.496. "
                                                  "task_3_plan_verification_with_llm_plans: 49 of its 99 golds are "
                                                  "null upstream, so 50 / 99 = 0.505 is the most any model reaches. "
                                                  "Excluding these rows or repairing the parsers is the user's call, "
                                                  "open."),
        ("obfuscated_deceptive_logistics is in no row", "Upstream's parser for the obfuscated domain is broken, so "
                                                        "both of its slices (tasks 1 and 2, 492 rows) score 0 for "
                                                        "every model whatever it answered. The scorer's by-task "
                                                        "table leaves them out and so does this sheet."),
        ("Qwen and Deepseek had a retry the others did not", "Their runners call a row cut at the output cap again "
                                                             "under a stricter ceiling, then force an answer. Qwen: "
                                                             "3,260 scored rows were cut on the first call, 2,287 "
                                                             "forced (284 of those correct), 75 forced answers cut "
                                                             "again. Deepseek: 292 cut, 124 answered on the retry, "
                                                             "168 forced (99 correct). GPT, Gemini and Gemma get no "
                                                             "such retry, by design."),
        ("Qwen", "Thinking is off, yet it deliberates in its visible answer (median 2,348 output tokens), which the "
                 "8,192 cap cuts. Every scored row ran under the first prompt wording; 386 rows under a later "
                 "wording and the 4 rows never written are all obfuscated, in no row (the user: the rest count as "
                 "0, 2026-11-30)."),
        ("Gemma", "373 rows (188 of the scored ones, 143 in mystery_blocksworld) ended at the 4,096 cap; none is "
                  "correct, and there is no retry by design."),
        ("OpenAI", "No row cut or empty. 88 task-3 replies wrote a plan and no verdict, so they have no answer and "
                   "are scored wrong."),
        ("Deepseek", "The 16,384 cap covers reasoning and answer; the 'think briefly' ceiling is a request, not a "
                     "limit. Called by its real id deepseek-flash (row 2 reads deepseek-reasoner)."),
        ("Gemini", "4 rows (2 scored, both wrong) ended at the 8,192 cap. Usage reports 0 reasoning tokens on "
                   "every row, so whether minimal effort thinks at all is not visible."),
    ],
    "tempo_notes": [
        ("XAI = grok-3-mini", "Blank: XAI was out of the selected models before PlanBench ran."),
    ],
}

# ---------------------------------------------------------------------------------------------------
_MP_SCORER = "mpgt_lenient_v4 (ours, automatic)"
SHEETS["Multi-party Goal Tracking"] = {
    "about": [
        ("What it measures", "Whether a model can follow a conversation among several people and fill in its "
                             "masked annotations: the dialogue state (who intends what) and each speaker's goal. "
                             "Transition process: goal specification."),
        ("Data", "Upstream mpgt-eval (AddleseeHQ), zero-shot only: 29 dialogues per task (389 dialogue-state and "
                 "225 goal slots) under six prompt styles, 348 calls a model. The few-shot splits are not run."),
        ("Scoring", "No LLM judge. Our automatic matcher mpgt_lenient_v4 reads the annotated dialogue the model "
                    "writes back and matches each [MASK] slot leniently (spacing, case, item order); an unread "
                    "slot counts wrong. Upstream's metric is exact match with the residue reviewed by a person, and "
                    "it ships no scoring code."),
        ("Result row", "Ours: upstream defines no composite. 'Overall Score' is the mean of dst and goal, each the "
                       "plain mean of its six prompt styles' slot accuracy (slots correct ÷ slots)."),
    ],
    "settings": {
        "Gemini": dict(model="google/gemini-3.5-flash-lite", route="OpenRouter (Google backend)",
                       reasoning="reasoning.effort=minimal", max_tokens="max_tokens=8192",
                       temperature="unset (provider default)", seed="42", retries="own loop, 5 tries; no forced answer",
                       prompt="upstream prompt as one user turn; no system message", scorer=_MP_SCORER,
                       rows="348 of 348, 0 empty", run="MPGT_Gemini_Flash3.5lite_OpenRouter, job 8428393"),
        "OpenAI": dict(model="gpt-5.6-luna", route="OpenAI API", reasoning="reasoning_effort=low",
                       max_tokens="max_completion_tokens=8192", temperature="unset (not settable)", seed="42",
                       retries="own loop, 5 tries; no forced answer",
                       prompt="upstream prompt as one user turn; no system message", scorer=_MP_SCORER,
                       rows="348 of 348, 0 empty", run="MPGT_GPT_5.6_Luna, job 8428392"),
        "Qwen": dict(model="Qwen/Qwen3.5-9B", route="DeepInfra", reasoning="off: reasoning={enabled: false}",
                     max_tokens="max_tokens=8192; forced answer 4096", temperature="0", seed="42",
                     retries="own loop, 5 tries; a row cut at 8192 gets one forced answer",
                     prompt="upstream prompt as one user turn; no system message", scorer=_MP_SCORER,
                     rows="348 of 348 (45 forced, 18 still cut)", run="MPGT_Qwen_DeepInfra, jobs 8428397 + 8610516"),
        "Gemma": dict(model="google/gemma-4-31B-it", route="DeepInfra",
                      reasoning="off: no reasoning parameter (DeepInfra serves it thinking off)",
                      max_tokens="max_tokens=8192", temperature="0", seed="42",
                      retries="own loop, 5 tries; no forced answer",
                      prompt="upstream prompt as one user turn; no system message", scorer=_MP_SCORER,
                      rows="348 of 348, 0 empty", run="MPGT_Gemma_DeepInfra, job 8428394"),
        "Deepseek": dict(model="deepseek-flash", route="DeepSeek API",
                         reasoning="on, no switch exists; reasoning budget 8192, then thinking off",
                         max_tokens="max_tokens=8192 (reasoning + answer); forced answer 4096",
                         temperature="0 sent (effect in thinking mode unestablished)", seed="42",
                         retries="own loop, 5 tries; a row cut at 8192 gets one forced answer, thinking off",
                         prompt="a system message 'Think briefly…' + upstream prompt (this column only)",
                         scorer=_MP_SCORER, rows="348 of 348 (216 forced), 0 empty", run="MPGT_Deepseek, job 8433789"),
    },
    "notes": [
        ("Source", "Recomputed from MPGT_*/results/zero-shot/<slug>.jsonl by mpgt_eval_core.summarize "
                   "(Results/record_mpgt.py). Confirmed by the user and recorded 2026-11-13."),
        ("Three columns are lower bounds", "The matcher reads a separate answer list only when it has one answer "
                                           "per slot; a list with the wrong count is credited nothing, even where "
                                           "its items are right by position. OpenAI answers the story and roleplay "
                                           "styles that way; Gemini and Qwen on fewer rows. Placed item i to slot "
                                           "i: OpenAI dst 0.3419 / goal 0.2119 (above Deepseek on dst), Gemini "
                                           "0.2601 / 0.1511. Keep or align is the user's call, open. DST's top "
                                           "three (Deepseek, Gemma, OpenAI) are tied under a paired bootstrap over "
                                           "dialogues."),
        ("Goal is low for every model", "Models get the goal type and the speaker right but name the goal in their "
                                        "own words: gold G ( LC , drink ( coffee ) ), a model G ( LC , get-info ( "
                                        "coffee ( place ) ) )."),
        ("Qwen", "Thinking is off, yet it deliberates in its answer: 45 rows hit the 8,192 cap and got one "
                 "forced-answer turn (the cut text handed back, 'answer now'; the user, 2026-11-13). 27 answered, "
                 "18 filled the 4,096 too in repetition loops and are scored as stored. Before it: dst 0.1778 / "
                 "goal 0.0533. Its dst_reasoning 0 is an answer shape the matcher cannot place (every intent on "
                 "one ';' line), not answers found wrong."),
        ("Deepseek", "216 of 348 rows (62%) spent the 8,192 reasoning budget and got one forced answer with "
                     "thinking disabled (all ended normally). 4 forced rows answered nothing readable, 2 of them "
                     "refusals (about 0.005 on dst). The run at max_tokens 16384 (job 8428390) was cancelled at 23 "
                     "rows and is not used."),
    ],
    "tempo_notes": [
        ("XAI = grok-3-mini", "Blank: XAI was out of the selected models before mpgt-eval ran."),
    ],
}

# ---------------------------------------------------------------------------------------------------
_MC_SCORER = "Haiku 5.5 judge ×3 (mc_upstream_v1)"
SHEETS["MultiChallenge"] = {
    "about": [
        ("What it measures", "Whether a model stays coherent over a multi-turn conversation: remembering what was "
                             "said earlier (inference memory), keeping an early instruction (instruction "
                             "retention), not contradicting itself (self-coherence) and editing a previous version "
                             "reliably. Action process: coordination."),
        ("Data", "Upstream's 273 conversations (ekwinox117/multi-challenge), one generated final answer each. Item "
                 "6765fc5e0af93a24e8fbe4ee is left out for every model, so every column scores the same 272 items; "
                 "an axis holds 41-113 of them."),
        ("Scoring", "An LLM judge, not exact match: Claude Haiku 5.5 (through OpenRouter, Anthropic only, reasoning "
                    "off, upstream's JUDGE_PROMPT) grades each answer pass or fail three times; an item's label is "
                    "the strict majority. The judge's error rate against human labels is unmeasured."),
        ("Result row", "'Overall Score' is the macro mean of the four axis pass rates, upstream's headline. "
                       "'Overall (micro)', under it, pools the same 272 items into one rate: a second reading, never "
                       "averaged in."),
    ],
    "settings": {
        "Gemini": dict(model="google/gemini-3.5-flash-lite", route="OpenRouter (Google backend)",
                       reasoning="reasoning.effort=minimal", max_tokens="max_tokens=8192",
                       temperature="unset (provider default)", seed="42", retries="own loop, 5 tries",
                       prompt="upstream conversation verbatim; no system message", scorer=_MC_SCORER,
                       rows="272 of 273 items", run="MC_Gemini_Flash3.5lite_OpenRouter, job 6252751"),
        "OpenAI": dict(model="gpt-5.6-luna", route="OpenAI API", reasoning="reasoning_effort=low",
                       max_tokens="max_completion_tokens=8192", temperature="unset (not settable)", seed="42",
                       retries="own loop, 5 tries", prompt="upstream conversation verbatim; no system message",
                       scorer=_MC_SCORER, rows="272 of 273 items", run="MC_GPT_5.6_Luna, job 6252750"),
        "Qwen": dict(model="Qwen/Qwen3.5-9B", route="Together (not DeepInfra)",
                     reasoning="off: reasoning={enabled: false}", max_tokens="max_tokens=8192", temperature="0",
                     seed="42", retries="own loop, 5 tries", prompt="upstream conversation verbatim; no system message",
                     scorer=_MC_SCORER, rows="272 of 273 items", run="MC_Qwen, job 6252835"),
        "Gemma": dict(model="google/gemma-4-31B-it", route="DeepInfra",
                      reasoning="off: no reasoning parameter (DeepInfra serves it thinking off)",
                      max_tokens="max_tokens=8192", temperature="0", seed="42", retries="own loop, 5 tries",
                      prompt="upstream conversation verbatim; no system message", scorer=_MC_SCORER,
                      rows="272 of 273 items", run="MC_Gemma_DeepInfra, job 6252837"),
        "Deepseek": dict(model="deepseek-flash", route="DeepSeek API",
                         reasoning="on, no switch exists; system message asks it to think briefly",
                         max_tokens="max_tokens=8192 (reasoning + answer)",
                         temperature="0 sent (effect in thinking mode unestablished)", seed="42",
                         retries="own loop, 5 tries",
                         prompt="a system message 'Think briefly…' + the conversation (this column only)",
                         scorer=_MC_SCORER, rows="272 of 273 items", run="MC_Deepseek, job 6252838"),
    },
    "notes": [
        ("Every cell is a judge's grade", "Recomputed from the judge rows, MC_Judges/results/full/haiku-5.5/"
                                          "<slug>.jsonl, by Results/record_haiku_judge.py. Recorded 2026-11-11 at "
                                          "the user's request, before an audit. A tie or a failed judge call is "
                                          "unjudged, never a fail."),
        ("272 of 273 items", "Gemini's answer to item 6765fc5e0af93a24e8fbe4ee was blocked by Google's RECITATION "
                             "filter on 5 of 5 attempts, so there is nothing to grade; the user decided on "
                             "2026-11-07 that it is not scored for any model, so the five columns stay comparable. "
                             "It is also the one item where Deepseek hit its output cap."),
        ("Qwen", "Together route, unlike its PlanBench, Goal Tracking and Wonderbread columns (DeepInfra). One "
                 "answer ran to the 8,192 cap in a repetition loop and is graded as given."),
        ("Deepseek", "Its system message departs from upstream's no-system-prompt conversation (the user's "
                     "decision, 2026-10-31) and is a request, not a limit."),
    ],
    "tempo_notes": [
        ("XAI = grok-3-mini", "Blank: XAI was never run on MultiChallenge."),
    ],
}

# ---------------------------------------------------------------------------------------------------
_WB_SCORER = "Haiku 5.5 judge ×3 (wb_upstream_v1)"
_WB_PROMPT = "upstream QA / SOP prompt with screenshots + its system line"
_NA = "N/A: text-only model, not run"
SHEETS["Wonderbread"] = {
    "about": [
        ("What it measures", "Whether a model can answer questions about, and write the step-by-step procedure "
                             "(SOP) for, recorded web workflows from their screenshots. Action process: monitoring "
                             "progress."),
        ("Data", "Upstream WONDERBREAD (HazyResearch): 120 question-answering items and 486 SOP units (162 demos × 3 "
                 "ablations). Screenshots resized to 1,188 px JPEG for every model; a unit over a model's image cap "
                 "is not sent."),
        ("Scoring", "An LLM judge, not exact match: Claude Haiku 5.5 (OpenRouter, Anthropic only, reasoning off, "
                    "upstream's prompts), three replicates. QA: four separate 1-3 grades where 1 IS BEST, so lower "
                    "is better on the four qa_ rows. SOP: line-by-line matching in both directions gives precision, "
                    "recall, F1 and ordering, higher is better. The judge's error rate against humans is unmeasured."),
        ("Result row", "Ours: upstream defines no composite. 'Overall Score' is the mean of the 8 rows on 0-1, "
                       "each QA grade x first converted as (3 - x) / 2 (1 -> 1.0, 2 -> 0.5, 3 -> 0), so the result "
                       "is higher-is-better like every other. The user had it recorded 2026-11-13."),
    ],
    "settings": {
        "Gemini": dict(model="google/gemini-3.5-flash-lite", route="OpenRouter (Google backend)",
                       reasoning="reasoning.effort=minimal", max_tokens="max_tokens=8192",
                       temperature="unset (provider default)", seed="42", retries="own loop, 5 tries",
                       prompt=_WB_PROMPT, scorer=_WB_SCORER, rows="120 QA + 486 SOP (all units)",
                       run="WB_Gemini_Flash3.5lite_OpenRouter, job 6648995"),
        "OpenAI": dict(model="gpt-5.6-luna", route="OpenAI API", reasoning="reasoning_effort=low",
                       max_tokens="max_completion_tokens=8192", temperature="unset (not settable)", seed="42",
                       retries="own loop, 5 tries", prompt=_WB_PROMPT, scorer=_WB_SCORER,
                       rows="120 QA + 486 SOP (all units)", run="WB_GPT_5.6_Luna, job 6648994"),
        "Qwen": dict(model="Qwen/Qwen3.5-9B", route="DeepInfra", reasoning="off: reasoning={enabled: false}",
                     max_tokens="max_tokens=8192", temperature="0", seed="42",
                     retries="own loop, 5 tries; units over 30 images not sent", prompt=_WB_PROMPT, scorer=_WB_SCORER,
                     rows="113 QA + 482 SOP (of 120 / 486)", run="WB_Qwen_DeepInfra, job 8098450 (the rerun)"),
        "Gemma": dict(model="google/gemma-4-31B-it", route="DeepInfra",
                      reasoning="off: no reasoning parameter (DeepInfra serves it thinking off)",
                      max_tokens="max_tokens=8192", temperature="0", seed="42",
                      retries="own loop, 5 tries; units over 32 images not sent", prompt=_WB_PROMPT, scorer=_WB_SCORER,
                      rows="115 QA + 482 SOP (of 120 / 486)", run="WB_Gemma_DeepInfra, job 6648997"),
        "Deepseek": dict(model=_NA, route=_NA, reasoning="N/A", max_tokens="N/A", temperature="N/A", seed="N/A",
                         retries="N/A", prompt="N/A", scorer="N/A", rows="none", run="none"),
    },
    "notes": [
        ("Every cell is a judge's grade", "Recomputed from the judge rows, WB_Judges/results/full/haiku-5.5/"
                                          "{qa,sop}/<slug>.jsonl, by Results/record_haiku_judge.py. Recorded "
                                          "2026-11-11 at the user's request, before an audit. SOP Improvement is "
                                          "out of scope."),
        ("Not the same units for every model", "A unit whose screenshots exceed the model's per-request image cap is "
                                               "never sent and never judged; it is not a wrong answer. So Qwen's and "
                                               "Gemma's means are over fewer units than Gemini's and OpenAI's, and "
                                               "not over a subset the others share."),
        ("Qwen", "This column is the DeepInfra rerun (30-image cap). The earlier Together run (10-image cap, 84 QA / "
                 "384 SOP scored) is archived and not in this sheet. Six SOP answers ended at the 8,192 cap and are "
                 "judged as given."),
        ("Deepseek", "Blank by design, not an outstanding run: deepseek-flash is text-only and every Wonderbread "
                     "request carries screenshots (the user's decision, 2026-10-31)."),
    ],
    "tempo_notes": [
        ("XAI = grok-3-mini", "Blank: XAI was never run on Wonderbread."),
    ],
}

# ---------------------------------------------------------------------------------------------------
_DV_SCORER = "docvqa_lenient_v2 (accuracy) + ANLS"
SHEETS["DocVQA"] = {
    "about": [
        ("What it measures", "Whether a model can read an image of a scanned business document and answer a question "
                             "about it with a short span of text from the page. General task ability."),
        ("Data", "DocVQA Task 1 (single page), validation split: 5,349 questions, each with a page image and 1-5 "
                 "accepted answers (docvqa.org)."),
        ("Scoring", "The answer is read from the 'Final Answer:' line (the whole reply if there is none; an empty "
                    "reply scores 0). Overall accuracy: a binary lenient match, docvqa_lenient_v2, added by this "
                    "project. ANLS: the challenge's own graded metric, the best normalised-Levenshtein similarity "
                    "over the accepted answers, 0 below 0.5. Both are plain means over the 5,349 questions."),
        ("Result row", "'Overall accuracy' is the result row (the user's choice, 2026-11-13). ANLS, the "
                       "challenge's own metric, is the row beside it. They differ in kind: never average them."),
    ],
    "settings": {
        "Gemini": dict(model="gemini-3.5-flash-lite", route="Google AI Studio (native google-genai)",
                       reasoning="thinking_budget=128 (a request, not a cap)", max_tokens="max_output_tokens=8192",
                       temperature="unset (provider default)", seed="42",
                       retries="3 tries; an empty reply is retried",
                       prompt="shared prompt; image first, then the question; no system message",
                       scorer=_DV_SCORER, rows="5,349 (5 empty, scored 0)",
                       run="DOCVQA_Gemini_Flash3.5lite_Google, 2026-09-09/10"),
        "OpenAI": dict(model="gpt-5.6-luna", route="OpenAI API", reasoning="reasoning_effort=low",
                       max_tokens="max_completion_tokens=16384", temperature="unset (not settable)", seed="42",
                       retries="3 tries; 2.5 s between calls",
                       prompt="shared prompt; image first (detail=high), then the question",
                       scorer=_DV_SCORER, rows="5,349 (0 empty)", run="DOCVQA_GPT_5.6_Luna, 5 shards, 2026-09-09/10"),
        "Qwen": dict(model="Qwen/Qwen3.5-9B", route="Together",
                     reasoning="on: no switch passed (Together's default)", max_tokens="max_tokens=12000",
                     temperature="0", seed="none set", retries="an empty reply is retried up to 5×; an API error is not",
                     prompt="the same prompt text; question first, then the image",
                     scorer=_DV_SCORER + " (stored replies rescored)", rows="5,349 (3 empty, scored 0)",
                     run="qwen_DocVQA, one job, 2026-06-09/10"),
        "Gemma": dict(model="google/gemma-4-31B-it", route="Together",
                      reasoning="on: no switch passed (Together's default)", max_tokens="max_tokens=12000",
                      temperature="0", seed="none set",
                      retries="an empty reply is retried up to 5×; an API error is not",
                      prompt="the same prompt text; question first, then the image",
                      scorer=_DV_SCORER + " (stored replies rescored)", rows="5,349 = 2,500 + 2,849 (16 empty)",
                      run="gemma_DocVQA, two halves, 2026-06-09/11"),
        "Deepseek": dict(model=_NA, route=_NA, reasoning="N/A", max_tokens="N/A", temperature="N/A", seed="N/A",
                         retries="N/A", prompt="N/A", scorer="N/A", rows="none", run="none"),
    },
    "notes": [
        ("Source", "Recomputed from the per-row result files (DOCVQA_*/results/<slug>.jsonl and "
                   "**/<model>_docvqa_results.csv), not from any roll-up, and rescored with docvqa_lenient_v2 on "
                   "2026-09-11; every stored score reproduces. Every column is the full 5,349 questions."),
        ("Configurations differ", "Gemini and OpenAI ran the shared core in September with thinking kept short; "
                                  "Qwen and Gemma are the June Together runs with thinking on (Together's default, "
                                  "not visible in their rows, which keep the final text only) and a 12,000 cap. "
                                  "Qwen and Gemma put the question before the image, the other two after."),
        ("Gemini", "5 rows are permanently empty (finish_reason MALFORMED_RESPONSE, reproducible at the same seed) "
                   "and score 0. thinking_budget=128 does not bind: those 5 spent 83-267 thought tokens."),
        ("OpenAI", "Accuracy 0.9288 but ANLS 0.8635, the widest gap of the four. That run kept no finish_reason, so "
                   "whether the 16,384 cap ever bound is not known (0 empty rows)."),
        ("Gemma", "Two halves from identical code (questions 1-2,500 and 2,501-5,349), recombined and rescored over "
                  "all 5,349 rows, not averaged. 16 empty rows score 0: 12 followed an API error (timeout, HTTP "
                  "500/503) that the runner did not retry."),
        ("Deepseek", "Blank by design, not an outstanding run: the model is text-only and DocVQA sends page "
                     "images."),
    ],
    "tempo_notes": [
        ("Gemini-2.5-Flash · GPT-4o-mini", "gemini-2.5-flash 0.9491 / 0.9357 (3 empty) and gpt-4o-mini 0.8746 / "
                                           "0.8583 (0 empty), accuracy / ANLS. Both complete and superseded, kept as "
                                           "their own columns."),
        ("XAI · Deepseek", "Blank: neither model takes an image (grok-3-mini has since been retired by xAI)."),
    ],
}

# ---------------------------------------------------------------------------------------------------
_EMO_PROMPT = "upstream system + user prompt, no chain of thought; the same text for every column"
_EMO_SCORER = "the runner's ==, letter against gold; EU needs both"
SHEETS["Emo"] = {
    "about": [
        ("What it measures", "Emotional intelligence in short scenarios: Emotional Understanding (EU, name a person's "
                             "emotion and its cause) and Emotional Application (EA, choose the most effective "
                             "response). Interpersonal process: affect management."),
        ("Data", "EmoBench (Sabour et al., ACL 2024), the English half: 200 EU items and 200 EA items, hand-written, "
                 "multiple choice. The Chinese half is not used."),
        ("Scoring", "One letter per item compared with the gold; an EU item counts only if both the emotion and the "
                    "cause are right; a missing or unreadable reply scores 0. A category row is accuracy within the "
                    "category: one item moves it by 0.015-0.036. eu_overall weighs its four rows by item count "
                    "(49 / 28 / 56 / 67), ea_overall is over four rows of 50."),
        ("Result row", "'Overall Score' is the mean of eu_overall and ea_overall, which is accuracy over all 400 "
                       "items."),
    ],
    "settings": {
        "Gemini": dict(model="google/gemini-3.5-flash-lite", route="OpenRouter (Google and Google AI Studio)",
                       reasoning="reasoning.effort=minimal", max_tokens="max_tokens=2048",
                       temperature="unset (provider default)", seed="42", retries="3 tries, 5 s apart",
                       prompt=_EMO_PROMPT, scorer=_EMO_SCORER, rows="400 = 200 EU + 200 EA (0 empty)",
                       run="EMO_Gemini_Flash3.5lite_OpenRouter, job 3844249, 2026-08-23"),
        "OpenAI": dict(model="gpt-5.6-luna", route="OpenAI API", reasoning="reasoning_effort=low",
                       max_tokens="max_completion_tokens=2048", temperature="unset (not settable)", seed="42",
                       retries="own loop, 5 tries", prompt=_EMO_PROMPT, scorer=_EMO_SCORER,
                       rows="400 = 200 EU + 200 EA (0 empty)", run="EMO_GPT_5.6_Luna, job 9616726, 2026-10-12"),
        "Qwen": dict(model="Qwen/Qwen3.5-9B", route="Together", reasoning="on: no switch passed (Together's default)",
                     max_tokens="max_tokens=8192", temperature="0", seed="none set",
                     retries="3 tries; an empty reply is retried", prompt=_EMO_PROMPT, scorer=_EMO_SCORER,
                     rows="400 (1 empty, scored wrong)", run="EMO_Qwen, 2026-05-28"),
        "Gemma": dict(model="google/gemma-4-31B-it", route="Together",
                      reasoning="on: no switch passed (Together's default)",
                      max_tokens="none set (Together's default cap)", temperature="0.6", seed="none set",
                      retries="5 tries; an empty reply is retried", prompt=_EMO_PROMPT, scorer=_EMO_SCORER,
                      rows="400 (1 empty + 2 cut, scored wrong)", run="EMO_Gemma, 2026-05-27"),
        "Deepseek": dict(model="deepseek-reasoner (alias; model behind it not recorded)", route="DeepSeek API",
                         reasoning="on, no switch exists",
                         max_tokens="EU: none set; EA: max_tokens=256 (an earlier run)",
                         temperature="0 sent (effect in thinking mode unestablished)", seed="none set",
                         retries="EU: 3 tries, reasoning used if the reply is empty; EA: none",
                         prompt=_EMO_PROMPT, scorer=_EMO_SCORER, rows="400 (EA: 37 blank or cut, scored wrong)",
                         run="EMO_Deepseek, EU and EA 2026-05-26, two configs"),
    },
    "notes": [
        ("Source", "Recomputed from the per-item rows (EMO_*/results/{EU,EA}); every cell equals "
                   "EmoBench/emobench_results.csv. The prompts every runner renders for all 400 items are identical."),
        ("Deepseek: two configurations in one column", "Its EU rows come from the uncapped rerun; its EA rows are "
                                                       "the first run at max_tokens=256, kept when the rerun resumed "
                                                       "(each EA shard logged '50 done, 0 remaining'). The cap left "
                                                       "34 EA replies empty and 3 cut off: 37 of 200 scored wrong. "
                                                       "EA 0.65 is 130 / 200; over the 163 answered it is 0.80. "
                                                       "Found 2026-12-01; not rerun."),
        ("Gemma: temperature 0.6", "Its column ran at temperature 0.6 with no seed and no output cap, where Qwen "
                                   "and Deepseek used 0. 3 rows are empty or cut mid-answer and score wrong."),
        ("Qwen and Gemma: thinking on", "The May Together runs pass no reasoning switch, so thinking is on by "
                                        "Together's default. Their rows keep the final text only, so thinking "
                                        "length and any hit of the cap are not visible."),
        ("OpenAI: the low-effort arm", "reasoning_effort=low, the config kept across benchmarks. The default-medium "
                                       "arm scored 0.71 (EA 0.745 against 0.685 here, p=0.008); it keeps its own "
                                       "column in Tempo_results.xlsx."),
        ("Gemini", "Its backend was not pinned: 211 rows were served by Google, 189 by Google AI Studio, and a seed "
                   "does not make answers identical across backends."),
    ],
    "tempo_notes": [
        ("GPT-5.6-Luna-medium", "gpt-5.6-luna at its default reasoning_effort=medium (max_completion_tokens=4096, "
                                "seed 42), 2026-08-26, EMO_GPT_5.6_Luna/results_default. The OpenAI column until "
                                "2026-10-12; kept as a record, not the reported config."),
        ("Gemini-2.5-Flash · GPT-4o-mini · XAI", "The earlier models of the Gemini and OpenAI slots and grok-3-mini, "
                                                 "from EmoBench/emobench_results.csv; not rerun."),
    ],
}

# ---------------------------------------------------------------------------------------------------
_BB_SCORER = "lenient_v5 (bbh_eval_core), stored replies rescored"
SHEETS["Big Bench Hard"] = {
    "about": [
        ("What it measures", "Multi-step reasoning on 20 BIG-Bench Hard tasks: logical deduction, object tracking, "
                             "date and spatial reasoning, arithmetic, bracket closing, word sorting, causal judgement "
                             "and others. General task ability."),
        ("Data", "20 of BIG-Bench Hard's 27 tasks (7 not vendored, by decision 2026-08-29): 4,833 items, 250 a task "
                 "except causal_judgement (187) and penguins_in_a_table (146). One gold answer an item."),
        ("Scoring", "The model ends with 'Final Answer: <answer>'; the text after it is matched to the gold by one "
                    "lenient matcher for every model (lenient_v5: case, option letter or text, bracket spacing, a "
                    "closed set of synonyms), 1 or 0 an item. A reply with no 'Final Answer:' scores 0."),
        ("Result row", "'Overall Score' is the unweighted mean of the 20 task scores (macro-average), so a 146-item "
                       "task weighs the same as a 250-item one. Written only for a column with all 20 tasks."),
    ],
    "settings": {
        "Gemini": dict(model="google/gemini-3.5-flash-lite", route="OpenRouter (Google and Google AI Studio)",
                       reasoning="reasoning.effort=minimal", max_tokens="max_tokens=8192",
                       temperature="unset (provider default)", seed="42", retries="own loop, 5 tries",
                       prompt="BBH prompt v1", scorer=_BB_SCORER, rows="4,833, 20 tasks (0 empty)",
                       run="BBH_Gemini_Flash3.5lite_OpenRouter, 2026-08-29, run locally"),
        "OpenAI": dict(model="gpt-5.6-luna", route="OpenAI API", reasoning="reasoning_effort=low",
                       max_tokens="max_completion_tokens=16384", temperature="unset (not settable)", seed="42",
                       retries="own loop, 5 tries", prompt="v1 on 19 tasks; v2 on web_of_lies",
                       scorer=_BB_SCORER, rows="4,833, 20 tasks (0 empty)",
                       run="BBH_GPT_5.6_Luna, 2026-08-29, run locally"),
        "Qwen": dict(model="Qwen/Qwen3.5-9B", route="DeepInfra on 13 tasks; Together on 7",
                     reasoning="DeepInfra: off, reasoning={enabled: false}; Together: on (no switch)",
                     max_tokens="DeepInfra: max_tokens=12500; Together: 8192 or 12500 (unestablished)",
                     temperature="0", seed="42 on DeepInfra rows; none on Together rows",
                     retries="DeepInfra: own loop, 5 tries; Together: older runner",
                     prompt="BBH prompt v1 (Together refills: same words, other indent)", scorer=_BB_SCORER,
                     rows="4,833, 20 tasks (16 unusable)", run="BBH_Qwen: DeepInfra 2026-08-29/30; Together by 2026-05"),
        "Gemma": dict(model="google/gemma-4-31B-it", route="DeepInfra on 5 tasks; Together on 15",
                      reasoning="no switch on either: DeepInfra serves it off, Together on",
                      max_tokens="DeepInfra: max_tokens=12000; Together: 12500 or 12000 (unestablished)",
                      temperature="0", seed="42 on DeepInfra rows; none on Together rows",
                      retries="DeepInfra: own loop, 5 tries; Together: older runner",
                      prompt="BBH prompt v1 (Together refills: same words, other indent)", scorer=_BB_SCORER,
                      rows="4,833, 20 tasks (0 empty)", run="BBH_Gemma: DeepInfra 2026-08-29/30; Together by 2026-08"),
        "Deepseek": dict(model="deepseek-reasoner (alias; model behind it not recorded)", route="DeepSeek API",
                         reasoning="on, no switch exists", max_tokens="none set", temperature="0 sent", seed="none set",
                         retries="one attempt, no retry loop", prompt="BBH prompt v1", scorer=_BB_SCORER,
                         rows="4,833, 20 tasks (0 empty)", run="BBH_Deepseek, older runs, 2025-11 to 2026-05"),
    },
    "notes": [
        ("Source", "Refreshed 2026-09-07 from the per-task files BBH_*/results/<task>/<model>_overall.csv, every "
                   "column scored by the same matcher out of bbh_eval_core.py; every stored score reproduces. Not "
                   "the slot-level BBH_*/results/*_bbh_overall.csv: a repair on 2026-08-30 re-ran only some tasks "
                   "and overwrote Gemma's roll-up with 5 tasks and Qwen's with 13."),
        ("Near the ceiling", "On 15 of the 20 tasks some model scores 1.000, so the models differ by little."),
        ("Qwen and Gemma: two routes in one column", "After Together returned empty replies, 13 of Qwen's tasks and "
                                                     "5 of Gemma's (causal_judgement, date_understanding, "
                                                     "dyck_languages, formal_fallacies, geometric_shapes) were rerun "
                                                     "whole on DeepInfra with thinking off and seed 42; the rest are "
                                                     "the older Together rows, where thinking is on by default and "
                                                     "the rows record no config. Which of two Together scripts wrote "
                                                     "each of those rows, and so its output cap, is not recorded."),
        ("Qwen: dyck_languages 0.696", "16 of its 250 rows have no 'Final Answer:' (one of them empty) and count as "
                                       "wrong. No other selected column has an unusable row."),
        ("OpenAI: web_of_lies", "Asked with prompt v2, which states that the final answer is the bare answer; the "
                                "other 19 tasks used v1. Its output cap is chosen rather than measured; no reply came "
                                "back cut."),
        ("Gemini", "OpenRouter switched backend mid-run: 2,458 rows answered by Google, 2,375 by Google AI Studio. Its "
                   "MMLU and DocVQA columns ran on another route (native Google, thinking_budget=128)."),
        ("Deepseek", "Older rows with no config stamp, written 2025-11 to 2026-05 through the deepseek-reasoner "
                     "alias; which model answered each batch is not confirmed. Its runner scored with ==; the stored "
                     "replies were rescored with lenient_v5."),
        ("No output cap on most columns, on purpose", "Setting one now would change what the models emit and make "
                                                      "new rows incomparable with the 4,833 on disk."),
    ],
    "tempo_notes": [
        ("Gemini-2.5-Flash", "A broken run kept as a record: 3,002 of its 4,833 replies never wrote 'Final Answer:', "
                             "so no scorer can rescue them (macro 0.3455). The slot is now gemini-3.5-flash-lite; "
                             "this model will not be redone."),
        ("GPT-4o-mini · Kimi · Llama", "gpt-4o-mini 0.8451 (superseded), llama 0.9109, kimi 10 of 20 tasks (a 10-task "
                                       "macro of 0.9310, deliberately not put in the 20-task row). Kimi and Llama "
                                       "were never among the selected models."),
    ],
}

# ---------------------------------------------------------------------------------------------------
_MM_OWN = "the runner's own 5-case matcher (text, letter, index…)"
SHEETS["MMLU"] = {
    "about": [
        ("What it measures", "General knowledge and reasoning: four-option multiple-choice questions in 13 subjects "
                             "(ethics, law, logic, business, econometrics, mathematics, philosophy, accounting and "
                             "others). General task ability."),
        ("Data", "13 of MMLU's 57 subjects, 3,943 four-choice items, from 100 (business ethics) to 895 (moral "
                 "scenarios) a subject. The gold is an option index."),
        ("Scoring", "The model ends with 'Final Answer: <letter>' (Deepseek: the answer's text); an item scores 1 "
                    "or 0 by matching that to the gold option as text, letter or index. Gemini and OpenAI are "
                    "scored by the shared mmlu_lenient_v1; Qwen, Gemma and Deepseek by their runners' own matchers, "
                    "which accept the same forms."),
        ("Result row", "'Overall Score' is the unweighted mean of the 13 subject accuracies (macro-average), so "
                       "business ethics' 100 items weigh the same as moral scenarios' 895. Not the pooled accuracy."),
    ],
    "settings": {
        "Gemini": dict(model="gemini-3.5-flash-lite", route="Google AI Studio (native google-genai)",
                       reasoning="thinking_budget=128 (a request, not a cap)", max_tokens="max_output_tokens=8192",
                       temperature="unset (provider default)", seed="42", retries="own loop, 5 tries",
                       prompt="v2: choices labelled A-D, asks for a letter", scorer="mmlu_lenient_v1 (mmlu_eval_core)",
                       rows="3,943, 13 subjects (0 empty)",
                       run="MMLU_Gemini_Flash3.5lite_Google, jobs 5644281 + 5645618, 2026-09-07"),
        "OpenAI": dict(model="gpt-5.6-luna", route="OpenAI API", reasoning="reasoning_effort=low",
                       max_tokens="max_completion_tokens=16384", temperature="unset (not settable)", seed="42",
                       retries="own loop, 5 tries", prompt="v2: choices labelled A-D, asks for a letter",
                       scorer="mmlu_lenient_v1 (mmlu_eval_core)", rows="3,943, 13 subjects (0 empty)",
                       run="MMLU_GPT_5.6_Luna, job 5209796, 2026-08-30"),
        "Qwen": dict(model="Qwen/Qwen3.5-9B", route="Together", reasoning="on: no switch passed (Together's default)",
                     max_tokens="max_tokens=12000", temperature="0", seed="none set",
                     retries="an empty reply is retried up to 5×; an API error is not",
                     prompt="v2: choices labelled A-D, asks for a letter", scorer=_MM_OWN,
                     rows="3,943 (20 empty, scored 0)", run="MMLU_Qwen, by 2026-05-18"),
        "Gemma": dict(model="google/gemma-4-31B-it", route="Together", reasoning="on: no switch passed (Together's default)",
                      max_tokens="max_tokens=12500", temperature="0", seed="none set",
                      retries="an empty reply is retried up to 5×; an API error is not",
                      prompt="v2: choices labelled A-D, asks for a letter", scorer=_MM_OWN,
                      rows="3,943 (3 empty, scored 0)", run="MMLU_Gemma, by 2026-05-18"),
        "Deepseek": dict(model="deepseek-reasoner (alias; model behind it not recorded)", route="DeepSeek API",
                         reasoning="on, no switch exists", max_tokens="none set", temperature="0 sent", seed="none set",
                         retries="one attempt, no retry loop",
                         prompt="v1: raw choice list, asks for the answer TEXT (this column only)",
                         scorer="deepseek_rescore.py, a 5-case matcher", rows="3,943 (0 empty; 5 with no marker)",
                         run="MMLU_Deepseek, 2026-04 to 05"),
    },
    "notes": [
        ("Source", "Refreshed 2026-09-07 from the per-subject files (MMLU_*/<vendor>_<Subject>.csv, and "
                   "MMLU_*/results/<Subject>/<slug>_overall.csv for Gemini and OpenAI); every column has all 13 "
                   "subjects and 3,943 items, and every stored score reproduces. The <vendor>_overall_results.csv "
                   "roll-ups are not the source: Gemma's covers 8 subjects and Qwen's is empty."),
        ("Three matchers, two prompts", "Gemini and OpenAI are scored by the shared mmlu_lenient_v1; Qwen and Gemma "
                                        "by their runners' own matchers and Deepseek by deepseek_rescore.py, each "
                                        "accepting the answer as text, letter or index (corrected 2026-12-01: "
                                        "earlier notes said ==, which would disagree with the stored scores on "
                                        "thousands of rows). No uniform rescore has been run. Deepseek was asked for "
                                        "the answer's text, the others for a letter, so its column is not quite the "
                                        "same task. OpenAI leads Deepseek by 0.0002: a tie."),
        ("Qwen and Gemma: thinking on", "The May Together runs pass no reasoning switch, so thinking is on by "
                                        "Together's default, under a 12,000 / 12,500 cap. Their rows keep the final "
                                        "text only. Empty replies count as wrong: Qwen 20, Gemma 3."),
        ("Gemini", "thinking_budget=128 does not bind: 253 thinking tokens a call on the first job, about 200 on "
                   "the redo. Every row is the native Google route; the earlier OpenRouter run in "
                   "MMLU_Gemini_Flash3.5lite_OpenRouter, with 2,188 rows empty after its balance ran out, is a "
                   "record, not this column."),
        ("Deepseek", "The deepseek-reasoner alias; which model answered is not confirmed. Its runner scored with ==; "
                     "the job's deepseek_rescore.py overwrote that with the 5-case matcher."),
    ],
    "tempo_notes": [
        ("Llama", "Blank: MMLU_Llama has a runner and an empty overall CSV and never produced rows. Llama was never "
                  "among the selected models."),
        ("Other columns", "The XAI, Gemini-2.5-Flash and GPT-4o-mini columns carry their own runners' scores; no "
                          "uniform rescore has been run on them."),
    ],
}
