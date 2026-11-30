#!/usr/bin/env python3
"""Offline test of sample10_report.py on fixtures whose right answers are worked out by hand below.

    /opt/miniconda3/bin/python3 .claude/scripts/test_sample10_report.py

No network, nothing written outside a temporary directory. The scorers are the real cores of this
repository (imported by the script), so a drift expectation also pins their verdict on a plain
`Final Answer: (B)`. The WP7 reviewer's fixtures (scratchpad rev_wp7/tools/fixtures.py) import
A0, A3, B5, write_json, write_jsonl and run from here — keep those names.

Fixture A — bbh, sample5, fraction 0.05, two strata whose N/n is NOT 1/fraction (= 20):
    alpha N=30 n=2 (x15), beta N=20 n=1 (x20). gpt-5.6-luna at $0.20 / $1.20 per M.
      a0 billed 1000/500  -> $0.000800, score 1, marker, 1 attempt, 2 s
      a3 billed 2000/10   -> $0.000412, score 0, marker, 2 attempts (answered call 1000/10), 4 s
      b5 billed 500/1000  -> $0.001300, score 1, NO marker, 1 attempt, 6 s
    sample $ = 0.002512; est full $ = 15 x 0.001212 + 20 x 0.0013 = 0.04418
      (a flat x20 would say 0.05024, a pooled 50/3 would say 0.041867)
    accuracy, macro over strata = (0.5 + 1.0) / 2 = 0.75 (pooled would be 0.70, raw 2/3)
    bootstrap: alpha resamples to {1,1}, {1,0}, {0,0} at p .25/.5/.25, so acc CI = (0.5, 1.0) and
      est $ CI = (15 x 0.000824 + 0.026, 15 x 0.0016 + 0.026) = (0.03836, 0.05)
    $ per 1k correct = 1000 x 0.04418 / (15 + 20) = 1.262286
    tokens (billed) 15 x 3000 + 20 x 500 = 55000 in, 15 x 510 + 20 x 1000 = 27650 out;
      calls 15 x 3 + 20 = 65; call-hours (15 x 6 + 20 x 6) / 3600 = 0.058333
    usage_criteria on the answered call: output mean (500+10+1000)/3 = 503.3, p95 1000, reasoning 100,
      wrong/right 10/750 = 0.01, latency p50 4.0 p95 6.0, parse_ok 1.0, has_marker 2/3, retried 1/3
    a shard file beside the merged one, holding the same response, is ignored (else: duplicates)
    drift vs results/ (legacy strings): idx "0" answers (B) -> rescored 0 although it stores "1";
      the a3 row has no idx and matches on question text, answers (B) -> 1; beta has no row for 5.
      matched 2, unmatched 1 {"no row": 1}, unscored 0, acc 0.5 vs 0.5, one discordant pair each way
    EMPTY STRATUM (review must-fix 1): the Gemini folder has alpha's two rows and none in beta. At
      Gemini's $0.30 / $2.50 its sample $ is 0.00155 + 0.000625 = 0.002175, but nothing benchmark-level
      is computed — est $ (which would be 15 x 0.002175 = 0.032625, beta's share silently dropped),
      $/1k correct, totals, the macro (0.5, over alpha alone): blank, the status naming "beta (N=20)",
      the printed line showing "—".
    refused, never guessed: an unpriced folder, rows naming another model than the price label, a row
      outside the sample, a duplicate row; pending: a folder with an empty results_sample5/.

Fixture B — DocVQA, pooled: x N=10 n=2 (scores 1, 0; ANLS 1.0, 0.5), y N=3 n=1 (1; 0.8).
    acc = (5 x 1 + 3 x 1) / 13 = 0.615385 (macro would be 0.75); ANLS = (5 x 1.5 + 3 x 0.8) / 13 = 0.761538
    each row 100/100 tokens -> $0.00014; est full $ = 13 x 0.00014 = 0.00182. No full run -> a drift note.

Fixture C — NegotiationToM, rows as WP6's core writes them (no billed_*; own tokens + prior_*;
    n_attempts counts every request), run_config.json naming deepseek-flash@deepseek and sample5's md5.
    Dialogues 1-1, 1-2 (negotiation 1), 2-1 (negotiation 2). The label is SAMPLE_PRICE's
    (NEG_Deepseek, sample5): FOLDER_PRICE no longer carries the Deepseek folders (review item 5).
    desire N=30 r=3 (x10): d1 em 1, d2 em 0 (+ prior 1000 prompt tokens, 2 prior attempts), d3 unannotated
    intention N=20 r=3 (x20/3): i1 match, i2 match, i3 not. Deepseek off-peak (a Saturday): $0.15 / $0.60.
      rows 1000/1000 -> $0.00075; d2 adds $0.00015. est $ = 10 x 0.0024 + 20/3 x 0.00225 = 0.039
      calls: d1 makes 2 requests and is a cut_retry row — NegotiationToM's n_attempts already counts
      the stage, so 2, not 3: desire 2 + 3 + 1 = 6 (x10), intention 3 (x20/3) -> 80
    acc pooled = (10 x 1 + 20/3 x 2) / (10 x 2 + 20/3 x 3) = 0.583333; desire 0.5, intention 0.666667
    bootstrap over negotiations: {1,1} -> 0.7, {1,2} -> 0.583, {2,2} -> 0.0, so CI = (0.0, 0.7)
    drift vs results/<task>/*_all.jsonl: pairs d1 (1,0) d2 (0,0) i1 (1,1) i2 (1,0) i3 (0,0):
      0.6 vs 0.2, sample-only 2, full-only 0, McNemar p = 0.5; d3 unscored -> 5 + 0 + 1 = 6 rows
    NEG_Gemma_DeepInfra (review must-fix 2): run_config.json says gemma@deepinfra, the rows' served_model
      says Qwen -> refused. NEG_Qwen_DeepInfra (item 3): run_config.json names a CutRetry runner (its
      runner_config has forced_answer) and the rows carry NO cut_retry_runner, so only the runner the
      report passes to neg_eval_core.sample_row_done can make the `length` row unfinished; seeds 42 and
      7 -> one_config 0; a forced answer that reasoned again -> named by the core's forced_odd (exit 2).

Fixture E — EmoBench, sample10, EA/A N=50 n=2 (x25), EU/B N=28 n=1 (x28), qwen on DeepInfra:
    every row parses; EA q2 answered "(D)" (answer_text None), EU q1 cause "Option C" (cause_answer_text
    None) -> off_format_rows 2, format_ok_rate (3 - 2) / 3 = 0.333333 beside parse_ok 1.0 (item 9).
    acc pooled = 25 x 1 / (25 x 2 + 28) = 0.320513; EA 0.5, EU 0.0. Each row 100/10 tokens ->
      $0.0000115 (Together $0.0000195): est $ 78 x 0.0000115 = 0.000897, at Together's 0.001521.
    drift vs EMO_Qwen/results: EA q2's full-run row has no `answer` -> unscored, not 0 (item 4);
      pairs EA q1 (1,1), EU q1 (0,1): 0.5 vs 1.0, full-only 1, p = 1.0; 2 + 0 + 1 = 3 rows.

Fixture F — edges: a stale MMLU merge (its shard holds a row the merged file lacks) -> refused (item 8),
    and one whose merged row has the shard's response but not its bill -> refused; a bbh forced answer at
    its cap -> named (exit 2, by bbh's forced_reasoned composition); NEG run_config.json naming route
    `together` -> refused; another sample's md5 -> refused (must-fix 2); a non-CutRetry Gemma run's
    `length` row -> done, not unfinished; a smoke with neither run_config.json nor cut_retry_runner ->
    refused; --bench without --out -> refused by argparse, exit 2 (item 7).

Fixture G — NegotiationToM runner checks: a runner_config with no route -> refused; a row recording
    cut_retry_runner=False under a CutRetry run_config.json -> refused.

Fixture D — --project: smoke_sample10 rows for a sample5 target, gamma N=7 n=1 added.
    GPT alpha smoke $0.0008, $0.0004 (mean 0.0006), gamma $0.0012, beta none -> pooled mean 0.0008
      sample = 2 x 0.0006 + 0.0008 + 0.0012 = 0.0032; full = 30 x 0.0006 + 20 x 0.0008 + 7 x 0.0012 = 0.0424
    Qwen has smoke_sample5 (one row, $0.00025, provider says the same) and smoke_sample10 (two rows at
      $0.0002 that must be ignored): sample 4 x 0.00025 = 0.001, full 57 x 0.00025 = 0.01425
    Deepseek (item 6): one row 1000/1000 run off-peak. At the PEAK rate ($0.30/$1.20) it costs $0.0015:
      sample 4 x 0.0015 = 0.006, full 57 x 0.0015 = 0.0855; off-peak beside it 0.003 and 0.04275.
    NegotiationToM smoke with no run_config.json but cut_retry_runner on every row (as the real smoke
      rows now carry): projected, the runner taken from the rows, flagged "route unverified".
"""
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import criteria_report as cr  # noqa: E402
import sample10_report as sr  # noqa: E402

FAILS = []
CHECKS = [0]


def check(name, got, want, tol=1e-6):
    CHECKS[0] += 1
    if isinstance(want, float):
        ok = got not in (None, "") and abs(float(got) - want) <= tol
    else:
        ok = str(got) == str(want)
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))
    if not ok:
        FAILS.append(name)


def check_true(name, cond, detail=""):
    CHECKS[0] += 1
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{(': ' + detail) if detail else ''}")
    if not cond:
        FAILS.append(name)


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle)


def md5_of(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


GPT = {"model": "gpt-5.6-luna", "route": "openai", "params": {"seed": 42}}
GEMINI = {"model": "google/gemini-3.5-flash-lite", "route": "openrouter", "params": {"seed": 42}}
QWEN = {"model": "Qwen/Qwen3.5-9B", "route": "deepinfra", "params": {"seed": 42}}
SEEK = {"model": "deepseek-flash", "route": "deepseek", "params": {"seed": 42}}


def bbh_row(idx, task, q, gold, resp, score, marker, pt, ct, bpt, bct, lat, n_att, rt=None, config=GPT, **kw):
    return dict({"idx": idx, "task": task, "question": q, "gold_answer": gold, "model_response": resp,
                 "has_marker": marker, "parse_ok": True, "score": score, "failed": 0,
                 "prompt_tokens": pt, "completion_tokens": ct, "reasoning_tokens": rt, "latency_s": lat,
                 "finish_reason": "stop", "n_attempts": n_att, "served_model": config["model"],
                 "billed_prompt_tokens": bpt, "billed_completion_tokens": bct, "billed_reasoning_tokens": rt,
                 "billed_cost": None, "billed_estimated_cost": None, "attempts_without_usage": 0,
                 "sample": "sample5", "ts": "2026-11-30T12:00:00", "config": config}, **kw)


Q0, Q3, Q5 = "Q0 Options: (A) x (B) y", "Q3 Options: (A) x (B) y", "Q5 is it true?"
A0 = bbh_row(0, "alpha", Q0, "(A)", "Step.\nFinal Answer: (A)", 1, True, 1000, 500, 1000, 500, 2.0, 1, rt=100)
A3 = bbh_row(3, "alpha", Q3, "(B)", "Final Answer: (A)", 0, True, 1000, 10, 2000, 10, 4.0, 2)
B5 = bbh_row(5, "beta", Q5, "True", "True", 1, False, 500, 1000, 500, 1000, 6.0, 1)

GOLD = {"High": "Food", "Medium": "Water", "Low": "Firewood"}
UNANN = {"High": "None", "Medium": "None", "Low": "None"}
HIT, MISS = [0, 1, 0], [1, 0, 0]


def neg_row(uid, dialogue, served="deepseek-flash", **kw):
    """A row as WP6's sample core writes it: no billed_*, prior_* present, n_attempts every request."""
    return dict({"uid": uid, "dialogue_id": dialogue, "raw_response": "{\"x\": 1}", "parse_ok": True,
                 "prompt_tokens": 1000, "completion_tokens": 1000, "reasoning_tokens": 0, "latency_s": 1.0,
                 "finish_reason": "stop", "n_attempts": 1, "served_model": served,
                 "attempts_without_usage": 0, "billed_estimated_cost": None, "cut_retry": False,
                 "forced_answer": False, "prior_failed_runs": 0, "prior_n_attempts": None,
                 "prior_prompt_tokens": None, "prior_completion_tokens": None, "failed": 0,
                 "ts": "2026-11-28T12:00:00", "sample": "sample5", "seed": 42}, **kw)


def intention(uid, dialogue, pred=HIT, **kw):
    return neg_row(uid, dialogue, gold_bitmask=HIT, pred_bitmask=pred, pred_intents=["b"], **kw)


def neg_spec(neg):
    path = os.path.join(neg, "sample5.json")
    write_json(path, {"fraction": 0.05, "dialogue_ids": ["1-1", "1-2", "2-1"],
                      "rows_per_task": {"desire": 3, "intention": 3},
                      "full_rows_per_task": {"desire": 30, "intention": 20}})
    return md5_of(path)


CUT = {"prompt": "retry", "when": "the first call ends at length"}
FORCED = {"prompt": "answer now", "max_tokens": 4096}


def run_config(md5, model, route, cut_retry):
    """As neg_eval_core writes it; a CutRetry runner's runner_config carries cut_retry and forced_answer."""
    runner = {"route": route} if route else {}
    if cut_retry:
        runner.update(cut_retry=CUT, forced_answer=FORCED)
    return {"tag": "sample5", "subsample_md5": md5, "model": model, "runner_config": runner}


def build_report_fixture(root):
    bbh = os.path.join(root, "Tasks_benchmarks", "bbh")
    write_json(os.path.join(bbh, "sample5.json"), {
        "benchmark": "bbh", "seed": 1, "fraction": 0.05, "total_N": 50, "total_n": 3,
        "strata": {"alpha": {"N": 30, "n": 2, "ids": [0, 3]}, "beta": {"N": 20, "n": 1, "ids": [5]}}})
    gpt = os.path.join(bbh, "BBH_GPT_5.6_Luna")
    write_jsonl(os.path.join(gpt, "results_sample5", "alpha", "gpt-5_6-luna.jsonl"), [A0, A3])
    write_jsonl(os.path.join(gpt, "results_sample5", "alpha", "gpt-5_6-luna_shard0of2.jsonl"), [A0])
    write_jsonl(os.path.join(gpt, "results_sample5", "beta", "gpt-5_6-luna.jsonl"), [B5])
    # the legacy full run: strings everywhere, one row without idx, one stored score that is wrong
    write_jsonl(os.path.join(gpt, "results", "alpha", "gpt-5_6-luna.jsonl"), [
        {"idx": "0", "question": Q0, "gold_answer": "(A)", "model_response": "Final Answer: (B)", "score": "1"},
        {"question": Q3, "gold_answer": "(B)", "model_response": "Final Answer: (B)", "score": "0"},
        {"idx": "7", "question": "Q7", "gold_answer": "(A)", "model_response": "Final Answer: (A)", "score": "1"}])
    write_jsonl(os.path.join(gpt, "results", "beta", "gpt-5_6-luna.jsonl"), [
        {"idx": "9", "question": "Q9", "gold_answer": "False", "model_response": "False", "score": "1"}])
    # an empty stratum: beta has no rows
    write_jsonl(os.path.join(bbh, "BBH_Gemini_Flash3.5lite_OpenRouter", "results_sample5", "alpha", "g.jsonl"),
                [dict(A0, config=GEMINI, served_model=GEMINI["model"]), dict(A3, config=GEMINI, served_model=GEMINI["model"])])
    # the refusals
    write_jsonl(os.path.join(bbh, "BBH_Unpriced", "results_sample5", "alpha", "x.jsonl"), [A0])
    write_jsonl(os.path.join(bbh, "BBH_Gemma_DeepInfra", "results_sample5", "alpha", "x.jsonl"),
                [dict(A0, config=QWEN, served_model="Qwen/Qwen3.5-9B")])
    write_jsonl(os.path.join(bbh, "BBH_Qwen_DeepInfra", "results_sample5", "alpha", "x.jsonl"),
                [dict(A0, config=QWEN, served_model="Qwen/Qwen3.5-9B"),
                 dict(A0, idx=9, config=QWEN, served_model="Qwen/Qwen3.5-9B")])
    write_jsonl(os.path.join(bbh, "BBH_Deepseek", "results_sample5", "alpha", "x.jsonl"),
                [dict(A0, config=SEEK), dict(A0, config=SEEK)])
    os.makedirs(os.path.join(bbh, "BBH_Empty", "results_sample5"))

    doc = os.path.join(root, "Tasks_benchmarks", "DocVQA")
    write_json(os.path.join(doc, "sample5.json"), {
        "benchmark": "DocVQA", "fraction": 0.05,
        "strata": {"x": {"N": 10, "n": 2, "ids": ["101", "102"]}, "y": {"N": 3, "n": 1, "ids": ["201"]}}})

    def drow(qid, stratum, score, anls):
        return {"questionId": qid, "stratum": stratum, "question": f"q{qid}", "gold_answers": '["a"]',
                "model_response": "Final Answer: a", "score": score, "anls": anls, "parse_ok": True,
                "has_marker": True, "empty": 0, "error": None, "prompt_tokens": 100, "completion_tokens": 100,
                "reasoning_tokens": 0, "latency_s": 1.0, "finish_reason": "stop", "n_attempts": 1,
                "served_model": "gpt-5.6-luna", "billed_prompt_tokens": 100, "billed_completion_tokens": 100,
                "billed_reasoning_tokens": 0, "attempts_without_usage": 0, "sample": "sample5",
                "ts": "2026-11-30T12:00:00", "config": GPT}
    write_jsonl(os.path.join(doc, "DOCVQA_GPT_5.6_Luna", "results_sample5", "gpt-5_6-luna.jsonl"),
                [drow("101", "x", 1, 1.0), drow("102", "x", 0, 0.5), drow("201", "y", 1, 0.8)])

    neg = os.path.join(root, "Interpersonal_processes_benchmarks", "NegotiationToM")
    md5 = neg_spec(neg)
    folder = os.path.join(neg, "NEG_Deepseek")
    write_json(os.path.join(folder, "results_sample5", "run_config.json"), run_config(md5, "deepseek-flash", "deepseek", True))
    write_jsonl(os.path.join(folder, "results_sample5", "desire", "deepseek-flash.jsonl"), [
        neg_row("1-1_agent_1_desire", "1-1", gold_desire=GOLD, desire_em=1, n_attempts=2, cut_retry=True),
        neg_row("1-2_agent_1_desire", "1-2", gold_desire=GOLD, desire_em=0, prior_prompt_tokens=1000,
                prior_completion_tokens=0, prior_n_attempts=2, prior_failed_runs=1),
        neg_row("2-1_agent_1_desire", "2-1", gold_desire=UNANN, desire_em=0)])
    write_jsonl(os.path.join(folder, "results_sample5", "intention", "deepseek-flash.jsonl"), [
        intention("1-1_utt1_intention", "1-1"), intention("1-2_utt1_intention", "1-2"),
        intention("2-1_utt1_intention", "2-1", pred=MISS)])
    write_jsonl(os.path.join(folder, "results", "desire", "deepseek-reasoner_all.jsonl"), [
        {"uid": "1-1_agent_1_desire", "gold_desire": GOLD, "desire_em": 0, "parse_ok": True},
        {"uid": "1-2_agent_1_desire", "gold_desire": GOLD, "desire_em": 0, "parse_ok": True},
        {"uid": "2-1_agent_1_desire", "gold_desire": UNANN, "desire_em": 0, "parse_ok": True}])
    write_jsonl(os.path.join(folder, "results", "intention", "deepseek-reasoner_all.jsonl"), [
        {"uid": "1-1_utt1_intention", "gold_bitmask": HIT, "pred_bitmask": HIT, "pred_intents": ["b"], "parse_ok": True},
        {"uid": "1-2_utt1_intention", "gold_bitmask": HIT, "pred_bitmask": MISS, "pred_intents": ["a"], "parse_ok": True},
        {"uid": "2-1_utt1_intention", "gold_bitmask": HIT, "pred_bitmask": MISS, "pred_intents": ["a"], "parse_ok": True}])
    # must-fix 2: run_config.json says Gemma, the rows say Qwen served them
    gemma = os.path.join(neg, "NEG_Gemma_DeepInfra", "results_sample5")
    write_json(os.path.join(gemma, "run_config.json"), run_config(md5, "google/gemma-4-31B-it", "deepinfra", False))
    write_jsonl(os.path.join(gemma, "intention", "x.jsonl"), [
        intention("1-1_utt1_intention", "1-1", served="Qwen/Qwen3.5-9B")])
    # item 3: two seeds; a `length` row with no forced answer, unfinished because run_config.json names a
    # CutRetry runner — the rows themselves carry no cut_retry_runner, so only run_config.json can say;
    # and a forced answer that reasoned again (the runner's exit 2)
    qwen = os.path.join(neg, "NEG_Qwen_DeepInfra", "results_sample5")
    write_json(os.path.join(qwen, "run_config.json"), run_config(md5, "Qwen/Qwen3.5-9B", "deepinfra", True))
    write_jsonl(os.path.join(qwen, "intention", "x.jsonl"), [
        intention("1-1_utt1_intention", "1-1", served="Qwen/Qwen3.5-9B"),
        intention("1-2_utt1_intention", "1-2", served="Qwen/Qwen3.5-9B", seed=7, finish_reason="length"),
        intention("2-1_utt1_intention", "2-1", served="Qwen/Qwen3.5-9B", forced_answer=True,
                  forced_reasoning_chars=12)])

    emo = os.path.join(root, "Interpersonal_processes_benchmarks", "EmoBench")
    write_json(os.path.join(emo, "sample10.json"), {"fraction": 0.1, "strata": {
        "EA/A": {"N": 50, "n": 2, "ids": ["1", "2"]}, "EU/B": {"N": 28, "n": 1, "ids": ["1"]}}})

    def erow(qid, task, stratum, score, **kw):
        return dict({"qid": qid, "task": task, "stratum": stratum, "parse_ok": True, "failed": False,
                     "score": score, "model_response": "{\"answer\": \"A\"}", "prompt_tokens": 100,
                     "completion_tokens": 10, "reasoning_tokens": None, "latency_s": 1.0, "finish_reason": "stop",
                     "n_attempts": 1, "served_model": "Qwen/Qwen3.5-9B", "billed_prompt_tokens": 100,
                     "billed_completion_tokens": 10, "billed_reasoning_tokens": None, "billed_cost": None,
                     "billed_estimated_cost": 1.15e-05, "attempts_without_usage": 0, "sample": "sample10",
                     "ts": "2026-11-30T12:00:00", "config": QWEN}, **kw)
    sample = os.path.join(emo, "EMO_Qwen_DeepInfra", "results_sample10")
    write_jsonl(os.path.join(sample, "EA", "Qwen-Qwen3_5-9B_en.jsonl"), [
        erow("1", "EA", "EA/A", 1, label="A", answer="A", answer_text="option A"),
        erow("2", "EA", "EA/A", 0, label="B", answer="(D)", answer_text=None)])
    write_jsonl(os.path.join(sample, "EU", "Qwen-Qwen3_5-9B_en.jsonl"), [
        erow("1", "EU", "EU/B", 0, emo_label="A", emo_answer="A", cause_label="C", cause_answer="Option C",
             emo_answer_text="joy", cause_answer_text=None)])
    full = os.path.join(emo, "EMO_Qwen", "results")
    write_jsonl(os.path.join(full, "EA", "Qwen-Qwen3_5-9B_en.jsonl"), [
        {"qid": "1", "label": "A", "answer": "A", "model_response": "x"},
        {"qid": "2", "label": "B", "model_response": "unparseable"}])
    write_jsonl(os.path.join(full, "EU", "Qwen-Qwen3_5-9B_en.jsonl"), [
        {"qid": "1", "emo_label": "A", "emo_answer": "A", "cause_label": "C", "cause_answer": "C", "model_response": "x"}])


def build_edge_fixture(root):
    mmlu = os.path.join(root, "Tasks_benchmarks", "mmlu")
    write_json(os.path.join(mmlu, "sample5.json"), {"fraction": 0.05, "strata": {
        "Management": {"N": 100, "n": 2, "ids": [1, 2]}}})
    d = os.path.join(mmlu, "MMLU_GPT_5.6_Luna", "results_sample5", "Management")
    write_jsonl(os.path.join(d, "g.jsonl"), [dict(A0, idx=1)])
    write_jsonl(os.path.join(d, "g_shard0of2.jsonl"), [dict(A0, idx=1)])
    write_jsonl(os.path.join(d, "g_shard1of2.jsonl"), [dict(A0, idx=2)])       # after the merge
    # same response, another bill: the row was re-called after the merge and answered alike
    d = os.path.join(mmlu, "MMLU_Qwen_DeepInfra", "results_sample5", "Management")
    q = dict(A0, idx=1, config=QWEN, served_model="Qwen/Qwen3.5-9B")
    write_jsonl(os.path.join(d, "q.jsonl"), [q, dict(q, idx=2)])
    write_jsonl(os.path.join(d, "q_shard0of2.jsonl"), [dict(q, billed_prompt_tokens=3000, prior_n_attempts=1)])
    write_jsonl(os.path.join(d, "q_shard1of2.jsonl"), [dict(q, idx=2)])
    bbh = os.path.join(root, "Tasks_benchmarks", "bbh")
    write_json(os.path.join(bbh, "sample5.json"), {"fraction": 0.05, "strata": {"alpha": {"N": 30, "n": 2, "ids": [0, 3]}}})
    write_jsonl(os.path.join(bbh, "BBH_Qwen_DeepInfra", "results_sample5", "alpha", "q.jsonl"), [
        dict(A0, config=dict(QWEN, forced_answer=FORCED), served_model="Qwen/Qwen3.5-9B"),
        dict(A3, config=dict(QWEN, forced_answer=FORCED), served_model="Qwen/Qwen3.5-9B", forced_answer=True,
             finish_reason="length")])                                    # a forced answer at its cap
    neg = os.path.join(root, "Interpersonal_processes_benchmarks", "NegotiationToM")
    md5 = neg_spec(neg)
    qwen = os.path.join(neg, "NEG_Qwen_DeepInfra", "results_sample5")
    write_json(os.path.join(qwen, "run_config.json"), run_config(md5, "Qwen/Qwen3.5-9B", "together", True))
    write_jsonl(os.path.join(qwen, "intention", "x.jsonl"), [intention("1-1_utt1_intention", "1-1", served="Qwen/Qwen3.5-9B")])
    seek = os.path.join(neg, "NEG_Deepseek", "results_sample5")
    write_json(os.path.join(seek, "run_config.json"), run_config("0" * 32, "deepseek-flash", "deepseek", True))
    write_jsonl(os.path.join(seek, "intention", "x.jsonl"), [intention("1-1_utt1_intention", "1-1")])
    # not a CutRetry runner: a `length` row is done (its row agrees: cut_retry_runner False)
    gemma = os.path.join(neg, "NEG_Gemma_DeepInfra", "results_sample5")
    write_json(os.path.join(gemma, "run_config.json"), run_config(md5, "google/gemma-4-31B-it", "deepinfra", False))
    write_jsonl(os.path.join(gemma, "intention", "x.jsonl"), [
        intention("1-1_utt1_intention", "1-1", served="google/gemma-4-31B-it", finish_reason="length",
                  cut_retry_runner=False)])
    # a smoke with neither run_config.json nor cut_retry_runner on its rows
    write_jsonl(os.path.join(neg, "NEG_Gemma_DeepInfra", "smoke_sample5", "intention", "x.jsonl"), [
        intention("1-1_utt1_intention", "1-1", served="google/gemma-4-31B-it", sample="smoke-sample5")])


def build_runner_fixture(root):
    """A route-less runner_config, and rows recording another runner than run_config.json."""
    neg = os.path.join(root, "Interpersonal_processes_benchmarks", "NegotiationToM")
    md5 = neg_spec(neg)
    seek = os.path.join(neg, "NEG_Deepseek", "results_sample5")
    write_json(os.path.join(seek, "run_config.json"), run_config(md5, "deepseek-flash", None, True))
    write_jsonl(os.path.join(seek, "intention", "x.jsonl"), [intention("1-1_utt1_intention", "1-1")])
    qwen = os.path.join(neg, "NEG_Qwen_DeepInfra", "results_sample5")
    write_json(os.path.join(qwen, "run_config.json"), run_config(md5, "Qwen/Qwen3.5-9B", "deepinfra", True))
    write_jsonl(os.path.join(qwen, "intention", "x.jsonl"), [
        intention("1-1_utt1_intention", "1-1", served="Qwen/Qwen3.5-9B", cut_retry_runner=False)])


def build_project_fixture(root):
    bbh = os.path.join(root, "Tasks_benchmarks", "bbh")
    write_json(os.path.join(bbh, "sample5.json"), {
        "benchmark": "bbh", "fraction": 0.05,
        "strata": {"alpha": {"N": 30, "n": 2, "ids": [0, 3]}, "beta": {"N": 20, "n": 1, "ids": [5]},
                   "gamma": {"N": 7, "n": 1, "ids": [1]}}})
    gpt = os.path.join(bbh, "BBH_GPT_5.6_Luna", "smoke_sample10")
    write_jsonl(os.path.join(gpt, "alpha", "gpt-5_6-luna.jsonl"), [
        bbh_row(0, "alpha", "q", "(A)", "Final Answer: (A)", 1, True, 1000, 500, 1000, 500, 1.0, 1, sample="sample10"),
        bbh_row(1, "alpha", "q", "(A)", "Final Answer: (A)", 1, True, 2000, 0, 2000, 0, 1.0, 1, sample="sample10")])
    write_jsonl(os.path.join(gpt, "gamma", "gpt-5_6-luna.jsonl"), [
        bbh_row(0, "gamma", "q", "(A)", "Final Answer: (A)", 1, True, 0, 1000, 0, 1000, 1.0, 1, sample="sample10")])
    qwen = os.path.join(bbh, "BBH_Qwen_DeepInfra")
    write_jsonl(os.path.join(qwen, "smoke_sample5", "alpha", "Qwen-Qwen3_5-9B.jsonl"), [
        bbh_row(0, "alpha", "q", "(A)", "Final Answer: (A)", 1, True, 1000, 1000, 1000, 1000, 1.0, 1,
                config=QWEN, billed_estimated_cost=0.00025)])
    write_jsonl(os.path.join(qwen, "smoke_sample10", "alpha", "Qwen-Qwen3_5-9B.jsonl"), [
        bbh_row(i, "alpha", "q", "(A)", "Final Answer: (A)", 1, True, 2000, 0, 2000, 0, 1.0, 1, config=QWEN,
                sample="sample10") for i in (0, 2)])
    write_jsonl(os.path.join(bbh, "BBH_Deepseek", "smoke_sample5", "alpha", "deepseek-flash.jsonl"), [
        bbh_row(0, "alpha", "q", "(A)", "Final Answer: (A)", 1, True, 1000, 1000, 1000, 1000, 1.0, 1, config=SEEK,
                ts="2026-11-28T12:00:00")])
    neg = os.path.join(root, "Interpersonal_processes_benchmarks", "NegotiationToM")
    neg_spec(neg)
    write_jsonl(os.path.join(neg, "NEG_Qwen_DeepInfra", "smoke_sample5", "intention", "x.jsonl"), [
        intention("1-1_utt1_intention", "1-1", served="Qwen/Qwen3.5-9B", sample="smoke-sample5",
                  cut_retry_runner=True)])


def run(argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = sr.main(argv)
    return code, buf.getvalue()


def read_csv(path):
    with open(path, encoding="utf-8") as handle:
        return {(r["benchmark"], r["folder"]): r for r in csv.DictReader(handle)}


def main():
    print("== price tables")
    check_true("every FOLDER_PRICE and SAMPLE_PRICE label is in PRICES",
               all(label in cr.PRICES for label in list(cr.FOLDER_PRICE.values()) + list(sr.SAMPLE_PRICE.values())))
    check("qwen3.5-9b@deepinfra price", cr.PRICES["qwen3.5-9b@deepinfra"][0], (0.10, 0.15))
    check("its source names its own date", sr.price_source("qwen3.5-9b@deepinfra").endswith("read 2026-11-30"), True)
    check_true("no Deepseek folder in FOLDER_PRICE (their results/ is deepseek-reasoner)",
               not [f for f in cr.FOLDER_PRICE if "Deepseek" in f])
    check("DeepSeek peak / off-peak read off its price function", sr.price_extremes("deepseek-flash@deepseek"),
          ((0.30, 1.20), (0.15, 0.60)))

    with tempfile.TemporaryDirectory() as root:
        build_report_fixture(root)
        out = os.path.join(root, "est.csv")
        code, text = run(["--root", root, "--out", out])
        cells = read_csv(out)

        print("== A · bbh, macro, N/n of 15 and 20")
        c = cells[("bbh", "BBH_GPT_5.6_Luna")]
        check("status", c["status"], "ok")
        check("sample / fraction / rows", (c["sample"], c["fraction"], c["rows"], c["n_sample"], c["N_total"]),
              ("sample5", "0.05", "3", "3", "50"))
        check("cost basis", c["cost_basis"], sr.LEDGER)
        check("sample $", c["sample_cost_usd"], 0.002512)
        check("est full $ (per stratum, not x20)", c["est_full_cost_usd"], 0.04418)
        check("est full $ CI lo", c["est_full_cost_ci_lo"], 0.03836)
        check("est full $ CI hi", c["est_full_cost_ci_hi"], 0.05)
        check("acc macro", c["acc_est"], 0.75)
        check("acc CI", (float(c["acc_ci_lo"]), float(c["acc_ci_hi"])), (0.5, 1.0))
        check("$ per 1k correct", c["usd_per_1k_correct_est"], 1.262286)
        check("est billed tokens", (c["est_full_prompt_tokens"], c["est_full_completion_tokens"]), ("55000", "27650"))
        check("est calls", c["est_full_calls"], "65")
        check("est call-hours", c["est_full_call_hours"], 0.058333)
        check("output tokens mean / p95", (c["output_tokens_mean"], c["output_tokens_p95"]), ("503.3", "1000"))
        check("reasoning tokens mean (mean of int 100, as usage_criteria returns it)", c["reasoning_tokens_mean"], "100")
        check("wrong over right", c["wrong_over_right_tokens"], 0.01)
        check("latency p50 / p95", (c["latency_p50_s"], c["latency_p95_s"]), ("4.0", "6.0"))
        check("parse_ok rate", c["parse_ok_rate"], 1.0)
        check("has_marker rate beside it, as format_ok", (c["has_marker_rate"], c["format_ok_rate"]),
              ("0.666667", "0.666667"))
        check("retried row rate", c["retried_row_rate"], 0.3333)
        check("failed / truncation", (c["failed_rate"], c["truncation_rate"]), ("0.0", "0.0"))
        check("one config", c["one_config"], "1")
        check("price source", c["price_source"], "model-parameters.md; OpenRouter agrees, read 2026-10-12")
        check("no provider dollars on GPT rows", c["provider_usd_rows"], "0")
        check("drift matched / unmatched / unscored",
              (c["drift_matched"], c["drift_unmatched"], c["drift_unmatched_why"], c["drift_unscored"]),
              ("2", "1", '{"no row": 1}', "0"))
        check("drift acc sample / full", (c["drift_acc_sample"], c["drift_acc_full"], c["drift_diff"]),
              ("0.5", "0.5", "0.0"))
        check("drift discordant pairs", (c["drift_sample_only"], c["drift_full_only"], c["drift_mcnemar_p"]),
              ("1", "1", "1.0"))

        print("== A · an empty stratum (review must-fix 1)")
        c = cells[("bbh", "BBH_Gemini_Flash3.5lite_OpenRouter")]
        check("status names the empty stratum", c["status"],
              "partial: strata with no rows, so no benchmark-level estimate: beta (N=20); 1 sample rows missing")
        check("strata_empty / names", (c["strata_empty"], c["strata_empty_names"]), ("1", "beta"))
        check("sample $ is still the rows' own, at Gemini's price", c["sample_cost_usd"], 0.002175)
        for key in sr.BENCHMARK_LEVEL:
            if key != "est_full_cost_alt_usd":
                check(f"{key} blank, not computed over alpha alone", c[key], "")
        line = next(x for x in text.splitlines() if "BBH_Gemini_Flash3.5lite_OpenRouter" in x and "sample5" in x)
        check_true("printed line shows no estimate", "0.03" not in line and "— [—-—]" in line, line.strip())
        check_true("printed summary names the empty stratum", "beta (N=20)" in text)

        print("== A · refusals")
        check("Unpriced refused", cells[("bbh", "BBH_Unpriced")]["status"],
              "refused: BBH_Unpriced has no price label for ['sample5'] — add it to SAMPLE_PRICE or "
              "criteria_report.FOLDER_PRICE with where it was read")
        check("other model refused", cells[("bbh", "BBH_Gemma_DeepInfra")]["status"],
              "refused: rows or run_config name ['qwen3.5-9b@deepinfra'], the price label is gemma-4-31b-it@deepinfra")
        check("row outside the sample refused", cells[("bbh", "BBH_Qwen_DeepInfra")]["status"],
              "refused: 1 rows are not in sample5 (e.g. ('alpha', 9))")
        check("duplicate refused", cells[("bbh", "BBH_Deepseek")]["status"],
              "refused: 1 duplicate rows (e.g. ('alpha', 0)) — the merge is not clean")
        check("empty directory pending", cells[("bbh", "BBH_Empty")]["status"], "pending: no rows yet")
        check("exit 1 when a cell is refused", code, 1)
        check_true("summary says ESTIMATE", "ESTIMATE" in text)
        check_true("summary keeps tokens per family", "compare within one model family only" in text)

        print("== B · DocVQA, pooled, ANLS")
        c = cells[("DocVQA", "DOCVQA_GPT_5.6_Luna")]
        check("status", c["status"], "ok")
        check("acc pooled", c["acc_est"], 0.615385)
        check("ANLS pooled", c["anls_est"], 0.761538)
        check("est full $", c["est_full_cost_usd"], 0.00182)
        check("drift note when the full run is absent", c["drift_note"], "DOCVQA_GPT_5.6_Luna/results not found")

        print("== C · NegotiationToM, own tokens + prior_*, clustered bootstrap")
        c = cells[("NegotiationToM", "NEG_Deepseek")]
        check("status", c["status"], "ok")
        check("label from SAMPLE_PRICE", c["price_label"], "deepseek-flash@deepseek")
        check("served_model and run_config checked, nothing unverified", c["price_note"], "")
        check("cost basis", c["cost_basis"], sr.OWN_PRIOR)
        check("sample $ (prior tokens included)", c["sample_cost_usd"], 0.00465)
        check("est full $", c["est_full_cost_usd"], 0.039)
        check("est calls (n_attempts counts every request)", c["est_full_calls"], "80")
        check("acc pooled", c["acc_est"], 0.583333)
        check("acc per task", json.loads(c["acc_by_task_est"]), {"desire": 0.5, "intention": 0.6667})
        check("acc CI over negotiations", (float(c["acc_ci_lo"]), float(c["acc_ci_hi"])), (0.0, 0.7))
        check("scored rows (unannotated dropped)", c["scored_rows"], "5")
        check("truncation counts the cut_retry row", c["truncation_rate"], 0.1667)
        check("one config: one seed, run_config.json present", c["one_config"], "1")
        check("drift", (c["drift_matched"], c["drift_acc_sample"], c["drift_acc_full"], c["drift_diff"]),
              ("5", "0.6", "0.2", "0.4"))
        check("drift McNemar", (c["drift_sample_only"], c["drift_full_only"], c["drift_mcnemar_p"]), ("2", "0", "0.5"))
        check("drift counts every row (item 4)", (c["drift_unmatched"], c["drift_unscored"], c["drift_unscored_why"]),
              ("0", "1", '{"sample row unscored": 1}'))
        c = cells[("NegotiationToM", "NEG_Gemma_DeepInfra")]
        check("rows served by another model than run_config's: refused (must-fix 2)", c["status"],
              "refused: rows or run_config name ['qwen3.5-9b'], the price label is gemma-4-31b-it@deepinfra")
        c = cells[("NegotiationToM", "NEG_Qwen_DeepInfra")]
        check_true("the core's unfinished rule, run_config's runner passed explicitly, two seeds (item 3)",
                   "1 unfinished rows" in c["status"] and "rows under 2 configs" in c["status"], c["status"])
        check("one_config can fail on NegotiationToM", c["one_config"], "0")
        check_true("a forced answer that reasoned again is named (exit 2), by the core's forced_odd",
                   "1 forced answers filled their cap or reasoned again" in c["status"], c["status"])
        check("unfinished / forced-odd columns", (c["unfinished_rows"], c["forced_odd_rows"]), ("1", "1"))

        print("== E · EmoBench, format compliance and drift accounting")
        c = cells[("EmoBench", "EMO_Qwen_DeepInfra")]
        check("status", c["status"], "ok")
        check("parse_ok beside the off-format rows (item 9)", (c["parse_ok_rate"], c["off_format_rows"]), ("1.0", "2"))
        check("format_ok rate", c["format_ok_rate"], 0.333333)
        check("no has_marker on EmoBench", c["has_marker_rate"], "")
        check("acc pooled", c["acc_est"], 0.320513)
        check("acc per task", json.loads(c["acc_by_task_est"]), {"EA": 0.5, "EU": 0.0})
        check("est full $", c["est_full_cost_usd"], 0.000897)
        check("at Together's rate (D2)", c["est_full_cost_alt_usd"], 0.001521)
        check("provider check", (c["list_over_provider"], c["provider_usd_rows"]), ("1.0", "3"))
        check("drift: a full-run row with no answer is unscored, not 0",
              (c["drift_matched"], c["drift_unmatched"], c["drift_unscored"], c["drift_unscored_why"]),
              ("2", "0", "1", '{"full-run row has no parsed answer": 1}'))
        check("drift acc", (c["drift_acc_sample"], c["drift_acc_full"], c["drift_full_only"]), ("0.5", "1.0", "1"))

    with tempfile.TemporaryDirectory() as root:
        print("== F · edges")
        build_edge_fixture(root)
        out = os.path.join(root, "est.csv")
        code, text = run(["--root", root, "--out", out, "--no-drift"])
        cells = read_csv(out)
        check_true("a stale merge is refused (item 8)",
                   cells[("mmlu", "MMLU_GPT_5.6_Luna")]["status"].endswith(
                       "the merged file is stale — 1 shard rows absent, 0 with another response or bill; "
                       "rerun the merge"), cells[("mmlu", "MMLU_GPT_5.6_Luna")]["status"])
        check_true("a merge with the same response but another bill is stale too",
                   cells[("mmlu", "MMLU_Qwen_DeepInfra")]["status"].endswith(
                       "0 shard rows absent, 1 with another response or bill; rerun the merge"),
                   cells[("mmlu", "MMLU_Qwen_DeepInfra")]["status"])
        c = cells[("bbh", "BBH_Qwen_DeepInfra")]
        check_true("a forced answer at its cap is named on bbh too (exit 2, bbh's forced_reasoned rule)",
                   "1 forced answers filled their cap or reasoned again" in c["status"], c["status"])
        c = cells[("NegotiationToM", "NEG_Gemma_DeepInfra")]
        check("not a CutRetry runner (run_config.json): its length row is done", c["unfinished_rows"], "0")
        check_true("and no unfinished in its status", "unfinished" not in c["status"], c["status"])
        check("run_config route other than the label: refused",
              cells[("NegotiationToM", "NEG_Qwen_DeepInfra")]["status"],
              "refused: rows or run_config name ['run_config.json: Qwen/Qwen3.5-9B@together'], "
              "the price label is qwen3.5-9b@deepinfra")
        check_true("run_config md5 of another sample: refused",
                   cells[("NegotiationToM", "NEG_Deepseek")]["status"].startswith(
                       "refused: run_config.json's subsample md5 0000"),
                   cells[("NegotiationToM", "NEG_Deepseek")]["status"])
        err = io.StringIO()
        try:
            with redirect_stderr(err), redirect_stdout(io.StringIO()):
                sr.main(["--root", root, "--bench", "bbh"])
            exited = None
        except SystemExit as stop:
            exited = stop.code
        check("--bench without --out refused (item 7)", exited, 2)
        check_true("and the default CSV was not written", not os.path.exists(os.path.join(root, sr.DEFAULT_OUT)))
        code, text = run(["--root", root, "--project", "--bench", "NegotiationToM", "--out", os.path.join(root, "p.csv")])
        check("a smoke with no run_config.json and no cut_retry_runner on its rows: refused",
              read_csv(os.path.join(root, "p.csv"))[("NegotiationToM", "NEG_Gemma_DeepInfra")]["status"],
              "refused: smoke_sample5: no run_config.json, and its rows do not all record one cut_retry_runner "
              "— which length rows are unfinished cannot be told")

    with tempfile.TemporaryDirectory() as root:
        print("== G · NegotiationToM runner checks")
        build_runner_fixture(root)
        out = os.path.join(root, "est.csv")
        code, text = run(["--root", root, "--out", out, "--no-drift"])
        cells = read_csv(out)
        check("run_config.json whose runner_config records no route: refused",
              cells[("NegotiationToM", "NEG_Deepseek")]["status"],
              "refused: run_config.json's runner_config records no route — the price label's route cannot be checked")
        check("a row recording another runner than run_config.json: refused",
              cells[("NegotiationToM", "NEG_Qwen_DeepInfra")]["status"],
              "refused: 1 rows in results_sample5 record cut_retry_runner=False, run_config.json says True "
              "(e.g. 1-1_utt1_intention)")

    with tempfile.TemporaryDirectory() as root:
        print("== D · --project")
        build_project_fixture(root)
        out = os.path.join(root, "proj.csv")
        code, text = run(["--root", root, "--project", "--out", out])
        cells = read_csv(out)
        c = cells[("bbh", "BBH_GPT_5.6_Luna")]
        check("status", c["status"], "projected")
        check("strata smoked", (c["strata_smoked"], c["strata"], c["smoke_rows"]), ("2", "3", "3"))
        check("projected sample $", c["proj_sample_usd"], 0.0032)
        check("projected full $", c["proj_full_usd"], 0.0424)
        check_true("flagged rough, and the pooled strata named",
                   c["flags"].startswith("ROUGH: 3 smoke rows; pooled mean for 1 of 3 strata"), c["flags"])
        c = cells[("bbh", "BBH_Qwen_DeepInfra")]
        check("target sample's own smoke only", (c["smoke_rows"], c["smoke_dirs"]),
              ("1", "Tasks_benchmarks/bbh/BBH_Qwen_DeepInfra/smoke_sample5"))
        check("projected sample $", c["proj_sample_usd"], 0.001)
        check("projected full $", c["proj_full_usd"], 0.01425)
        check("price check against the provider", (c["list_over_provider"], c["provider_usd_rows"]), ("1.0", "1"))
        c = cells[("bbh", "BBH_Deepseek")]
        check("DeepSeek projected at peak (item 6)", (c["proj_sample_usd"], c["proj_full_usd"]), ("0.006", "0.0855"))
        check("off-peak beside it", (c["proj_sample_offpeak_usd"], c["proj_full_offpeak_usd"]), ("0.003", "0.04275"))
        check_true("flagged as the peak upper bound", "PEAK price, the upper bound" in c["flags"], c["flags"])
        c = cells[("NegotiationToM", "NEG_Qwen_DeepInfra")]
        check("NEG smoke without run_config.json still projects", c["status"], "projected")
        check_true("and says the route is unverified", "no run_config.json in smoke_sample5: route unverified" in c["flags"],
                   c["flags"])
        check("exit 0", code, 0)
        check_true("planned families with no smoke rows listed", "mmlu: gpt, gemini, qwen, gemma, deepseek" in text)
        check_true("both totals printed", "TOTAL, DeepSeek at peak" in text and "TOTAL, DeepSeek off-peak" in text)

    print(f"\n{CHECKS[0] - len(FAILS)}/{CHECKS[0]} checks passed")
    if FAILS:
        print("FAILED: " + ", ".join(FAILS))
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
