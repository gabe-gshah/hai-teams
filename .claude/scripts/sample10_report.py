#!/usr/bin/env python3
"""The sample rerun's estimates: criteria 1, 2, 3 and 6 for each model x benchmark cell, measured on
a stratified sample and scaled to the whole benchmark (sample10-plan.md, WP7).

    /opt/miniconda3/bin/python3 .claude/scripts/sample10_report.py             # after the runs
    /opt/miniconda3/bin/python3 .claude/scripts/sample10_report.py --project   # before: smoke rows

Report mode reads every `<model folder>/results_sample<N>/` (NegotiationToM's too, beside its
`results/`), prints a summary and writes Results/sample10_estimates.csv, one row per cell. The sample is named by
its directory, and its fraction and strata are read from that sample's file (`<benchmark>/<name>.json`)
— 5% for BBH, MMLU, DocVQA and NegotiationToM and 10% for EmoBench since the user's change of
2026-11-30; nothing here assumes either.

--project reads the smoke rows instead (`smoke_sample<N>/`) and projects each cell's cost on the
sample it will run (RUN_SAMPLE) and on the whole benchmark. A handful of rows per cell: a rough
guide, and flagged as one. DeepSeek, whose price halves off-peak, is projected at the peak price (the
upper bound) with the off-peak figure beside it. --bench without --out is refused in report mode: it
would overwrite the all-benchmark CSV with a partial one.

Rules (sample10-plan.md § How the estimate works; evaluation-criteria.md):
  * Totals scale by stratum: est = sum over s of (sample total in s) x N_s divided by the rows
    present in s. Rates — accuracy, $ per correct, tokens, latency, parse and error rates — never
    scale. A stratum with NO rows cannot be scaled: the cell is partial, the empty strata are named,
    and every benchmark-level figure (totals, $ per correct, accuracy, ANLS) is left blank rather
    than computed over the strata that happen to have rows.
  * Accuracy is the benchmark's own aggregate (AGG): bbh and MMLU the macro over their tasks and
    subjects, the rest pooled over items. 95% bootstrap intervals resample within strata;
    NegotiationToM resamples whole negotiations, whose rows are not independent.
  * The price label is SAMPLE_PRICE's for (folder, sample), else criteria_report.FOLDER_PRICE's, and
    is checked against every row's config model and route and its served_model, and on
    NegotiationToM against run_config.json's model and runner_config.route. A NegotiationToM sample
    directory without run_config.json, or whose runner_config records no route, is refused: its
    subsample md5, runner and route cannot be checked (a smoke is projected, flagged).
  * one_config: the rows' config objects agree; on NegotiationToM, whose rows carry none, the rows'
    run constants (seed, sample, served_model) agree and run_config.json exists. Unfinished rows on
    NegotiationToM are its core's own rule (neg_eval_core.sample_row_done), imported, with the runner
    passed explicitly: a `length` row is unfinished only for a CutRetry runner, which run_config.json
    says (its runner_config has `forced_answer`); a row whose own cut_retry_runner disagrees is refused.
  * Exit-2 rows — a forced answer that filled its cap or reasoned again — are counted and named in the
    status on every benchmark, by each core's own test (forced_odd below).
  * Format compliance beside parse_ok: has_marker (bbh, MMLU, DocVQA); on EmoBench the rows that
    parsed but whose chosen letter names no option (`*_answer_text` None — "(D)", "Option D").
  * A merged file is read instead of its shards only if it holds every shard row with the same
    response and billed_* / prior_* fields; otherwise the merge is stale and the directory is refused. (Modification times are
    not used: scp and git rewrite them.)
  * Cost is list price (criteria_report.PRICES) on what the row was billed — every HTTP call of it,
    earlier runs included: the billed_* ledger (bbh, MMLU, DocVQA, EmoBench), or on NegotiationToM the
    row's own token fields, which its core already sums over every request, plus its prior_* (WP6,
    2026-11-30). The provider's own dollars (billed_cost, billed_estimated_cost) only check the table.
  * Criteria 2, 3 and 6 are criteria_report.usage_criteria() on the answered call's fields.
    has_marker (format compliance) is reported beside parse_ok, which is as lenient as the scorer.
  * Tokens compare only within a model family; across families compare dollars and seconds.
  * Drift: sample accuracy against the stored full-run rows behind the reported number, on the same
    items, the full-run responses rescored by the benchmark core's one matcher (imported). Legacy rows
    without an id are matched on question text. Every sample row lands in exactly one of matched
    (paired and scored on both sides), unmatched, or unscored (either side has no verdict — an
    unannotated NegotiationToM row, an EmoBench full-run row with no parsed answer).
  * Refused, never guessed: an unpriced folder, rows naming another model or route than its price
    label, a row outside the sample, a duplicate row, mixed cost bases.

Reads only, apart from the CSV (report mode; --out moves it). Exit 1 when any cell was refused.
"""
import argparse
import collections
import csv
import datetime
import glob
import hashlib
import importlib
import json
import os
import random
import re
import statistics
import sys

sys.dont_write_bytecode = True          # it imports the benchmark cores; leave no __pycache__ beside them
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import criteria_report as cr  # noqa: E402  — usage_criteria, PRICES, FOLDER_PRICE, mcnemar, neg_correct

BOOTSTRAP = 2000
BOOT_SEED = 42
DEFAULT_OUT = os.path.join("Results", "sample10_estimates.csv")

# benchmark -> its root, its model-folder prefix, its one scorer's core, and how its accuracy
# aggregates: bbh and MMLU report the macro over tasks / subjects (their pages); DocVQA pools its
# questions (its strata are our choice, not sub-benchmarks); EmoBench's overall is the mean of EA and
# EU, 200 items each, i.e. pooled; NegotiationToM has no overall score upstream, so its pooled figure
# is the row exact match of criteria-runs.md, with each task beside it — not a reported metric.
BENCHES = {
    "bbh": {"root": "Tasks_benchmarks/bbh", "prefix": "BBH_", "agg": "macro", "core": "bbh_eval_core"},
    "mmlu": {"root": "Tasks_benchmarks/mmlu", "prefix": "MMLU_", "agg": "macro", "core": "mmlu_eval_core"},
    "DocVQA": {"root": "Tasks_benchmarks/DocVQA", "prefix": "DOCVQA_", "agg": "pooled",
               "core": "docvqa_eval_core"},
    "EmoBench": {"root": "Interpersonal_processes_benchmarks/EmoBench", "prefix": "EMO_", "agg": "pooled",
                 "core": "emo_sample_core"},
    "NegotiationToM": {"root": "Interpersonal_processes_benchmarks/NegotiationToM", "prefix": "NEG_",
                       "agg": "pooled", "core": "neg_eval_core"},
}
NEG = "NegotiationToM"

# The sample each benchmark runs, for --project only (the user, 2026-11-30). A report takes the sample
# from each results directory's own name.
RUN_SAMPLE = {"bbh": "sample5", "mmlu": "sample5", "DocVQA": "sample5", "EmoBench": "sample10", NEG: "sample5"}
# Which model families run where (sample10-plan.md § What runs); a family with no cell is listed.
FAMILIES = ("gpt", "gemini", "qwen", "gemma", "deepseek")
PLANNED = {"bbh": FAMILIES, "mmlu": FAMILIES, "DocVQA": ("gpt", "gemini", "qwen", "gemma"),
           "EmoBench": ("gemini", "qwen", "gemma", "deepseek"), NEG: ("qwen", "gemma", "deepseek")}
# D2: Qwen on DeepInfra, also priced at Together's rate from the same tokens. Gemma has no recorded
# Together price, so it gets none.
ALT_PRICE = {"qwen3.5-9b@deepinfra": "qwen3.5-9b@together"}
# (folder, sample) -> price label, for the sample directories of a folder whose results/ holds another
# run: the Deepseek folders' full runs are deepseek-reasoner, so FOLDER_PRICE, which criteria_report.py
# applies to results/, must not carry the sample's label (WP7 review, 2026-11-30). Checked first.
SAMPLE_PRICE = {
    ("BBH_Deepseek", "sample5"): "deepseek-flash@deepseek",
    ("BBH_Deepseek", "sample10"): "deepseek-flash@deepseek",       # the 2026-11-15 smoke rows
    ("MMLU_Deepseek", "sample5"): "deepseek-flash@deepseek",
    ("MMLU_Deepseek", "sample10"): "deepseek-flash@deepseek",      # the 2026-11-15 smoke rows
    ("EMO_Deepseek", "sample10"): "deepseek-flash@deepseek",
    ("NEG_Deepseek", "sample5"): "deepseek-flash@deepseek",
}

# Sample folder -> (path under the benchmark root of the full run behind the reported number, its
# layout). From each benchmark's page and the workbooks' Provenance sheet: Qwen and Gemma report
# their Together-era folders, MMLU's and DocVQA's Gemini the native-route folder.
FULL_RUN = {
    "BBH_GPT_5.6_Luna": ("BBH_GPT_5.6_Luna/results", "dirs"),
    "BBH_Gemini_Flash3.5lite_OpenRouter": ("BBH_Gemini_Flash3.5lite_OpenRouter/results", "dirs"),
    "BBH_Qwen_DeepInfra": ("BBH_Qwen/results", "dirs"),
    "BBH_Gemma_DeepInfra": ("BBH_Gemma/results", "dirs"),
    "BBH_Deepseek": ("BBH_Deepseek/results", "dirs"),
    "MMLU_GPT_5.6_Luna": ("MMLU_GPT_5.6_Luna/results", "dirs"),
    "MMLU_Gemini_Flash3.5lite_OpenRouter": ("MMLU_Gemini_Flash3.5lite_Google/results", "dirs"),
    "MMLU_Qwen_DeepInfra": ("MMLU_Qwen", "mmlu_flat"),
    "MMLU_Gemma_DeepInfra": ("MMLU_Gemma", "mmlu_flat"),
    "MMLU_Deepseek": ("MMLU_Deepseek", "mmlu_flat"),
    "DOCVQA_GPT_5.6_Luna": ("DOCVQA_GPT_5.6_Luna/results", "flat"),
    "DOCVQA_Gemini_Flash3.5lite_OpenRouter": ("DOCVQA_Gemini_Flash3.5lite_Google/results", "flat"),
    "DOCVQA_Qwen_DeepInfra": ("qwen_DocVQA/qwen_docvqa_results.csv", "csv"),
    "DOCVQA_Gemma_DeepInfra": ("gemma_DocVQA/gemma_docvqa_results_half*.csv", "csv"),
    "EMO_Gemini_Flash3.5lite_OpenRouter": ("EMO_Gemini_Flash3.5lite_OpenRouter/results", "dirs"),
    "EMO_Qwen_DeepInfra": ("EMO_Qwen/results", "dirs"),
    "EMO_Gemma_DeepInfra": ("EMO_Gemma/results", "dirs"),
    "EMO_Deepseek": ("EMO_Deepseek/results", "dirs"),
    "NEG_Qwen_DeepInfra": ("NEG_Qwen/results", "neg"),
    "NEG_Gemma_DeepInfra": ("NEG_Gemma/results", "neg"),
    "NEG_Deepseek": ("NEG_Deepseek/results", "neg"),
}

SAMPLE_DIR = re.compile(r"^results_(sample\d+)$")
SMOKE_DIR = re.compile(r"^smoke_(sample\d+)$")
SHARD = re.compile(r"_shard\d+of\d+$")
NEG_TASKS = ("desire", "belief", "intention")


class Refused(Exception):
    """The cell cannot be estimated without a guess; the message says why."""


class Pending(Exception):
    """Nothing to estimate yet (no sample file, no rows)."""


# ── reading ────────────────────────────────────────────────────────────────────────────────────

_CORES = {}


def core(bench):
    """The benchmark's one matcher's module, imported from this repository — never copied."""
    if bench not in _CORES:
        path = os.path.join(REPO, BENCHES[bench]["root"])
        if path not in sys.path:
            sys.path.insert(0, path)
        _CORES[bench] = importlib.import_module(BENCHES[bench]["core"])
    return _CORES[bench]


def jsonl_rows(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


ROW_ID = ("uid", "questionId", "qid", "idx")
RESPONSE = ("model_response", "raw_response")


def row_id(row):
    return next((str(row[k]) for k in ROW_ID if k in row), None)


BILLED_SIGNATURE = ("billed_prompt_tokens", "billed_completion_tokens", "billed_reasoning_tokens", "billed_cost",
                    "billed_estimated_cost", "attempts_without_usage", "prior_n_attempts", "prior_prompt_tokens",
                    "prior_completion_tokens", "prior_billed_estimated_cost")


def row_signature(row):
    """What a merged row must still say for its shard row: the response and what the row was billed.
    A resubmit that re-called a failed row changes both; a merge copies rows whole (merge_sample)."""
    return (next((row[k] for k in RESPONSE if k in row), None),) + tuple(row.get(k) for k in BILLED_SIGNATURE)


def pick_files(directory, pattern="*.jsonl"):
    """One run's row files in `directory`: its merged file if there is one, else its shards. Two
    runs' files side by side is refused — reading both would double-count. So is a merged file that
    lacks a row its shards hold, or holds a row whose response or billed_* fields none of them has:
    the shards moved on after the merge (a resubmit), and the merged file would report old rows."""
    groups = {}
    for path in sorted(glob.glob(os.path.join(directory, pattern))):
        stem = os.path.basename(path)[: -len(".jsonl")]
        groups.setdefault(SHARD.sub("", stem), []).append(path)
    if len(groups) > 1:
        raise Refused(f"{directory}: row files of more than one run {sorted(groups)}")
    files = next(iter(groups.values()), [])
    merged = [p for p in files if not SHARD.search(os.path.basename(p)[: -len(".jsonl")])]
    shards = [p for p in files if p not in merged]
    if merged and shards:
        in_shards = collections.defaultdict(list)       # a resumed shard can re-emit a row
        for p in shards:
            for r in jsonl_rows(p):
                in_shards[row_id(r)].append(row_signature(r))
        in_merged = {row_id(r): row_signature(r) for p in merged for r in jsonl_rows(p)}
        lacking = [k for k in in_shards if k not in in_merged]
        differing = [k for k, v in in_merged.items() if k in in_shards and v not in in_shards[k]]
        if lacking or differing:
            raise Refused(f"{directory}: the merged file is stale — {len(lacking)} shard rows absent, "
                          f"{len(differing)} with another response or bill; rerun the merge")
    return merged or files


def read_dir_rows(bench, directory):
    """[(subdirectory, row)] of one sample or smoke directory. DocVQA is flat; the others keep a
    subdirectory per task or subject."""
    if bench == "DocVQA":
        return [(None, r) for p in pick_files(directory) for r in jsonl_rows(p)]
    out = []
    for sub in sorted(os.listdir(directory)):
        if os.path.isdir(os.path.join(directory, sub)):
            out += [(sub, r) for p in pick_files(os.path.join(directory, sub)) for r in jsonl_rows(p)]
    return out


def forced_odd(bench, row):
    """A forced answer that filled its own cap or reasoned again — the rows behind a runner's exit 2,
    to be read before scoring. NegotiationToM's core exports the rule whole (`forced_odd`); bbh, MMLU
    and EmoBench export `forced_reasoned` and compose the rest in their summaries; DocVQA's summary
    tests `forced_reasoning_chars` inline. Each core's own test, composed the way its summary does."""
    c = core(bench)
    if hasattr(c, "forced_odd"):
        return bool(c.forced_odd(row))
    reasoned = c.forced_reasoned(row) if hasattr(c, "forced_reasoned") else row.get("forced_reasoning_chars")
    return bool(row.get("forced_answer") and (row.get("finish_reason") == "length" or reasoned))


def neg_runner(run_config, where):
    """(cut_retry_runner, route) from a NegotiationToM run_config.json. A CutRetry runner is one whose
    runner_config has `forced_answer` — neg_eval_core.is_cut_retry_runner's own test."""
    runner_config = run_config.get("runner_config")
    if not isinstance(runner_config, dict):
        raise Refused(f"{where}/run_config.json has no runner_config: whether it is a CutRetry runner, "
                      "and its route, are unknown")
    return "forced_answer" in runner_config, runner_config.get("route")


def mark_neg_unfinished(rows, runner, where):
    """Unfinished by neg_eval_core.sample_row_done, the runner passed explicitly — a `length` row with
    no forced answer is unfinished only for a CutRetry runner, and a reader has no runner registered.
    A row whose own `cut_retry_runner` says otherwise than run_config.json is refused."""
    other = [r["key"] for r in rows if r["row"].get("cut_retry_runner") is not None
             and bool(r["row"]["cut_retry_runner"]) != runner]
    if other:
        raise Refused(f"{len(other)} rows in {where} record cut_retry_runner={not runner}, run_config.json "
                      f"says {runner} (e.g. {other[0]})")
    for r in rows:
        r["unfinished"] = not r["failed"] and not core(NEG).sample_row_done(r["row"], cut_retry_runner=runner)


def norm(bench, sub, row):
    """One row in the shape every computation below reads; the original stays under "row"."""
    if bench in ("bbh", "mmlu"):
        key, stratum = (sub, int(row["idx"])), sub
    elif bench == "DocVQA":
        key, stratum = str(row["questionId"]), row.get("stratum")
    elif bench == "EmoBench":
        key, stratum = (sub, str(row["qid"])), row.get("stratum")
    else:
        key, stratum = str(row["uid"]), sub
    raw = row.get("raw_response" if bench == NEG else "model_response")
    config = row["config"] if isinstance(row.get("config"), dict) else {}
    failed = bool(row.get("failed")) or bool(row.get("error")) or not str(raw or "").strip()
    if bench == NEG:
        # its core's own rule, applied in mark_neg_unfinished once run_config.json says which runner
        # wrote the rows: sample_row_done needs it, and a reader has none registered
        unfinished = None
        # its rows carry no config object: the run constants stand in for one
        fingerprint = json.dumps({k: row.get(k) for k in ("seed", "sample")}, sort_keys=True)
    else:
        # a CutRetry row still cut at the cap with no forced answer (bbh_eval_core.is_unfinished)
        unfinished = bool("forced_answer" in config and not failed and row.get("finish_reason") == "length"
                          and not row.get("forced_answer"))
        fingerprint = json.dumps(row.get("config"), sort_keys=True, default=str)
    return {"key": key, "stratum": stratum, "raw": raw, "correct": row.get("score"), "anls": row.get("anls"),
            "unit": str(row.get("dialogue_id", "")).split("-")[0] if bench == NEG else key,
            "failed": failed, "unfinished": unfinished, "forced_odd": forced_odd(bench, row),
            "route": config.get("route"), "models": {m for m in (config.get("model"), row.get("served_model")) if m},
            "config": fingerprint, "row": row}


def load_spec(root, bench, name):
    """The sample file. NegotiationToM samples whole dialogues, so its strata are the tasks, with N and
    n their full-run and sample row counts (build_sample5.py writes both)."""
    path = os.path.join(root, BENCHES[bench]["root"], f"{name}.json")
    if not os.path.exists(path):
        raise Pending(f"no sample file {os.path.relpath(path, root)}")
    with open(path, "rb") as handle:
        blob = handle.read()
    spec = json.loads(blob)
    if bench == NEG and "strata" not in spec:
        try:
            spec["strata"] = {t: {"N": spec["full_rows_per_task"][t], "n": spec["rows_per_task"][t], "ids": None}
                              for t in spec["rows_per_task"]}
        except KeyError as missing:
            raise Refused(f"{os.path.relpath(path, root)} lacks {missing}: no N and n to scale by")
    for stratum, block in spec["strata"].items():
        if not 0 < block["n"] <= block["N"] or (block.get("ids") is not None and len(block["ids"]) != block["n"]):
            raise Refused(f"{os.path.relpath(path, root)}: stratum {stratum} has N={block['N']} n={block['n']}")
    spec["_path"], spec["_md5"] = path, hashlib.md5(blob).hexdigest()
    return spec


def sample_key(bench, stratum, item):
    if bench in ("bbh", "mmlu"):
        return (stratum, int(item))
    if bench == "EmoBench":
        return (stratum.split("/")[0], str(item))
    return str(item)


def place(bench, spec, name, rows):
    """Put every row in its sample stratum; refuse a row the sample does not hold, a duplicate, or one
    tagged with another sample. Returns the rows missing per stratum."""
    dupes = [k for k, c in collections.Counter(r["key"] for r in rows).items() if c > 1]
    if dupes:
        raise Refused(f"{len(dupes)} duplicate rows (e.g. {dupes[0]}) — the merge is not clean")
    tags = {r["row"].get("sample") for r in rows} - {None, name}
    if tags:
        raise Refused(f"rows tagged {sorted(tags)} in a {name} directory")
    if bench == NEG:
        wanted = set(spec["dialogue_ids"])
        outside = [r["key"] for r in rows if r["row"].get("dialogue_id") not in wanted
                   or r["stratum"] not in spec["strata"]]
    else:
        index = {sample_key(bench, s, i): s for s, b in spec["strata"].items() for i in b["ids"]}
        outside = [r["key"] for r in rows if r["key"] not in index]
        for r in rows:
            s = index.get(r["key"])
            if s is not None and r["stratum"] not in (None, s):
                raise Refused(f"row {r['key']} says stratum {r['stratum']}, {name} puts it in {s}")
            r["stratum"] = s if s is not None else r["stratum"]
    if outside:
        raise Refused(f"{len(outside)} rows are not in {name} (e.g. {outside[0]})")
    present = collections.Counter(r["stratum"] for r in rows)
    missing = {s: b["n"] - present.get(s, 0) for s, b in spec["strata"].items()}
    if any(v < 0 for v in missing.values()):
        raise Refused(f"more rows than {name} holds: {missing}")
    return missing


def neg_score(rows):
    """NegotiationToM's correct per row (criteria_report.neg_correct), None where scorable() drops it."""
    c = core(NEG)
    for task in NEG_TASKS:
        task_rows = [r for r in rows if r["stratum"] == task]
        kept = {x["uid"] for x in c.scorable(task, [r["row"] for r in task_rows])[0]}
        for r in task_rows:
            r["correct"] = cr.neg_correct(task, r["row"]) if r["key"] in kept else None


# ── price ──────────────────────────────────────────────────────────────────────────────────────

def model_part(model):
    return str(model).split("/")[-1].lower()


def label_of(model, route):
    return f"{model_part(model)}@{route}"


def read_run_config(directory):
    path = os.path.join(directory, "run_config.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def price_label(folder, samples, rows, run_config=None):
    """The label for these rows — SAMPLE_PRICE's for (folder, sample), else FOLDER_PRICE's — checked
    against everything that says what served them: each row's config model and route and its
    served_model, and NegotiationToM's run_config.json (model, runner_config.route). Any disagreement
    is refused. (label, note); the note counts what could not be checked."""
    labels = {SAMPLE_PRICE.get((folder, s)) or cr.FOLDER_PRICE.get(folder) for s in samples}
    if None in labels:
        raise Refused(f"{folder} has no price label for {sorted(samples)} — add it to SAMPLE_PRICE or "
                      "criteria_report.FOLDER_PRICE with where it was read")
    if len(labels) > 1:
        raise Refused(f"{folder}: its directories {sorted(samples)} are priced {sorted(labels)}")
    label = labels.pop()
    want_model, want_route = label.split("@")
    named = {label_of(m, r["route"]) if r["route"] else model_part(m) for r in rows for m in r["models"]}
    named -= {label, want_model}
    if run_config is not None:
        model, route = run_config.get("model"), (run_config.get("runner_config") or {}).get("route")
        if model and model_part(model) != want_model or route and route != want_route:
            named.add(f"run_config.json: {model}@{route}")
    if named:
        raise Refused(f"rows or run_config name {sorted(named)}, the price label is {label}")
    notes = []
    no_model = sum(1 for r in rows if not r["models"])
    rc_route = run_config is not None and (run_config.get("runner_config") or {}).get("route")
    no_route = 0 if rc_route else sum(1 for r in rows if not r["route"])
    if no_model:
        notes.append(f"{no_model} rows name no model")
    if no_route:
        notes.append(f"{no_route} rows record no route; route unverified on them")
    return label, "; ".join(notes)


def price_source(label):
    return f"{cr.PRICES[label][1]}, read {cr.PRICE_READ_ON.get(label, cr.PRICE_READ)}"


def row_cost(prompt, completion, ts, label):
    """usage_criteria()'s formula for one row, unrounded — the scaling needs it per stratum."""
    price = cr.PRICES[label][0]
    p_in, p_out = price(ts) if callable(price) else price
    return ((prompt or 0) * p_in + (completion or 0) * p_out) / 1e6


def price_extremes(label):
    """(peak, off-peak) rates of an hour-dependent price, read off its own function over a week of
    hours rather than restated here; None for a flat price."""
    price = cr.PRICES[label][0]
    if not callable(price):
        return None
    start = datetime.datetime(2026, 11, 30)
    rates = {price((start + datetime.timedelta(hours=h)).isoformat()) for h in range(24 * 7)}
    return max(rates, key=lambda r: r[1]), min(rates, key=lambda r: r[1])


def cost_at(prompt, completion, rate):
    return ((prompt or 0) * rate[0] + (completion or 0) * rate[1]) / 1e6


LEDGER = "billed: the billed_* ledger"
OWN_PRIOR = "billed: the row's own token fields plus prior_* (NegotiationToM's core sums every request)"
FLOOR = "answered call only (a floor: failed attempts' tokens are not on the row)"


def cost_basis(bench, rows):
    """Which fields say what a row was billed. NegotiationToM's sample core writes no billed_*: its
    token fields are already summed over every request, and a row that replaced a failed one carries
    that run's spend in prior_* (neg_eval_core.fold_prior)."""
    marker = "prior_prompt_tokens" if bench == NEG else "billed_prompt_tokens"
    have = [(marker in r["row"]) for r in rows]
    if all(have):
        return OWN_PRIOR if bench == NEG else LEDGER
    if not any(have):
        return FLOOR
    raise Refused(f"{sum(have)} of {len(rows)} rows carry {marker} — two cost bases in one cell")


def cost_tokens(r, basis):
    src = r["row"]
    if basis == LEDGER:
        return src.get("billed_prompt_tokens"), src.get("billed_completion_tokens")
    if basis == OWN_PRIOR:
        return tuple(None if src.get(k) is None and src.get(f"prior_{k}") is None
                     else (src.get(k) or 0) + (src.get(f"prior_{k}") or 0)
                     for k in ("prompt_tokens", "completion_tokens"))
    return src.get("prompt_tokens"), src.get("completion_tokens")


def calls(bench, src):
    """HTTP calls the row made, earlier runs included. NegotiationToM's n_attempts already counts every
    request, CutRetry stages too; the other cores' answered row made n_attempts + cut_retry +
    forced_answer (evaluation-criteria.md § Per-row fields)."""
    n = (src.get("n_attempts") or 0) + (src.get("prior_n_attempts") or 0)
    return n if bench == NEG else n + bool(src.get("cut_retry")) + bool(src.get("forced_answer"))


def price_rows(bench, rows, label, basis):
    for r in rows:
        src = r["row"]
        r["p"], r["c"] = cost_tokens(r, basis)
        r["cost"] = row_cost(r["p"], r["c"], src.get("ts"), label)
        r["lat"] = src.get("latency_s") if isinstance(src.get("latency_s"), (int, float)) else 0.0
        r["calls"] = calls(bench, src)


def price_check(rows, label, basis):
    """(provider $, rows it covers, our list price / provider's) on the rows that report dollars:
    billed_cost (OpenRouter) or billed_estimated_cost (DeepInfra), on the same calls as our cost — on
    NegotiationToM plus prior_billed_estimated_cost, skipping a row whose earlier runs reported none;
    on a row from before the ledger, its one call's `cost` when that call is the row's only one."""
    ours = theirs = 0.0
    n = 0
    for r in rows:
        src = r["row"]
        for key in ("billed_cost", "billed_estimated_cost"):
            if isinstance(src.get(key), (int, float)):
                usd = src[key]
                if basis == OWN_PRIOR and (src.get("prior_prompt_tokens") is not None
                                           or src.get("prior_completion_tokens") is not None):
                    if not isinstance(src.get(f"prior_{key}"), (int, float)):
                        break
                    usd += src[f"prior_{key}"]
                p, c = cost_tokens(r, basis)
                ours += row_cost(p, c, src.get("ts"), label)
                theirs += usd
                n += 1
                break
        else:
            single = (src.get("billed_prompt_tokens"), src.get("billed_completion_tokens")) == \
                (src.get("prompt_tokens"), src.get("completion_tokens"))
            if "billed_cost" not in src and "billed_estimated_cost" not in src and single \
                    and isinstance(src.get("cost"), (int, float)):
                ours += row_cost(src.get("prompt_tokens"), src.get("completion_tokens"), src.get("ts"), label)
                theirs += src["cost"]
                n += 1
    return (theirs if n else None), n, (ours / theirs if theirs else None)


# ── estimation ─────────────────────────────────────────────────────────────────────────────────

def group_of(bench, stratum):
    return stratum.split("/")[0] if bench == "EmoBench" else stratum


def estimate(bench, groups, N):
    """Point estimates from rows grouped by stratum, each stratum weighted N_s / (its rows)."""
    t = collections.Counter()
    accs, by_task = [], collections.defaultdict(lambda: [0.0, 0.0])
    for s, rows in groups.items():
        if not rows:
            continue
        w = N[s] / len(rows)
        scored = [r["correct"] for r in rows if r["correct"] is not None]
        anls = [r["anls"] for r in rows if r["anls"] is not None]
        t["cost"] += w * sum(r["cost"] for r in rows)
        t["correct"] += w * sum(scored)
        t["scored"] += w * len(scored)
        t["anls"] += w * sum(anls)
        t["anls_n"] += w * len(anls)
        if scored:
            accs.append(sum(scored) / len(scored))
        g = by_task[group_of(bench, s)]
        g[0] += w * sum(scored)
        g[1] += w * len(scored)
    if BENCHES[bench]["agg"] == "macro":
        acc = statistics.mean(accs) if accs else None
    else:
        acc = t["correct"] / t["scored"] if t["scored"] else None
    return {"acc": acc, "anls": t["anls"] / t["anls_n"] if t["anls_n"] else None, "cost": t["cost"],
            "usd_per_1k_correct": 1000 * t["cost"] / t["correct"] if t["correct"] else None,
            "correct": t["correct"], "by_task": {g: a / b for g, (a, b) in by_task.items() if b}}


def scaled_totals(groups, N):
    out = collections.Counter()
    for s, rows in groups.items():
        if rows:
            w = N[s] / len(rows)
            for k in ("p", "c", "lat", "calls"):
                out[k] += w * sum(r[k] or 0 for r in rows)
    return out


def by_stratum(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["stratum"]].append(r)
    return groups


def bootstrap(bench, rows, N, reps, seed=BOOT_SEED):
    """95% percentile intervals of acc, anls, cost and $ per 1k correct. Strata are resampled one by
    one; NegotiationToM resamples whole negotiations across its tasks, as its rows cluster."""
    rng = random.Random(seed)
    blocks = collections.defaultdict(list)
    if bench == NEG:
        units = collections.defaultdict(list)
        for r in rows:
            units[r["unit"]].append(r)
        blocks["all"] = list(units.values())
    else:
        for r in rows:
            blocks[r["stratum"]].append([r])
    draws = {k: [] for k in ("acc", "anls", "cost", "usd_per_1k_correct")}
    for _ in range(reps):
        groups = collections.defaultdict(list)
        for units in blocks.values():
            for _ in range(len(units)):
                for r in units[rng.randrange(len(units))]:
                    groups[r["stratum"]].append(r)
        est = estimate(bench, groups, N)
        for k, values in draws.items():
            if est[k] is not None:
                values.append(est[k])
    out = {}
    for k, values in draws.items():
        values.sort()
        out[k] = (values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]) if values else (None, None)
    return out


# ── drift: the same items in the reported full run ────────────────────────────────────────────────

def text(value):
    return " ".join(str(value or "").split())


def load_full(root, bench, folder, subs):
    """[(sub, row)] of the full run behind folder's reported number, or (None, why)."""
    if folder not in FULL_RUN:
        return None, "no full run recorded for this folder (FULL_RUN)"
    rel, layout = FULL_RUN[folder]
    base = os.path.join(root, BENCHES[bench]["root"])
    out = []
    if layout in ("dirs", "neg"):
        top = os.path.join(base, rel)
        if not os.path.isdir(top):
            return None, f"{rel} not found"
        for sub in sorted(subs):
            d = os.path.join(top, sub)
            if layout == "neg":
                files = glob.glob(os.path.join(d, "*_all.jsonl"))
                if len(files) != 1:
                    return None, f"{rel}/{sub}: expected one *_all.jsonl, found {len(files)}"
            else:
                files = pick_files(d, "*_en*.jsonl" if bench == "EmoBench" else "*.jsonl") if os.path.isdir(d) else []
            out += [(sub, r) for p in files for r in jsonl_rows(p)]
    elif layout == "flat":
        if not os.path.isdir(os.path.join(base, rel)):
            return None, f"{rel} not found"
        out = [(None, r) for p in pick_files(os.path.join(base, rel)) for r in jsonl_rows(p)]
    else:
        csv.field_size_limit(1 << 30)
        pattern = os.path.join(base, rel, "*_*.csv") if layout == "mmlu_flat" else os.path.join(base, rel)
        for path in sorted(glob.glob(pattern)):
            sub = os.path.basename(path)[:-4].split("_", 1)[1] if layout == "mmlu_flat" else None
            if layout == "mmlu_flat" and sub not in subs:
                continue                                    # the roll-up and logs, not a subject
            with open(path, encoding="utf-8", newline="") as handle:
                out += [(sub, r) for r in csv.DictReader(handle)]
    if not out:
        return None, f"{rel}: no rows"
    return out, rel


def full_id(bench, sub, row):
    try:
        if bench in ("bbh", "mmlu"):
            return (sub, int(row["idx"])) if str(row.get("idx", "")).strip() != "" else None
        if bench == "DocVQA":
            return str(row["questionId"]).strip()
        if bench == "EmoBench":
            return (sub, str(row["qid"]).strip())
        return str(row["uid"])
    except (KeyError, ValueError):
        return None


def rescore(bench, sample_row, full_row, full_kept):
    """(correct, anls) of the full-run row, by the matcher the sample row was scored with."""
    s, resp = sample_row, full_row.get("model_response") or ""
    if bench == "bbh":
        return core(bench).score_response(resp, s["gold_answer"], s.get("question", "")), None
    if bench == "mmlu":
        return core(bench).score_response(resp, s["gold_answer"], s["gold_letter"], s["answer_index"]), None
    if bench == "DocVQA":
        gold = json.loads(s["gold_answers"]) if isinstance(s["gold_answers"], str) else s["gold_answers"]
        c = core(bench)
        return c.score_response(resp, gold), c.anls_score(c.extract_final_answer(resp), gold)
    if bench == "EmoBench":
        try:
            return core(bench).score(s["task"], full_row), None
        except KeyError:                                     # no parsed answer stored: no verdict
            return None, None
    task = s["uid"].rsplit("_", 1)[1]
    return (cr.neg_correct(task, full_row) if full_row["uid"] in full_kept else None), None


def drift(root, bench, folder, rows):
    subs = {(r["key"][0] if isinstance(r["key"], tuple) else r["stratum"]) for r in rows}
    full, source = load_full(root, bench, folder, subs if bench != "DocVQA" else {None})
    if full is None:
        return {"drift_note": source}
    by_id, by_text = collections.defaultdict(list), collections.defaultdict(list)
    for sub, row in full:
        if full_id(bench, sub, row) is not None:
            by_id[full_id(bench, sub, row)].append(row)
        if row.get("question"):
            by_text[(sub, text(row["question"]))].append(row)
    kept = set()
    if bench == NEG:
        for task in NEG_TASKS:
            kept |= {x["uid"] for x in core(NEG).scorable(task, [r for s, r in full if s == task])[0]}
    pairs, why, unscored = [], collections.Counter(), collections.Counter()
    for r in rows:
        s = r["row"]
        sub = r["key"][0] if isinstance(r["key"], tuple) else None
        hits = by_id.get(r["key"], [])
        if len(hits) == 1 and s.get("question") and hits[0].get("question") \
                and text(hits[0]["question"]) != text(s["question"]):
            why["same id, other question"] += 1
            continue
        if not hits and s.get("question"):
            hits = by_text.get((sub, text(s["question"])), [])
            if len(hits) > 1:
                why["question text not unique"] += 1
                continue
        if len(hits) != 1:
            why["no row" if not hits else "duplicate id"] += 1
            continue
        if r["correct"] is None:
            unscored["sample row unscored"] += 1
            continue
        fc, fa = rescore(bench, s, hits[0], kept)
        if fc is None:
            unscored["full-run row unscored" if bench == NEG else "full-run row has no parsed answer"] += 1
            continue
        pairs.append((int(r["correct"]), int(fc), r["anls"], fa))
    assert len(pairs) + sum(why.values()) + sum(unscored.values()) == len(rows), "a drift row went uncounted"
    out = {"drift_source": source, "drift_matched": len(pairs), "drift_unmatched": sum(why.values()),
           "drift_unmatched_why": json.dumps(dict(why)) if why else "",
           "drift_unscored": sum(unscored.values()),
           "drift_unscored_why": json.dumps(dict(unscored)) if unscored else ""}
    if pairs:
        a, b = [p[0] for p in pairs], [p[1] for p in pairs]
        only_s, only_f, p = cr.mcnemar(a, b)
        out.update({"drift_acc_sample": sum(a) / len(a), "drift_acc_full": sum(b) / len(b),
                    "drift_diff": (sum(a) - sum(b)) / len(a), "drift_sample_only": only_s,
                    "drift_full_only": only_f, "drift_mcnemar_p": p})
        anls = [(x[2], x[3]) for x in pairs if x[2] is not None and x[3] is not None]
        if anls:
            out.update({"drift_anls_sample": statistics.mean(x for x, _ in anls),
                        "drift_anls_full": statistics.mean(y for _, y in anls)})
    return out


# ── cells ──────────────────────────────────────────────────────────────────────────────────────

def family_of(text_):
    return next((f for f in FAMILIES if f in text_.lower()), "")


def cell_dirs(root, bench, smoke):
    """{folder: [(sample name, directory)]} of every model folder holding sample (or smoke) rows."""
    base = os.path.join(root, BENCHES[bench]["root"])
    pattern = SMOKE_DIR if smoke else SAMPLE_DIR
    out = {}
    if not os.path.isdir(base):
        return out
    for folder in sorted(os.listdir(base)):
        parent = os.path.join(base, folder)
        if not folder.startswith(BENCHES[bench]["prefix"]) or not os.path.isdir(parent):
            continue
        for d in sorted(os.listdir(parent)):
            m = pattern.match(d)
            if m and os.path.isdir(os.path.join(parent, d)):
                out.setdefault(folder, []).append((m.group(1), os.path.join(parent, d)))
    return out


def load_cell_rows(bench, dirs):
    rows = [dict(norm(bench, sub, r), dir=d) for _, d in dirs for sub, r in read_dir_rows(bench, d)]
    if not rows:
        raise Pending("no rows yet")
    return rows


def uc_rows(rows, basis=None):
    """Rows as usage_criteria() reads them: only the keys the run wrote, so a missing one is caught."""
    keys = cr.ROW_FIELDS + ("reasoning_tokens", "cut_retry", "forced_answer", "ts")
    out = []
    for r in rows:
        x = {k: r["row"][k] for k in keys if k in r["row"]}
        x.update(raw=r["raw"], correct=r["correct"])
        if basis:
            x["prompt_tokens"], x["completion_tokens"] = cost_tokens(r, basis)
        out.append(x)
    return out


def format_checks(bench, rows):
    """(format_ok_rate, off_format_rows) — format compliance beside parse_ok, which is as lenient as
    the scorer. bbh, MMLU, DocVQA: has_marker. EmoBench: a row that parsed but whose letter names no
    option ("(D)", "Option D": `answer_text`, or EU's `emo_answer_text` / `cause_answer_text`, None)
    scores 0 without counting as a parse failure — the WP5 review."""
    if bench == "EmoBench":
        fields = {"EA": ("answer_text",), "EU": ("emo_answer_text", "cause_answer_text")}
        off = sum(1 for r in rows if r["row"].get("parse_ok")
                  and any(r["row"].get(f) is None for f in fields.get(r["row"].get("task"), ())))
        return sum(1 for r in rows if r["row"].get("parse_ok")) / len(rows) - off / len(rows), off
    markers = [r["row"]["has_marker"] for r in rows if "has_marker" in r["row"]]
    return (sum(bool(m) for m in markers) / len(markers) if markers else None), None


# what a stratum with no rows leaves without a value: every figure about the whole benchmark
BENCHMARK_LEVEL = ("acc_est", "acc_ci_lo", "acc_ci_hi", "acc_by_task_est", "anls_est", "anls_ci_lo", "anls_ci_hi",
                   "est_full_cost_usd", "est_full_cost_ci_lo", "est_full_cost_ci_hi", "est_full_cost_alt_usd",
                   "usd_per_1k_correct_est", "usd_per_1k_correct_ci_lo", "usd_per_1k_correct_ci_hi",
                   "est_full_prompt_tokens", "est_full_completion_tokens", "est_full_calls", "est_full_call_hours")


def report_cell(root, bench, folder, name, directory, reps, with_drift):
    cell = {"benchmark": bench, "folder": folder, "sample": name, "directory": os.path.relpath(directory, root)}
    try:
        spec = load_spec(root, bench, name)
        cell.update({"fraction": spec.get("fraction"), "N_total": sum(b["N"] for b in spec["strata"].values()),
                     "n_sample": sum(b["n"] for b in spec["strata"].values())})
        run_config = None
        if bench == NEG:
            run_config = read_run_config(directory)
            if run_config is None:
                raise Refused(f"no run_config.json in {os.path.basename(directory)}/ — its subsample md5, "
                              "model and route cannot be checked")
            if run_config.get("subsample_md5") != spec["_md5"]:
                raise Refused(f"run_config.json's subsample md5 {run_config.get('subsample_md5')} is not "
                              f"{name}.json's {spec['_md5']}")
            runner, route = neg_runner(run_config, os.path.basename(directory))
            if not route:
                raise Refused("run_config.json's runner_config records no route — the price label's route "
                              "cannot be checked")
        rows = load_cell_rows(bench, [(name, directory)])
        missing = place(bench, spec, name, rows)
        if bench == NEG:
            neg_score(rows)
            mark_neg_unfinished(rows, runner, os.path.basename(directory))
        label, note = price_label(folder, [name], rows, run_config)
        basis = cost_basis(bench, rows)
        try:
            uc = cr.usage_criteria(uc_rows(rows), label)               # 2, 3, 6 on the answered call
            uc_cost = cr.usage_criteria(uc_rows(rows, basis), label)   # 1 on what was billed
        except cr.NotAvailable as why:
            raise Refused(str(why))
        price_rows(bench, rows, label, basis)
        sample_cost = sum(r["cost"] for r in rows)
        assert abs(round(sample_cost, 4) - uc_cost["1_cost_usd_full_run"]) < 1e-9, "cost formula drifted"
    except Pending as why:
        return dict(cell, status=f"pending: {why}")
    except Refused as why:
        return dict(cell, status=f"refused: {why}")

    N = {s: b["N"] for s, b in spec["strata"].items()}
    groups = by_stratum(rows)
    empty = [s for s in N if not groups.get(s)]
    est, tot = estimate(bench, groups, N), scaled_totals(groups, N)
    ci = (bootstrap(bench, rows, N, reps) if not empty
          else {k: (None, None) for k in ("acc", "anls", "cost", "usd_per_1k_correct")})
    provider, provider_rows, ratio = price_check(rows, label, basis)
    format_ok, off_format = format_checks(bench, rows)
    configs = len({r["config"] for r in rows})
    one_config = int(configs == 1 and (bench != NEG or run_config is not None))
    n_missing = sum(missing.values())
    failed, unfinished = sum(r["failed"] for r in rows), sum(r["unfinished"] for r in rows)
    odd = sum(r["forced_odd"] for r in rows)
    flags = [f"strata with no rows, so no benchmark-level estimate: "
             + ", ".join(f"{s} (N={N[s]})" for s in empty)] if empty else []
    flags += [f"{n_missing} sample rows missing"] if n_missing else []
    flags += [f"{failed} failed rows"] if failed else []
    flags += [f"{unfinished} unfinished rows"] if unfinished else []
    flags += [f"{odd} forced answers filled their cap or reasoned again (the runner's exit 2: read them "
              "before scoring)"] if odd else []
    flags += [f"rows under {configs} configs"] if configs > 1 else []
    cell.update({
        "status": "partial: " + "; ".join(flags) if flags else "ok",
        "label": f"ESTIMATE from {name} ({spec.get('fraction')}), not a full run",
        "model": label.split("@")[0], "family": family_of(label), "price_label": label,
        "price_source": price_source(label), "price_note": note, "rows": len(rows), "rows_missing": n_missing,
        "strata": len(spec["strata"]), "strata_empty": len(empty), "strata_empty_names": ", ".join(empty),
        "scored_rows": sum(r["correct"] is not None for r in rows),
        "acc_aggregation": BENCHES[bench]["agg"], "acc_est": est["acc"],
        "acc_ci_lo": ci["acc"][0], "acc_ci_hi": ci["acc"][1],
        "acc_by_task_est": json.dumps({k: round(v, 4) for k, v in est["by_task"].items()})
        if bench in ("EmoBench", NEG) else "",
        "anls_est": est["anls"], "anls_ci_lo": ci["anls"][0], "anls_ci_hi": ci["anls"][1],
        "cost_basis": basis, "sample_cost_usd": sample_cost,
        "est_full_cost_usd": est["cost"], "est_full_cost_ci_lo": ci["cost"][0], "est_full_cost_ci_hi": ci["cost"][1],
        "usd_per_1k_correct_est": est["usd_per_1k_correct"],
        "usd_per_1k_correct_ci_lo": ci["usd_per_1k_correct"][0], "usd_per_1k_correct_ci_hi": ci["usd_per_1k_correct"][1],
        "est_full_prompt_tokens": round(tot["p"]), "est_full_completion_tokens": round(tot["c"]),
        "est_full_calls": round(tot["calls"]), "est_full_call_hours": tot["lat"] / 3600,
        "calls_without_usage": sum(r["row"].get("attempts_without_usage") or 0 for r in rows),
        "provider_usd": provider, "provider_usd_rows": provider_rows, "list_over_provider": ratio,
        "output_tokens_mean": uc["2_output_tokens_mean"], "output_tokens_p95": uc["2_output_tokens_p95"],
        "reasoning_tokens_mean": uc["2_reasoning_tokens_mean"], "wrong_over_right_tokens": uc["2_wrong_over_right_tokens"],
        "latency_p50_s": uc["3_latency_p50_s"], "latency_p95_s": uc["3_latency_p95_s"],
        "parse_ok_rate": uc["6_parse_ok_rate"], "format_ok_rate": format_ok, "off_format_rows": off_format,
        "has_marker_rate": format_ok if bench != "EmoBench" else None,
        "empty_rate": uc["6_empty_rate"], "failed_rate": failed / len(rows), "unfinished_rows": unfinished,
        "forced_odd_rows": odd,
        "truncation_rate": uc["6_truncation_rate"], "retried_row_rate": uc["6_retried_row_rate"],
        "one_config": one_config,
        "tokens_note": "completion_tokens is summed over every request of the row (NegotiationToM's core)"
        if bench == NEG else "",
    })
    alt = ALT_PRICE.get(label)
    if alt:
        cell["alt_price_label"] = alt
        cell["est_full_cost_alt_usd"] = sum(
            N[s] / len(g) * sum(row_cost(r["p"], r["c"], r["row"].get("ts"), alt) for r in g)
            for s, g in groups.items() if g)
    if empty:
        cell.update({k: None for k in BENCHMARK_LEVEL})
    if with_drift:
        try:
            cell.update(drift(root, bench, folder, rows))
        except Exception as error:                         # reported, never fatal to the estimate
            cell["drift_note"] = f"{type(error).__name__}: {error}"
    return cell


def project_cell(root, bench, folder, dirs):
    """A cell's projected cost from its smoke rows: the mean per row in each stratum, the pooled mean
    where a stratum had no smoke row, times the target sample's n_s and the benchmark's N_s. The target
    sample's own smoke directory when there is one, else every other: sample5 and sample10 share their
    first items, so pooling both would count those calls twice. An hour-priced label (DeepSeek) is
    projected at its peak rate, the upper bound, with the off-peak figure beside it."""
    target = RUN_SAMPLE[bench]
    dirs = [x for x in dirs if x[0] == target] or dirs
    cell = {"benchmark": bench, "folder": folder, "target_sample": target,
            "smoke_dirs": " ".join(os.path.relpath(d, root) for _, d in dirs)}
    no_run_config, no_route = [], []
    try:
        spec = load_spec(root, bench, target)
        rows = load_cell_rows(bench, dirs)
        if bench == NEG:
            neg_score(rows)
        dupes = [k for k, c in collections.Counter(r["key"] for r in rows).items() if c > 1]
        if dupes:
            raise Refused(f"{len(dupes)} keys appear in more than one smoke directory (e.g. {dupes[0]})")
        unknown = {r["stratum"] for r in rows} - set(spec["strata"])
        if unknown:
            raise Refused(f"smoke rows in strata {sorted(map(str, unknown))} that {target} does not have")
        samples = {name for name, _ in dirs}
        label = note = None
        for name, d in dirs:                        # each directory's rows against its own run_config
            here, where = [r for r in rows if r["dir"] == d], os.path.basename(d)
            run_config = read_run_config(d) if bench == NEG else None
            if bench == NEG and run_config is None:
                no_run_config.append(where)
            label, note_d = price_label(folder, samples, here, run_config)
            note = "; ".join(x for x in (note, note_d) if x)
            if bench == NEG:
                if run_config is not None:
                    runner, route = neg_runner(run_config, where)
                    if not route:
                        no_route.append(where)
                else:                               # a smoke without run_config.json: the rows' own
                    recorded = {r["row"].get("cut_retry_runner") for r in here}
                    if len(recorded) != 1 or None in recorded:
                        raise Refused(f"{where}: no run_config.json, and its rows do not all record one "
                                      "cut_retry_runner — which length rows are unfinished cannot be told")
                    runner = bool(recorded.pop())
                mark_neg_unfinished(here, runner, where)
        basis = cost_basis(bench, rows)
        try:
            cr.usage_criteria(uc_rows(rows, basis), label)              # the same refusals as a report
        except cr.NotAvailable as why:
            raise Refused(str(why))
        price_rows(bench, rows, label, basis)
    except Pending as why:
        return dict(cell, status=f"pending: {why}")
    except Refused as why:
        return dict(cell, status=f"refused: {why}")
    extremes = price_extremes(label)
    if extremes:                                    # projected at the peak rate; off-peak beside it
        for r in rows:
            r["cost"], r["cost_off"] = cost_at(r["p"], r["c"], extremes[0]), cost_at(r["p"], r["c"], extremes[1])
    groups = by_stratum(rows)

    def per_stratum(key):
        pooled = statistics.mean(r[key] for r in rows)
        return {s: (statistics.mean(r[key] for r in groups[s]) if groups.get(s) else pooled) for s in spec["strata"]}

    mean, lat = per_stratum("cost"), per_stratum("lat")
    n = {s: b["n"] for s, b in spec["strata"].items()}
    N = {s: b["N"] for s, b in spec["strata"].items()}
    smoked = sum(1 for s in spec["strata"] if groups.get(s))
    provider, provider_rows, ratio = price_check(rows, label, basis)
    thinking = any((r["row"].get(k) or 0) > 0 for r in rows
                   for k in ("reasoning_tokens", "billed_reasoning_tokens", "reasoning_chars"))
    flags = [f"ROUGH: {len(rows)} smoke rows"]
    flags += [f"pooled mean for {len(spec['strata']) - smoked} of {len(spec['strata'])} strata"] \
        if smoked < len(spec["strata"]) else []
    flags += ["reasoning tokens billed — cost per row can swing"] if thinking else []
    flags += [f"{sum(r['failed'] for r in rows)} failed"] if any(r["failed"] for r in rows) else []
    flags += [f"{sum(r['unfinished'] for r in rows)} unfinished"] if any(r["unfinished"] for r in rows) else []
    flags += [f"{len({r['config'] for r in rows})} configs among the smoke rows"] \
        if len({r["config"] for r in rows}) > 1 else []
    flags += [f"{sum(r['forced_odd'] for r in rows)} forced answers filled their cap or reasoned again"] \
        if any(r["forced_odd"] for r in rows) else []
    flags += [f"no run_config.json in {', '.join(no_run_config)}: route unverified"] if no_run_config else []
    flags += [f"run_config.json in {', '.join(no_route)} records no route: route unverified"] if no_route else []
    flags += [note] if note else []
    cell.update({
        "status": "projected", "model": label.split("@")[0], "family": family_of(label), "price_label": label,
        "price_source": price_source(label), "cost_basis": basis, "smoke_rows": len(rows),
        "strata_smoked": smoked, "strata": len(spec["strata"]), "fraction": spec.get("fraction"),
        "n_sample": sum(n.values()), "N_total": sum(N.values()),
        "usd_per_row_mean": statistics.mean(r["cost"] for r in rows),
        "proj_sample_usd": sum(n[s] * mean[s] for s in n), "proj_full_usd": sum(N[s] * mean[s] for s in N),
        "proj_sample_call_hours": sum(n[s] * lat[s] for s in n) / 3600,
        "provider_usd": provider, "provider_usd_rows": provider_rows, "list_over_provider": ratio})
    if extremes:
        off = per_stratum("cost_off")
        cell.update({"price_basis": f"peak {extremes[0]} (upper bound); off-peak {extremes[1]}",
                     "proj_sample_offpeak_usd": sum(n[s] * off[s] for s in n),
                     "proj_full_offpeak_usd": sum(N[s] * off[s] for s in N)})
        flags.insert(1, f"PEAK price, the upper bound — off-peak ${cell['proj_sample_offpeak_usd']:.4f} sample, "
                        f"${cell['proj_full_offpeak_usd']:.3f} full")
    cell["flags"] = "; ".join(flags)
    return cell


# ── output ─────────────────────────────────────────────────────────────────────────────────────

REPORT_COLUMNS = [
    "benchmark", "folder", "sample", "status", "label", "model", "family", "price_label", "price_source",
    "price_note", "fraction", "N_total", "n_sample", "rows", "rows_missing", "strata", "strata_empty",
    "strata_empty_names", "scored_rows", "acc_aggregation", "acc_est", "acc_ci_lo", "acc_ci_hi", "acc_by_task_est", "anls_est",
    "anls_ci_lo", "anls_ci_hi", "cost_basis", "sample_cost_usd", "est_full_cost_usd", "est_full_cost_ci_lo",
    "est_full_cost_ci_hi", "alt_price_label", "est_full_cost_alt_usd", "usd_per_1k_correct_est",
    "usd_per_1k_correct_ci_lo", "usd_per_1k_correct_ci_hi", "est_full_prompt_tokens",
    "est_full_completion_tokens", "est_full_calls", "est_full_call_hours", "calls_without_usage",
    "provider_usd", "provider_usd_rows", "list_over_provider", "output_tokens_mean", "output_tokens_p95",
    "reasoning_tokens_mean", "wrong_over_right_tokens", "tokens_note", "latency_p50_s", "latency_p95_s", "parse_ok_rate",
    "format_ok_rate", "off_format_rows", "has_marker_rate", "empty_rate", "failed_rate", "unfinished_rows",
    "forced_odd_rows", "truncation_rate", "retried_row_rate", "one_config",
    "drift_source", "drift_matched", "drift_unmatched", "drift_unmatched_why", "drift_unscored",
    "drift_unscored_why", "drift_acc_sample",
    "drift_acc_full", "drift_diff", "drift_sample_only", "drift_full_only", "drift_mcnemar_p",
    "drift_anls_sample", "drift_anls_full", "drift_note", "directory"]
PROJECT_COLUMNS = [
    "benchmark", "folder", "status", "model", "family", "price_label", "price_source", "cost_basis",
    "target_sample", "fraction", "smoke_rows", "strata_smoked", "strata", "n_sample", "N_total",
    "usd_per_row_mean", "proj_sample_usd", "proj_full_usd", "price_basis", "proj_sample_offpeak_usd",
    "proj_full_offpeak_usd", "proj_sample_call_hours", "provider_usd", "provider_usd_rows", "list_over_provider",
    "flags", "smoke_dirs"]


def fmt(value, digits=4):
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_csv(path, cells, columns):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for c in cells:
            writer.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()})


def missing_families(cells, benches):
    lines = []
    for bench in benches:
        have = {c.get("family") or family_of(c["folder"]) for c in cells if c["benchmark"] == bench}
        gone = [f for f in PLANNED[bench] if f not in have]
        if gone:
            lines.append(f"  {bench}: {', '.join(gone)}")
    return lines


def print_report(cells, benches):
    print("== Sample estimates — every figure is an ESTIMATE from a stratified sample, never a full run.")
    print("   acc: the benchmark's own aggregate, 95% CI resampled within strata; $ full: scaled per stratum;")
    print("   format: has_marker, or on EmoBench the parsed rows whose letter names an option. — : no estimate")
    print("   (a stratum with no rows blanks every benchmark-level figure; the strata are named below).")
    head = f"{'benchmark':14} {'folder':38} {'sample':8} {'rows':>9} {'acc [95% CI]':>22} {'$ full est [95% CI]':>27} " \
           f"{'$/1k ok':>8} {'p50/p95 s':>11} {'parse':>6} {'format':>6} {'fail':>6} {'trunc':>6} {'drift':>16}"
    print(head)
    for c in cells:
        if not (c["status"] == "ok" or c["status"].startswith("partial")):
            continue
        acc = f"{fmt(c['acc_est'], 3)} [{fmt(c['acc_ci_lo'], 3)}-{fmt(c['acc_ci_hi'], 3)}]"
        cost = f"{fmt(c['est_full_cost_usd'], 2)} [{fmt(c['est_full_cost_ci_lo'], 2)}-{fmt(c['est_full_cost_ci_hi'], 2)}]"
        drift_ = (f"{c['drift_diff']:+.3f} (p={c['drift_mcnemar_p']:.2f})" if "drift_diff" in c
                  else "n/a")
        print(f"{c['benchmark']:14} {c['folder']:38} {c['sample']:8} {c['rows']:>4}/{c['n_sample']:<4} {acc:>22} "
              f"{cost:>27} {fmt(c['usd_per_1k_correct_est'], 3):>8} "
              f"{fmt(c['latency_p50_s'], 1)}/{fmt(c['latency_p95_s'], 1):>5} {fmt(c['parse_ok_rate'], 3):>6} "
              f"{fmt(c['format_ok_rate'], 3):>6} {fmt(c['failed_rate'], 3):>6} {fmt(c['truncation_rate'], 3):>6} "
              f"{drift_:>16}")
    print("\n== Tokens — compare within one model family only; tokenizers differ across families.")
    for fam in FAMILIES:
        mine = [c for c in cells if c.get("family") == fam and "output_tokens_mean" in c]
        for c in mine:
            print(f"  {fam:8} {c['benchmark']:14} out mean {fmt(c['output_tokens_mean'], 1)}, p95 "
                  f"{fmt(c['output_tokens_p95'])}, reasoning mean {fmt(c['reasoning_tokens_mean'])}, wrong/right "
                  f"{fmt(c['wrong_over_right_tokens'])}; est full {c['est_full_prompt_tokens']} in + "
                  f"{c['est_full_completion_tokens']} out (billed)")
    print("\n== Price table check — list price on the billed tokens over the provider's own dollars")
    for c in cells:
        if c.get("provider_usd_rows"):
            print(f"  {c['folder']:38} {c['price_label']:34} {fmt(c['list_over_provider'], 4)} over "
                  f"{c['provider_usd_rows']} rows")
    print("\n== Drift — sample vs the reported full run on the same items (rescored by the core's matcher)")
    for c in cells:
        if "drift_matched" in c or "drift_note" in c:
            print(f"  {c['benchmark']:14} {c['folder']:38} " + (
                f"matched {c['drift_matched']}, unmatched {c['drift_unmatched']} {c['drift_unmatched_why']}, "
                f"unscored {c['drift_unscored']} {c['drift_unscored_why']}; "
                f"acc {fmt(c.get('drift_acc_sample'), 3)} vs {fmt(c.get('drift_acc_full'), 3)}"
                if "drift_matched" in c else c["drift_note"]))
    others = [c for c in cells if not (c["status"] == "ok" or c["status"].startswith("partial"))]
    if others or any(c["status"].startswith("partial") for c in cells):
        print("\n== Not estimated, or partial")
        for c in cells:
            if c["status"] != "ok":
                print(f"  {c['benchmark']:14} {c['folder']:38} {c.get('sample', ''):8} {c['status']}")
    gone = missing_families(cells, benches)
    if gone:
        print("\n== Planned families with no sample results yet\n" + "\n".join(gone))


def print_projection(cells, benches):
    print("== Cost projection from SMOKE rows — ROUGH: a few rows per cell; read the flags before relying on one.")
    print("   per stratum: mean $ per smoke row x n_s (sample) and x N_s (whole benchmark); pooled mean where a")
    print("   stratum had no smoke row. Call-hours exclude pauses and back-off. DeepSeek is at its PEAK price,")
    print("   the upper bound; its off-peak figure is in the flags and the second total.")
    print(f"{'benchmark':14} {'folder':38} {'target':9} {'smoke':>5} {'strata':>7} {'$/row':>9} {'$ sample':>9} "
          f"{'$ full':>9} {'call-h':>7}  flags")
    totals = collections.Counter()
    for c in cells:
        if c["status"] != "projected":
            continue
        totals["sample"] += c["proj_sample_usd"]
        totals["full"] += c["proj_full_usd"]
        totals["sample_off"] += c.get("proj_sample_offpeak_usd", c["proj_sample_usd"])
        totals["full_off"] += c.get("proj_full_offpeak_usd", c["proj_full_usd"])
        print(f"{c['benchmark']:14} {c['folder']:38} {c['target_sample']:9} {c['smoke_rows']:>5} "
              f"{c['strata_smoked']:>3}/{c['strata']:<3} {c['usd_per_row_mean']:>9.6f} {c['proj_sample_usd']:>9.4f} "
              f"{c['proj_full_usd']:>9.3f} {c['proj_sample_call_hours']:>7.2f}  {c['flags']}")
    print(f"{'':14} {'TOTAL, DeepSeek at peak':38} {'':9} {'':>5} {'':>7} {'':>9} {totals['sample']:>9.4f} "
          f"{totals['full']:>9.3f}")
    print(f"{'':14} {'TOTAL, DeepSeek off-peak':38} {'':9} {'':>5} {'':>7} {'':>9} {totals['sample_off']:>9.4f} "
          f"{totals['full_off']:>9.3f}")
    print("\n== Price table check on the smoke rows — list price over the provider's own dollars")
    for c in cells:
        if c.get("provider_usd_rows"):
            print(f"  {c['folder']:38} {c['price_label']:34} {fmt(c['list_over_provider'], 4)} over "
                  f"{c['provider_usd_rows']} rows")
    rest = [c for c in cells if c["status"] != "projected"]
    if rest:
        print("\n== Not projected")
        for c in rest:
            print(f"  {c['benchmark']:14} {c['folder']:38} {c['status']}")
    gone = missing_families(cells, benches)
    if gone:
        print("\n== Planned families with no smoke rows yet\n" + "\n".join(gone))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--project", action="store_true", help="project cost from the smoke rows, before the runs")
    ap.add_argument("--root", default=REPO, help="repository root (tests point it at a fixture)")
    ap.add_argument("--out", help=f"CSV path; report mode defaults to {DEFAULT_OUT} under --root, "
                                  "--project writes one only when given")
    ap.add_argument("--bench", action="append", choices=sorted(BENCHES), help="limit to these benchmarks")
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP, help="bootstrap replicates")
    ap.add_argument("--no-drift", action="store_true", help="skip the full-run comparison")
    args = ap.parse_args(argv)
    if args.bench and not args.out and not args.project:
        ap.error(f"--bench without --out would overwrite {DEFAULT_OUT} with only {args.bench}; give --out")
    benches = args.bench or list(BENCHES)

    cells = []
    for bench in benches:
        found = cell_dirs(args.root, bench, smoke=args.project)
        for folder, dirs in found.items():
            if args.project:
                cells.append(project_cell(args.root, bench, folder, dirs))
            else:
                for name, directory in dirs:
                    cells.append(report_cell(args.root, bench, folder, name, directory, args.bootstrap,
                                             not args.no_drift))

    if args.project:
        print_projection(cells, benches)
        if args.out:
            write_csv(args.out, cells, PROJECT_COLUMNS)
            print(f"\nwritten: {args.out}")
    else:
        if not cells:
            print("No results_sample<N>/ directory with rows yet — nothing to estimate, nothing written.")
            return 0
        print_report(cells, benches)
        out = args.out or os.path.join(args.root, DEFAULT_OUT)
        write_csv(out, cells, REPORT_COLUMNS)
        print(f"\nwritten: {out}")
    return 1 if any(c["status"].startswith("refused") for c in cells) else 0


if __name__ == "__main__":
    sys.exit(main())
