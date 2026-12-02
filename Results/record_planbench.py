#!/usr/bin/env python3
"""Record PlanBench's FULL RUN in both workbooks.

    python3 Results/record_planbench.py            # write Tempo_results.xlsx and Final_result.xlsx
    python3 Results/record_planbench.py --dry-run  # compute and diff, write nothing
    python3 Results/result_rows.py                 # then: highlight the result row, write the notes

Layer 4 of the sync pass, run after the user confirmed the five full runs on 2026-12-01. It writes
one sheet, `PlanBench`, after `Multi-party Goal Tracking` — its score table only — and removes the
`PlanBench (pilot)` sheet it replaces (the pilot's numbers stay on the benchmark page). **Every other
cell is left alone**, and the script proves it before it writes. Re-running replaces that sheet and
nothing else. How each column was run is written under the table by `Results/result_rows.py`, from
`Results/sheet_notes.py`; this script checks that the settings stated there match the config every
row of the run recorded.

The numbers are recomputed from each model's `results/<slug>_scored.jsonl` — the rows
`plan_scorer.py` (`pb_lenient_v2`) wrote — and must equal the scorer's own by-task table. A task row
is correct ÷ rows over every domain shipping the task; `Overall Score` is correct ÷ rows over all of
them, pooled. The two `obfuscated_deceptive_logistics` slices score 0 for every model by construction
(upstream's parser is broken) and are in no row, as in that table. Every model must be scored on the
same rows, each under one config: Qwen's 386 rows under the later prompt wording, and its 4 rows that
were never written, are all in those two slices (planbench.md § Run order).
"""
import argparse
import collections
import csv
import glob
import json
import os

from openpyxl import load_workbook
from openpyxl.styles import Font

import result_rows as rr
import sheet_notes as sn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.path.join(ROOT, "Transition_processes_benchmarks", "LLMs-Planning_bench")
TEMPO, FINAL = rr.TEMPO, rr.FINAL
SHEET = "PlanBench"
REPLACES = "PlanBench (pilot)"
AFTER = "Multi-party Goal Tracking"
SAMPLE, ROWS_PER_MODEL, SCORER = "full", 15568, "pb_lenient_v2"
BROKEN = "obfuscated_deceptive_logistics"
SOURCE = {"Gemini": "PLAN_Gemini_Flash3.5lite_OpenRouter/results",
          "OpenAI": "PLAN_GPT_5.6_Luna/results",
          "Qwen": "PLAN_Qwen_DeepInfra/results",
          "Gemma": "PLAN_Gemma_DeepInfra/results",
          "Deepseek": "PLAN_Deepseek/results"}
TEMPO_COLS = ["Gemini", "OpenAI", "XAI", "Qwen", "Gemma", "Deepseek"]
FINAL_COLS = ["Gemini", "OpenAI", "Qwen", "Gemma", "Deepseek"]
FINAL_MODEL = {"Gemini": "gemini-3.5-flash-lite", "OpenAI": "gpt-5.6-luna", "Qwen": "Qwen/Qwen3.5-9B",
               "Gemma": "google/gemma-4-31B-it", "Deepseek": "deepseek-reasoner"}
TEMPO_MODEL = {"Gemini": "gemini-3.5-flash-lite (OpenRouter, minimal)", "OpenAI": "gpt-5.6-luna (effort=low)",
               "XAI": "grok-3-mini",
               "Qwen": "Qwen/Qwen3.5-9B (DeepInfra, reasoning off, prompt ceiling, cut retry)",
               "Gemma": "google/gemma-4-31B-it (DeepInfra)",
               "Deepseek": "deepseek-flash (prompt ceiling, cut retry)"}
LLM_PLANS = "task_3_plan_verification_with_llm_plans"
TASKS = ["task_1_plan_generation", "task_2_plan_optimality", "task_3_plan_verification",
         LLM_PLANS, "task_4_plan_reuse", "task_5_plan_generalization",
         "task_6_replanning", "task_7_plan_execution", "task_8_1_goal_shuffling", "task_8_2_full_to_partial",
         "task_8_3_partial_to_full"]


def one(folder, pattern):
    files = glob.glob(os.path.join(BENCH, folder, pattern))
    assert len(files) == 1, (folder, pattern, files)
    return files[0]


def configs(folder):
    """{uid: config as recorded on the row} from the shard files the scorer read."""
    out = {}
    for path in sorted(glob.glob(os.path.join(BENCH, folder, "*_shard*of5.jsonl"))):
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    out[row["uid"]] = json.dumps(row["config"], sort_keys=True)
    return out


def check_settings(slot, config):
    """The settings Results/sheet_notes.py states for this column must be what the rows ran under."""
    stated = sn.SHEETS[SHEET]["settings"][slot]
    params = config["params"]
    assert stated["model"].split()[0] == config["model"], (slot, stated["model"], config["model"])
    cap = params.get("max_tokens", params.get("max_completion_tokens"))
    assert f"{cap:,}" in stated["max_tokens"] or str(cap) in stated["max_tokens"], (slot, cap, stated["max_tokens"])
    assert str(params.get("seed")) in stated["seed"], (slot, params.get("seed"), stated["seed"])
    if "temperature" in params:
        assert str(params["temperature"]) in stated["temperature"], (slot, params["temperature"], stated["temperature"])
    else:
        assert "unset" in stated["temperature"], (slot, stated["temperature"])
    assert ("cut_retry" in config) == stated["retries"].lower().startswith("cut retry"), (slot, stated["retries"])


def collect():
    """{slot: (values {task: accuracy}, facts)} — refuses anything but the whole full run, scored on
    the same rows for every model, each model's scored rows under one config."""
    out, scored_uids, every = {}, {}, {}
    for slot, folder in SOURCE.items():
        path = one(folder, "*_scored.jsonl")
        with open(path) as fh:
            every[slot] = (path, [json.loads(line) for line in fh if line.strip()])
    universe = set().union(*({r["uid"] for r in rows} for _, rows in every.values()))
    assert len(universe) == ROWS_PER_MODEL, f"{len(universe)} distinct rows across the models, not {ROWS_PER_MODEL}"
    for slot, folder in SOURCE.items():
        path, rows = every[slot]
        assert len(rows) == len({r["uid"] for r in rows}), (slot, "duplicate uids")
        assert {r["sample"] for r in rows} == {SAMPLE}, (slot, "not the full run")
        assert {r["scorer"] for r in rows} == {SCORER}, (slot, "not one scorer, or not", SCORER)
        missing = universe - {r["uid"] for r in rows}
        assert all(u.startswith(BROKEN + "|") for u in missing), (slot, "rows missing from scored slices")
        scored = [r for r in rows if r["domain"] != BROKEN]
        unscored = [r for r in rows if r["domain"] == BROKEN]
        cfg = configs(folder)
        assert set(cfg) == {r["uid"] for r in rows}, (slot, "scored rows and shard rows differ")
        run_configs = {cfg[r["uid"]] for r in scored}
        assert len(run_configs) == 1, (slot, f"scored rows ran under {len(run_configs)} configs")
        config = json.loads(next(iter(run_configs)))
        check_settings(slot, config)
        n, right = collections.Counter(r["task"] for r in scored), collections.Counter(
            r["task"] for r in scored if r["correct"])
        assert sorted(n) == sorted(TASKS), (slot, sorted(n))
        with open(one(folder, "*_scores_by_task.csv")) as fh:   # the scorer's own table must say the same
            table = {r["task"]: (int(r["rows"]), int(r["correct"])) for r in csv.DictReader(fh)}
        assert table == {t: (n[t], right[t]) for t in TASKS}, (slot, "scored rows and by-task table differ")
        scored_uids[slot] = {r["uid"] for r in scored}
        values = {t: round(right[t] / n[t], 4) for t in TASKS}
        facts = {"path": os.path.relpath(path, ROOT), "n": dict(n), "rows": sum(n.values()),
                 "correct": sum(right.values()), "written": len(rows), "missing": len(missing),
                 "empty_scored": sum(1 for r in scored if r["empty"]),
                 "cut_scored": sum(1 for r in scored if r["finish_reason"] == "length"),
                 "other_configs_unscored": len({cfg[r["uid"]] for r in unscored} - run_configs)}
        out[slot] = (values, facts)
    first = next(iter(scored_uids.values()))
    assert all(u == first for u in scored_uids.values()), "the models were not scored on the same rows"
    total = len(first)
    label = f"Overall Score (pooled, {total:,} rows)"
    for values, facts in out.values():
        values[label] = round(facts["correct"] / facts["rows"], 4)
    return out, label


def write_sheet(wb, columns, config, data, label):
    for name in (SHEET, REPLACES):
        if name in wb.sheetnames:
            del wb[name]
    ws = wb.create_sheet(SHEET, index=wb.sheetnames.index(AFTER) + 1)
    ws.cell(1, 1, "Splits")
    ws.cell(2, 1, "Model / config" if len(columns) == len(TEMPO_COLS) else "Model")
    for j, col in enumerate(columns, 2):
        ws.cell(1, j, col)
        ws.cell(2, j, config[col])
    for c in range(1, len(columns) + 2):
        rr.style(ws.cell(1, c), rr.HEAD)
        rr.style(ws.cell(2, c), rr.CONF)
    for i, row in enumerate(TASKS + [label], 3):
        bold = row == label
        ws.cell(i, 1, row).font = Font(bold=bold)
        for j, col in enumerate(columns, 2):
            cell = ws.cell(i, j, data[col][0][row] if col in data else None)
            cell.number_format = rr.NUM
            cell.font = Font(bold=bold)
    ws.column_dimensions["A"].width = 40
    for j in range(2, len(columns) + 2):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = 13
    ws.row_dimensions[2].height = 52
    ws.freeze_panes = "B3"


def diff(before_path, after_wb):
    """Every cell of `before_path` outside the PlanBench sheets must be unchanged — value and style."""
    before = load_workbook(before_path)
    ours = {SHEET, REPLACES}
    notes = []
    assert [s for s in before.sheetnames if s not in ours] == [s for s in after_wb.sheetnames if s not in ours], \
        f"sheet order changed: {before.sheetnames} -> {after_wb.sheetnames}"
    for name in before.sheetnames:
        if name in ours:
            continue
        a, b = before[name], after_wb[name]
        for r in range(1, a.max_row + 1):
            for c in range(1, a.max_column + 1):
                if rr._key(a.cell(r, c)) != rr._key(b.cell(r, c)):
                    raise SystemExit(f"{before_path} › {name} › R{r}C{c}: {a.cell(r, c).value!r} -> {b.cell(r, c).value!r}")
        notes.append(f"{name}: {a.max_row} rows checked, unchanged")
    return notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    data, label = collect()
    for slot, (values, facts) in data.items():
        print(f"{slot:9} {facts['correct']:6,} of {facts['rows']:,} = {values[label]:.4f}  "
              f"({facts['written']:,} rows written; scored rows: {facts['empty_scored']} empty, "
              f"{facts['cut_scored']} cut at the cap)  {facts['path']}")
    built = {}
    for path, columns, config in ((TEMPO, TEMPO_COLS, TEMPO_MODEL), (FINAL, FINAL_COLS, FINAL_MODEL)):
        wb = load_workbook(path)
        write_sheet(wb, columns, config, data, label)
        for note in diff(path, wb):
            print(f"{os.path.basename(path)} › {note}")
        built[path] = wb
    # a Final cell that differs from Tempo's stops build_results_db.py; stop here instead
    for i, row in enumerate(TASKS + [label], 3):
        for col in FINAL_COLS:
            a = built[TEMPO][SHEET].cell(i, TEMPO_COLS.index(col) + 2).value
            b = built[FINAL][SHEET].cell(i, FINAL_COLS.index(col) + 2).value
            assert a == b, (row, col, a, b)
    if args.dry_run:
        print("dry run: nothing written")
        return
    for path, wb in built.items():
        rr.save(wb, path)
    print("next: python3 Results/result_rows.py, then python3 .claude/scripts/build_results_db.py")


if __name__ == "__main__":
    main()
