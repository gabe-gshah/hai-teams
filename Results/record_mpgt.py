#!/usr/bin/env python3
"""Record mpgt-eval (Multi-party Goal Tracking) in both workbooks.

    python3 Results/record_mpgt.py            # write Tempo_results.xlsx and Final_result.xlsx
    python3 Results/record_mpgt.py --dry-run  # compute and diff, write nothing

Layer 4 of the sync pass (`.claude/references/sync-and-consistency.md`), run only after the user has
confirmed the run (2026-11-13). It writes one sheet, `Multi-party Goal Tracking`, right after
`Awareness` (the transition benchmarks together) — its score table only; **every other cell is left
alone**, and the script proves it before it writes — each pre-existing cell is compared with the file
it came from, and a difference stops the run. Re-running replaces that sheet and nothing else. How
each column was run and what the benchmark is are written under the table by `Results/result_rows.py`,
from `Results/sheet_notes.py` (since 2026-12-01; they were rows of a `Provenance` sheet before).

The numbers are `mpgt_eval_core.summarize` on each model's rows on disk — the benchmark's one scorer,
`mpgt_lenient_v4` — never another summary. A style is slots correct / slots, an unread slot counted
wrong; `dst` and `goal` are the plain mean of the six styles, as the benchmark page reports them.
Upstream defines no composite, so this script writes no overall row: the sheet's highlighted
`Overall Score (mean of dst and goal)` is ours, added by `Results/result_rows.py` — run it after
this (it also writes the notes under the table), then `python3 .claude/scripts/build_results_db.py` rebuilds `results.db` from these.
"""
import argparse
import collections
import copy
import json
import os
import shutil
import sys
import tempfile

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.path.join(ROOT, "Transition_processes_benchmarks", "Multi-party_Goal_Tracking_bench")
sys.path.insert(0, BENCH)
import mpgt_eval_core as mp  # noqa: E402

TEMPO = os.path.join(HERE, "Tempo_results.xlsx")
FINAL = os.path.join(HERE, "Final_result.xlsx")
SHEET = "Multi-party Goal Tracking"
AFTER = "Awareness"
FOLDER = {"Gemini": "MPGT_Gemini_Flash3.5lite_OpenRouter", "OpenAI": "MPGT_GPT_5.6_Luna",
          "Qwen": "MPGT_Qwen_DeepInfra", "Gemma": "MPGT_Gemma_DeepInfra", "Deepseek": "MPGT_Deepseek"}
TEMPO_COLS = ["Gemini", "OpenAI", "XAI", "Qwen", "Gemma", "Deepseek"]
FINAL_COLS = ["Gemini", "OpenAI", "Qwen", "Gemma", "Deepseek"]
FINAL_MODEL = {"Gemini": "gemini-3.5-flash-lite", "OpenAI": "gpt-5.6-luna", "Qwen": "Qwen/Qwen3.5-9B",
               "Gemma": "google/gemma-4-31B-it", "Deepseek": "deepseek-reasoner"}
TEMPO_MODEL = {"Gemini": "gemini-3.5-flash-lite (OpenRouter, minimal)", "OpenAI": "gpt-5.6-luna (effort=low)",
               "XAI": "grok-3-mini", "Qwen": "Qwen/Qwen3.5-9B (DeepInfra, reasoning off, forced answer past 8192)",
               "Gemma": "google/gemma-4-31B-it (DeepInfra)",
               "Deepseek": "deepseek-flash (prompt ceiling, reasoning budget 8192)"}
# build_results_db.py reads these labels: SECTIONS maps each header to its group row, GROUP_ROWS holds both
SECTION = {"dst": "Dialogue state tracking (DST), zero-shot", "goal": "Goal tracking, zero-shot"}
GROUP = {"dst": "dst (mean of 6 styles)", "goal": "goal (mean of 6 styles)"}
ROWS = [label for task in ("dst", "goal")
        for label in [SECTION[task]] + [f"{task}_{s}" for s in mp.STYLES] + [GROUP[task]]]

HEAD = dict(font=Font(bold=True), fill=PatternFill("solid", fgColor="DDE5F0"),
            alignment=Alignment(horizontal="center", vertical="center", wrap_text=True))
CONF = dict(font=Font(size=9), fill=PatternFill("solid", fgColor="FFF4E0"),
            alignment=Alignment(horizontal="center", vertical="center", wrap_text=True))
SECT_FILL = PatternFill("solid", fgColor="F2F2F2")


def result_file(slot):
    folder = os.path.join(BENCH, FOLDER[slot], "results", "zero-shot")
    files = [f for f in os.listdir(folder) if f.endswith(".jsonl")]
    assert len(files) == 1, (slot, files)
    return os.path.join(folder, files[0])


def collect():
    """{slot: (values {row label: value}, facts)} — refuses a file that is not a whole, clean run."""
    out = {}
    for slot in FOLDER:
        path = result_file(slot)
        with open(path) as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        uids = {r["uid"] for r in rows}
        status = collections.Counter(r.get("status") for r in rows)
        assert len(rows) == len(uids) == 348 and status == {"ok": 348}, (slot, len(rows), len(uids), status)
        assert not any(not (r.get("response") or "").strip() for r in rows), (slot, "empty response")
        configs = {json.dumps(r.get("config"), sort_keys=True) for r in rows}
        assert len(configs) == 1, (slot, "more than one config", len(configs))
        summary = mp.summarize(rows)
        values = {}
        for task in ("dst", "goal"):
            s = summary[task]
            assert s["complete"], (slot, task, "INCOMPLETE")
            for style in mp.STYLES:
                values[f"{task}_{style}"] = round(s["styles"][style]["lenient"], 4)
            values[GROUP[task]] = round(s["mean_over_styles"], 4)
        facts = {"path": os.path.relpath(path, ROOT), "status": dict(status),
                 "finish": dict(collections.Counter(r.get("finish_reason") for r in rows)),
                 "forced": sum(1 for r in rows if r.get("forced_answer"))}
        out[slot] = (values, facts)
    return out


def style(cell, spec):
    cell.font, cell.fill, cell.alignment = copy.copy(spec["font"]), copy.copy(spec["fill"]), copy.copy(spec["alignment"])


def write_sheet(wb, columns, config, data):
    if SHEET in wb.sheetnames:
        del wb[SHEET]
    ws = wb.create_sheet(SHEET, index=wb.sheetnames.index(AFTER) + 1)
    ws.cell(1, 1, "Splits")
    ws.cell(2, 1, "Model / config" if len(columns) == len(TEMPO_COLS) else "Model")
    for j, col in enumerate(columns, 2):
        ws.cell(1, j, col)
        ws.cell(2, j, config[col])
    for c in range(1, len(columns) + 2):
        style(ws.cell(1, c), HEAD)
        style(ws.cell(2, c), CONF)
    for i, label in enumerate(ROWS, 3):
        if label in SECTION.values():
            cell = ws.cell(i, 1, label)
            cell.font, cell.fill = Font(bold=True), copy.copy(SECT_FILL)
            for j in range(2, len(columns) + 2):
                ws.cell(i, j).fill = copy.copy(SECT_FILL)
            continue
        bold = label in GROUP.values()
        ws.cell(i, 1, label).font = Font(bold=bold)
        for j, col in enumerate(columns, 2):
            cell = ws.cell(i, j, data[col][0][label] if col in data else None)
            cell.number_format = "0.0000"
            cell.font = Font(bold=bold)
    ws.column_dimensions["A"].width = 38
    for j in range(2, len(columns) + 2):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = 13
    ws.row_dimensions[2].height = 52
    ws.freeze_panes = "B3"


def _key(cell):
    # a cell's style proxies do not compare by value; the copies do
    return (cell.value, cell.number_format, copy.copy(cell.font), copy.copy(cell.fill), copy.copy(cell.alignment))


def diff(before_path, after_wb):
    """Every cell of `before_path` that is not ours must be unchanged — value and style. Returns notes."""
    before = load_workbook(before_path)
    notes = []
    kept = [s for s in after_wb.sheetnames if s != SHEET]
    assert [s for s in before.sheetnames if s != SHEET] == kept, f"sheet order changed: {before.sheetnames} -> {kept}"
    for name in before.sheetnames:
        if name == SHEET:
            continue
        a, b = before[name], after_wb[name]
        for r in range(1, a.max_row + 1):
            for c in range(1, a.max_column + 1):
                if _key(a.cell(r, c)) != _key(b.cell(r, c)):
                    raise SystemExit(f"{before_path} › {name} › R{r}C{c}: {a.cell(r, c).value!r} -> {b.cell(r, c).value!r}")
        notes.append(f"{name}: {a.max_row} rows checked, unchanged")
    return notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    data = collect()
    for slot, (values, facts) in data.items():
        print(f"{slot:9} dst {values[GROUP['dst']]:.4f}  goal {values[GROUP['goal']]:.4f}  {facts['path']}")
    built = {}
    for path, columns, config in ((TEMPO, TEMPO_COLS, TEMPO_MODEL), (FINAL, FINAL_COLS, FINAL_MODEL)):
        wb = load_workbook(path)
        write_sheet(wb, columns, config, data)
        for note in diff(path, wb):
            print(f"{os.path.basename(path)} › {note}")
        built[path] = wb
    # a Final cell that differs from Tempo's stops build_results_db.py; stop here instead
    for i, label in enumerate(ROWS, 3):
        for col in FINAL_COLS:
            a = built[TEMPO][SHEET].cell(i, TEMPO_COLS.index(col) + 2).value
            b = built[FINAL][SHEET].cell(i, FINAL_COLS.index(col) + 2).value
            assert a == b, (label, col, a, b)
    if args.dry_run:
        print("dry run: nothing written")
        return
    for path, wb in built.items():
        fd, tmp = tempfile.mkstemp(suffix=".xlsx", dir=HERE)
        os.close(fd)
        try:
            wb.save(tmp)
            shutil.move(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        print(f"written: {path}")


if __name__ == "__main__":
    main()
