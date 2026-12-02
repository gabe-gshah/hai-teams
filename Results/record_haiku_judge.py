#!/usr/bin/env python3
"""Record the Haiku 5.5-judged MultiChallenge and Wonderbread scores in both workbooks.

    python3 Results/record_haiku_judge.py            # write Tempo_results.xlsx and Final_result.xlsx
    python3 Results/record_haiku_judge.py --dry-run  # compute and diff, write nothing

Layer 4 of the sync pass (`.claude/references/sync-and-consistency.md`), run only after the user has
confirmed the runs. It writes two sheets, `MultiChallenge` after `PlanBench` and `Wonderbread` after
it — their score tables only; **every other cell is left alone**, and the script proves it before it
writes — each pre-existing cell is compared with the file it came from, and a difference stops the
run. Re-running replaces those two sheets and nothing else. How each column was run and what the
benchmark is are written under the table by `Results/result_rows.py`, from `Results/sheet_notes.py`
(since 2026-12-01; they were rows of a `Provenance` sheet before).

The numbers are `build_judge_summary.collect()`, the computation behind `Haiku_judge_summary.md`:
rebuilt from the judge rows on disk, never from another summary. MultiChallenge values are fractions
(0.4 = 40 %) like every other sheet. Wonderbread QA is judged 1-3 where **1 is best**, so the row
labels carry the direction; SOP is higher-is-better. Wonderbread has no composite upstream, so this
script writes it no overall row: its highlighted `Overall Score (…)` is ours, added by
`Results/result_rows.py`, which also highlights MultiChallenge's — run it after this, then
`python3 .claude/scripts/build_results_db.py` rebuilds `results.db` from these.
"""
import argparse
import copy
import os
import shutil
import sys
import tempfile

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_judge_summary as bj  # noqa: E402

TEMPO = os.path.join(HERE, "Tempo_results.xlsx")
FINAL = os.path.join(HERE, "Final_result.xlsx")
SHEETS = ("MultiChallenge", "Wonderbread")
AFTER = {"MultiChallenge": "PlanBench", "Wonderbread": "MultiChallenge"}   # sheet order: action benchmarks last
SLOT = {"gemini-3.5-flash-lite": "Gemini", "gpt-5.6-luna": "OpenAI", "Qwen3.5-9B": "Qwen",
        "gemma-4-31B-it": "Gemma", "deepseek-flash": "Deepseek"}
TEMPO_COLS = ["Gemini", "OpenAI", "XAI", "Qwen", "Gemma", "Deepseek"]
FINAL_COLS = ["Gemini", "OpenAI", "Qwen", "Gemma", "Deepseek"]
FINAL_MODEL = {"Gemini": "gemini-3.5-flash-lite", "OpenAI": "gpt-5.6-luna", "Qwen": "Qwen/Qwen3.5-9B",
               "Gemma": "google/gemma-4-31B-it", "Deepseek": "deepseek-reasoner"}
# Tempo row 2: the model and config that produced the column on THIS sheet (Qwen's route differs by sheet)
TEMPO_MODEL = {
    "MultiChallenge": {"Gemini": "gemini-3.5-flash-lite (OpenRouter, minimal)", "OpenAI": "gpt-5.6-luna (effort=low)",
                       "XAI": "grok-3-mini", "Qwen": "Qwen/Qwen3.5-9B (Together, reasoning off)",
                       "Gemma": "google/gemma-4-31B-it (DeepInfra)", "Deepseek": "deepseek-flash (prompt ceiling)"},
    "Wonderbread": {"Gemini": "gemini-3.5-flash-lite (OpenRouter, minimal)", "OpenAI": "gpt-5.6-luna (effort=low)",
                    "XAI": "grok-3-mini", "Qwen": "Qwen/Qwen3.5-9B (DeepInfra, reasoning off, 30-image cap)",
                    "Gemma": "google/gemma-4-31B-it (DeepInfra, 32-image cap)",
                    "Deepseek": "deepseek-flash (text-only: not run)"},
}
MC_ROWS = list(bj.AXES) + ["Overall Score (macro-avg of 4 axes)", "Overall (micro)"]
QA_ROWS = {c: f"qa_{c} (1-3, 1 = best)" for c in bj.wb.QA_CRITERIA}
SOP_ROWS = {k: f"sop_{k}" for k in ("precision", "recall", "f1", "ordering")}
WB_ROWS = list(QA_ROWS.values()) + list(SOP_ROWS.values())

HEAD = dict(font=Font(bold=True), fill=PatternFill("solid", fgColor="DDE5F0"),
            alignment=Alignment(horizontal="center", vertical="center", wrap_text=True))
CONF = dict(font=Font(size=9), fill=PatternFill("solid", fgColor="FFF4E0"),
            alignment=Alignment(horizontal="center", vertical="center", wrap_text=True))


def values(T):
    """{sheet: {row label: {slot: value or None}}} — fractions for MultiChallenge, scale units for QA."""
    mc, wb = {r: {} for r in MC_ROWS}, {r: {} for r in WB_ROWS}
    for t in T:
        slot = SLOT[t["model"]]
        m = t["mc"]
        for a in bj.AXES:
            mc[a][slot] = round(m["axes"][a] / 100, 4)
        mc["Overall Score (macro-avg of 4 axes)"][slot] = round(m["macro"] / 100, 4)
        mc["Overall (micro)"][slot] = round(m["micro"] / 100, 4)
        for c, label in QA_ROWS.items():
            wb[label][slot] = round(t["qa"][c], 4) if t["qa"] else None
        for k, label in SOP_ROWS.items():
            wb[label][slot] = round(t["sop"][k], 4) if t["sop"] else None
    return {"MultiChallenge": mc, "Wonderbread": wb}


def style(cell, spec):
    cell.font, cell.fill, cell.alignment = copy.copy(spec["font"]), copy.copy(spec["fill"]), copy.copy(spec["alignment"])


def write_sheet(wb, name, columns, config, rows, data):
    if name in wb.sheetnames:
        del wb[name]
    ws = wb.create_sheet(name, index=wb.sheetnames.index(AFTER[name]) + 1)
    ws.cell(1, 1, "Splits")
    ws.cell(2, 1, "Model / config" if len(columns) == len(TEMPO_COLS) else "Model")
    for j, col in enumerate(columns, 2):
        ws.cell(1, j, col)
        ws.cell(2, j, config[col])
    for c in range(1, len(columns) + 2):
        style(ws.cell(1, c), HEAD)
        style(ws.cell(2, c), CONF)
    for i, label in enumerate(rows, 3):
        bold = label.startswith("Overall Score")
        ws.cell(i, 1, label).font = Font(bold=bold)
        for j, col in enumerate(columns, 2):
            cell = ws.cell(i, j, data[label].get(col))
            cell.number_format = "0.0000"
            cell.font = Font(bold=bold)
    ws.column_dimensions["A"].width = 38
    for j in range(2, len(columns) + 2):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = 13
    ws.row_dimensions[2].height = 52
    ws.freeze_panes = "B3"


def diff(before_path, after_wb):
    """Every cell of `before_path` that is not ours must be unchanged — value and style. Returns notes."""
    before = load_workbook(before_path)
    notes = []
    kept = [s for s in after_wb.sheetnames if s not in SHEETS]
    assert [s for s in before.sheetnames if s not in SHEETS] == kept, f"sheet order changed: {before.sheetnames} -> {kept}"
    for name in kept:                                # on a re-run our own two sheets exist before, too
        a, b = before[name], after_wb[name]
        rows = a.max_row
        for r in range(1, rows + 1):
            for c in range(1, a.max_column + 1):
                x, y = a.cell(r, c), b.cell(r, c)
                # a cell's style proxies do not compare by value; the copies do
                if (x.value != y.value or x.number_format != y.number_format
                        or copy.copy(x.font) != copy.copy(y.font) or copy.copy(x.fill) != copy.copy(y.fill)
                        or copy.copy(x.alignment) != copy.copy(y.alignment)):
                    raise SystemExit(f"{before_path} › {name} › R{r}C{c}: {x.value!r} -> {y.value!r}")
        notes.append(f"{name}: {rows} rows checked, unchanged")
    return notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    T = bj.collect({bj.SKIPPED_QID})
    data = values(T)
    rows_of = {"MultiChallenge": MC_ROWS, "Wonderbread": WB_ROWS}
    built = {}
    for path, columns, model_row in ((TEMPO, TEMPO_COLS, None), (FINAL, FINAL_COLS, FINAL_MODEL)):
        wb = load_workbook(path)
        for name in SHEETS:
            config = TEMPO_MODEL[name] if model_row is None else model_row
            write_sheet(wb, name, columns, config, rows_of[name], data[name])
        for note in diff(path, wb):
            print(f"{os.path.basename(path)} › {note}")
        built[path] = wb
    # a Final cell that differs from Tempo's stops build_results_db.py; stop here instead
    for name in SHEETS:
        for label in rows_of[name]:
            for col in FINAL_COLS:
                a = built[TEMPO][name].cell(rows_of[name].index(label) + 3, TEMPO_COLS.index(col) + 2).value
                b = built[FINAL][name].cell(rows_of[name].index(label) + 3, FINAL_COLS.index(col) + 2).value
                assert a == b, (name, label, col, a, b)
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
