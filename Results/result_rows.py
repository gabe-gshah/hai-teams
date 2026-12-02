#!/usr/bin/env python3
"""Everything on a benchmark sheet except its scores: the result row and its highlight, and the
notes under the table — how each column was run and what the benchmark is.

    python3 Results/result_rows.py            # write Tempo_results.xlsx and Final_result.xlsx
    python3 Results/result_rows.py --dry-run  # compute and diff, write nothing

The user's instruction, 2026-11-13: every benchmark has one row that is its result, and that row is
highlighted. On a sheet recorded with such a row this script only highlights it — the row labelled
`Overall Score…`, and `Overall accuracy` on DocVQA. Where upstream defines no composite the row is
ours (`DERIVED`): computed here from the sheet's own rows, written into the sheet under a label that
states its formula, and recomputed on every run. `Final_result.xlsx` also gets a `Summary` sheet,
the result rows copied one line a benchmark.

The user's instruction, 2026-12-01: one sheet per benchmark, and under its scores what the benchmark
is and how each model was run. Below the score table, after one blank row, this script writes three
blocks from `Results/sheet_notes.py`, the one place their text lives: `How each column was run` (one
row per setting, a cell per model column), `About this benchmark`, and `Notes`. What the workbook as
a whole is goes under the Summary (Final_result) and on a first `About` sheet (Tempo_results). They
replace the `Provenance` sheet, which this script deletes. The blocks are rewritten on every run.

**Run it after any recorder** — `record_*.py` recreate their sheet without the highlight or the
notes, and a derived row goes stale when the rows above it change. `build_results_db.py` reads the
highlighted row as `benchmarks.result_row` and the blocks as its `settings` and `notes` tables, and
stops unless each sheet has exactly one result row, every selected column states every setting, and
`Summary` agrees with the sheets. Before anything is written, every cell of every score table that is
not a result row's is compared with the file it came from; a difference stops the run.
"""
import argparse
import copy
import os
import shutil
import sys
import tempfile

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), ".claude", "scripts"))
import build_results_db as rdb  # noqa: E402  — BENCHMARKS (name, group, sheet), RESULT_FILL, SUMMARY, *_HEAD
sys.path.insert(0, HERE)
import sheet_notes as sn  # noqa: E402  — the text of every block under a sheet

TEMPO = os.path.join(HERE, "Tempo_results.xlsx")
FINAL = os.path.join(HERE, "Final_result.xlsx")
NUM = "0.0000"
BESIDE = {"All_EM", "Overall (micro)", "ANLS"}   # metrics beside a result row; never bold like one


def _mean(values):
    return round(sum(values) / len(values), 4) if all(v is not None for v in values) else None


def _wonderbread(v):
    """QA is judged 1-3 where 1 is best: (3 - x) / 2 puts it on 0-1, higher better, like the SOP rows."""
    return _mean([(3 - x) / 2 if x is not None and label.startswith("qa_") else x
                  for label, x in v.items() if label.startswith(("qa_", "sop_"))])


# sheet -> the row this script computes: its label, the row it goes under, f({label: value}) for one column
DERIVED = {
    "NegotiationToM": dict(
        label="Overall Score (mean of the 4 rows above)", after="Intent_Macro_F1",
        f=lambda v: _mean([v[k] for k in ("Desire_EM", "Belief_EM", "Intent_Micro_F1", "Intent_Macro_F1")])),
    "Multi-party Goal Tracking": dict(
        label="Overall Score (mean of dst and goal)", after="goal (mean of 6 styles)",
        f=lambda v: _mean([v["dst (mean of 6 styles)"], v["goal (mean of 6 styles)"]])),
    "Wonderbread": dict(
        label="Overall Score (mean of 8 rows, QA as (3-x)/2)", after="sop_ordering", f=_wonderbread),
}
# what a result row is, in the words the Summary sheet shows beside it
READ_WITH = {
    "Big Bench Hard": "macro mean of the 20 tasks",
    "MMLU": "macro mean of the 13 subjects",
    "DocVQA": "binary accuracy; ANLS, upstream's graded metric, is beside it on the sheet",
    "Emo": "mean of the two groups, EU and EA",
    "NegotiationToM": "OURS, upstream has no composite: mean of desire EM, belief EM, intent micro F1 and "
                      "macro F1. All_EM is a separate metric and is not in it",
    "Awareness": "mean of the five dimensions",
    "PlanBench": "OURS, upstream reports each task on its own: correct ÷ rows over the 11 task rows, pooled",
    "Multi-party Goal Tracking": "OURS, upstream has no composite: mean of the two tasks, dst and goal",
    "MultiChallenge": "macro mean of the 4 axes; every cell is an LLM judge's grade (Haiku 5.5)",
    "Wonderbread": "OURS, upstream has no composite: mean of the 8 rows, QA (1-3, 1 best) first put on 0-1. "
                   "An LLM judge's grades (Haiku 5.5). Deepseek takes no images",
}

HEAD = dict(font=Font(bold=True), fill=PatternFill("solid", fgColor="DDE5F0"),
            alignment=Alignment(horizontal="center", vertical="center", wrap_text=True))
CONF = dict(font=Font(size=9), fill=PatternFill("solid", fgColor="FFF4E0"),
            alignment=Alignment(horizontal="center", vertical="center", wrap_text=True))
WRAP = Alignment(wrap_text=True, vertical="top")
RESULT = PatternFill("solid", fgColor=rdb.RESULT_FILL)
BLOCK = dict(font=Font(bold=True, color="1F3864"), fill=PatternFill("solid", fgColor="DDE5F0"),
             alignment=Alignment(vertical="center"))
FIELD = Font(bold=True, size=9)
SMALL = Font(size=9)
LABEL_WIDTH = 34                  # column A, once notes are under the table
MODEL_WIDTH = 24                  # a model column, wide enough for a setting
LINE = 12.5                       # points one line of 9-pt text needs


def style(cell, spec):
    cell.font, cell.fill, cell.alignment = copy.copy(spec["font"]), copy.copy(spec["fill"]), copy.copy(spec["alignment"])


def sheets(wb):
    """The benchmark sheets of this workbook, in the workbook's own order."""
    known = {sheet for _, _, sheet in rdb.BENCHMARKS if sheet}
    missing = known - set(wb.sheetnames)
    assert not missing, f"sheets build_results_db.py expects and the workbook lacks: {sorted(missing)}"
    return [s for s in wb.sheetnames if s in known]


def label_rows(ws):
    """{label: row} of the score table — never the notes under it."""
    out = {}
    for r in rdb.cw.table_rows(ws):
        label = ws.cell(r, 1).value
        assert label not in out, f"{ws.title}: row label {label!r} twice"
        out[label] = r
    return out


def columns(ws):
    """{header: column index} of the model columns — row 1, from column B."""
    return rdb.model_columns(ws)


def result_label(ws):
    """The one row that is this sheet's result. Exact labels, never a substring."""
    labels = label_rows(ws)
    if ws.title == "DocVQA":
        found = [k for k in labels if k == "Overall accuracy"]
    else:
        found = [k for k in labels if k == "Overall Score" or k.startswith("Overall Score (")]
    assert len(found) == 1, f"{ws.title}: {len(found)} candidate result rows {found}, expected 1"
    return found[0]


def apply(wb, tempo):
    """Write the derived rows, highlight each sheet's result row and nothing else, then the notes
    under the table. Returns what was done."""
    notes = []
    for name in sheets(wb):
        ws = wb[name]
        strip_notes(ws)
        cols = columns(ws)
        if name in DERIVED:
            d = DERIVED[name]
            rows = label_rows(ws)
            added = d["label"] not in rows
            if added:
                ws.insert_rows(rows[d["after"]] + 1)
                ws.cell(rows[d["after"]] + 1, 1, d["label"])
                rows = label_rows(ws)
            for c in cols.values():
                cell = ws.cell(rows[d["label"]], c)
                cell.value = d["f"]({k: ws.cell(r, c).value for k, r in rows.items() if k != d["label"]})
                cell.number_format = NUM
            notes.append(f"{name}: {'added' if added else 'recomputed'} {d['label']!r}")
        result = result_label(ws)
        for label, r in label_rows(ws).items():
            for c in [1, *cols.values()]:
                cell = ws.cell(r, c)
                if label == result:
                    cell.font, cell.fill = Font(bold=True), copy.copy(RESULT)
                elif rdb.highlighted(cell):
                    cell.fill = PatternFill(fill_type=None)
                if label in BESIDE:
                    cell.font = Font(bold=False)
        written = write_notes(ws, name, tempo)
        notes.append(f"{name}: result row {result!r}; notes under it: {written}")
    return notes


def lines(text, width):
    """Rough count of the lines `text` wraps to in a column `width` characters wide, at 9 pt."""
    per = max(8, int(width * 1.0))   # generous: a row a little tall beats clipped text
    return sum(max(1, -(-len(part) // per)) for part in str(text or "").split("\n"))


def strip_notes(ws):
    """Remove everything under the score table — this script's own blocks, rewritten after."""
    table = rdb.cw.table_rows(ws)
    end = table[-1] if table else 2
    for rng in list(ws.merged_cells.ranges):
        if rng.max_row > end:
            assert rng.min_row > end, f"{ws.title}: merged cells {rng} reach into the score table"
            ws.unmerge_cells(str(rng))
    if ws.max_row > end:
        ws.delete_rows(end + 1, ws.max_row - end)
    for r in list(ws.row_dimensions):
        if r > end:
            del ws.row_dimensions[r]


def block_head(ws, r, title, last):
    for c in range(1, last + 1):
        style(ws.cell(r, c, title if c == 1 else None), BLOCK)
    ws.row_dimensions[r].height = 18


def text_rows(ws, r, rows, last):
    """One row per (label, text): label in A, text in B spanning every column to `last`. Returns the
    next free row."""
    width = sum(ws.column_dimensions[get_column_letter(c)].width or 13 for c in range(2, last + 1))
    for label, body in rows:
        a = ws.cell(r, 1, label)
        a.font, a.alignment = copy.copy(FIELD), copy.copy(WRAP)
        b = ws.cell(r, 2, body)
        b.font, b.alignment = copy.copy(SMALL), copy.copy(WRAP)
        if last > 2:
            ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=last)
        ws.row_dimensions[r].height = LINE * max(lines(body, width), lines(label, LABEL_WIDTH))
        r += 1
    return r


def write_notes(ws, name, tempo):
    """The three blocks under the score table. Tempo_results' extra columns get no settings — their
    story is in Notes — and its Tempo-only notes are added there."""
    note = sn.SHEETS[name]
    cols = columns(ws)
    last = max(cols.values())
    ws.column_dimensions["A"].width = max(ws.column_dimensions["A"].width or 13, LABEL_WIDTH)
    for c in cols.values():
        ws.column_dimensions[get_column_letter(c)].width = MODEL_WIDTH
    missing = [col for col in cols if col in sn.SELECTED and col not in note["settings"]]
    assert not missing, f"{name}: Results/sheet_notes.py has no settings for {missing}"
    r = rdb.cw.table_rows(ws)[-1] + 2
    block_head(ws, r, rdb.SETTINGS_HEAD, last)
    r += 1
    for key, field in sn.FIELDS:
        ws.cell(r, 1, field).font = copy.copy(FIELD)
        height = 1
        for col, c in cols.items():
            value = note["settings"].get(col, {}).get(key)
            cell = ws.cell(r, c, value)
            cell.font, cell.alignment = copy.copy(SMALL), copy.copy(WRAP)
            height = max(height, lines(value, MODEL_WIDTH))
        ws.row_dimensions[r].height = LINE * height
        r += 1
    r += 1
    block_head(ws, r, rdb.ABOUT_HEAD, last)
    r = text_rows(ws, r + 1, note["about"], last)
    extra = note.get("notes", []) + (note.get("tempo_notes", []) if tempo else [])
    if extra:
        block_head(ws, r + 1, rdb.NOTES_HEAD, last)
        text_rows(ws, r + 2, extra, last)
    return f"{len(sn.FIELDS)} settings, {len(note['about'])} about, {len(extra)} notes"


def write_workbook_block(ws, r, rows, last):
    block_head(ws, r, rdb.WORKBOOK_HEAD, last)
    return text_rows(ws, r + 1, rows, last)


def write_about(wb):
    """Tempo_results' first sheet: what the workbook is. It has no Summary — its columns differ by sheet."""
    if rdb.ABOUT in wb.sheetnames:
        del wb[rdb.ABOUT]
    ws = wb.create_sheet(rdb.ABOUT, 0)
    ws.column_dimensions["A"].width = LABEL_WIDTH
    ws.column_dimensions["B"].width = 120
    write_workbook_block(ws, 1, sn.WORKBOOK["Tempo_results"], 2)
    wb.active = 0
    for other in wb.worksheets:
        other.sheet_view.tabSelected = other.title == rdb.ABOUT


def write_summary(wb):
    """`Summary`, first sheet: the highlighted row of every benchmark sheet, one line a benchmark."""
    if rdb.SUMMARY in wb.sheetnames:
        del wb[rdb.SUMMARY]
    names = sheets(wb)
    ws = wb.create_sheet(rdb.SUMMARY, 0)
    first = wb[names[0]]
    models = list(columns(first))
    group = {sheet: g for _, g, sheet in rdb.BENCHMARKS}
    head = ["Benchmark (sheet)", "Process group", "Result row — highlighted on its sheet", *models, "Read with"]
    for c, text in enumerate(head, 1):
        style(ws.cell(1, c, text), HEAD)
        style(ws.cell(2, c), CONF)
    ws.cell(2, 1, "Model")
    for model in models:
        ws.cell(2, 4 + models.index(model), first.cell(2, columns(first)[model]).value)
    for i, name in enumerate(names, 3):
        src = wb[name]
        assert list(columns(src)) == models, f"{name}: columns {list(columns(src))} differ from {models}"
        label = result_label(src)
        row = label_rows(src)[label]
        ws.cell(i, 1, name).font = Font(bold=True)
        ws.cell(i, 2, group[name])
        ws.cell(i, 3, label)
        for c, model in enumerate(models, 4):
            value = src.cell(row, columns(src)[model]).value
            cell = ws.cell(i, c, "N/A" if value is None else value)
            cell.number_format, cell.font, cell.fill = NUM, Font(bold=True), copy.copy(RESULT)
            cell.alignment = Alignment(horizontal="right")
        ws.cell(i, len(head), READ_WITH[name])
        for c in (1, 2, 3, len(head)):
            ws.cell(i, c).alignment = copy.copy(WRAP)
    for letter, width in zip("ABC", (27, 14, 42)):
        ws.column_dimensions[letter].width = width
    for c in range(4, 4 + len(models)):
        ws.column_dimensions[ws.cell(1, c).column_letter].width = 13
    ws.column_dimensions[ws.cell(1, len(head)).column_letter].width = 78
    ws.row_dimensions[2].height = 40
    ws.freeze_panes = "D3"
    write_workbook_block(ws, 3 + len(names) + 1, sn.WORKBOOK["Final_result"], len(head))
    wb.active = 0
    for other in wb.worksheets:                       # two selected tabs open as a group in Excel
        other.sheet_view.tabSelected = other.title == rdb.SUMMARY



def _key(cell):
    # a cell's style proxies do not compare by value; the copies do
    return (cell.value, cell.number_format, copy.copy(cell.font), copy.copy(cell.fill), copy.copy(cell.alignment))


def diff(before_path, after_wb):
    """Every score-table cell that is not a result row's must be as it was — value and style, matched
    by row label and column header, since a derived row shifts the rows under it. The notes under the
    table, Summary, About and the old Provenance sheet are this script's and are not compared.
    Returns notes."""
    before = load_workbook(before_path)
    assert sheets(after_wb) == sheets(before), f"sheet order changed: {before.sheetnames} -> {after_wb.sheetnames}"
    notes = []
    for name in sheets(before):
        a, b = before[name], after_wb[name]
        ours = {result_label(b)} | BESIDE | ({DERIVED[name]["label"]} if name in DERIVED else set())
        rows_a, rows_b = label_rows(a), label_rows(b)
        gone = set(rows_a) - set(rows_b)
        assert not gone, f"{name}: rows lost: {sorted(gone)}"
        assert [k for k in rows_b if k in rows_a] == list(rows_a), f"{name}: row order changed"
        assert columns(a) == columns(b), f"{name}: columns changed"
        checked = 0
        width = max(columns(a).values())
        for r in (1, 2):
            for c in range(1, width + 1):
                if _key(a.cell(r, c)) != _key(b.cell(r, c)):
                    raise SystemExit(f"{before_path} › {name} › R{r}C{c} changed")
        for label, r in rows_a.items():
            for c in range(1, width + 1):
                x, y = a.cell(r, c), b.cell(rows_b[label], c)
                if label in ours:
                    if x.value != y.value and not (name in DERIVED and label == DERIVED[name]["label"]):
                        raise SystemExit(f"{before_path} › {name} › {label} › C{c}: {x.value!r} -> {y.value!r}")
                elif _key(x) != _key(y):
                    raise SystemExit(f"{before_path} › {name} › {label} › C{c}: {x.value!r} -> {y.value!r}")
                checked += 1
        new = [k for k in rows_b if k not in rows_a]
        notes.append(f"{name}: {checked} cells checked, values unchanged" + (f"; new row {new}" if new else ""))
    return notes


def save(wb, path):
    fd, tmp = tempfile.mkstemp(suffix=".xlsx", dir=HERE)
    os.close(fd)
    try:
        wb.save(tmp)
        shutil.move(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print(f"written: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    built = {}
    for path in (TEMPO, FINAL):
        wb = load_workbook(path)
        notes = apply(wb, tempo=path == TEMPO)
        if "Provenance" in wb.sheetnames:             # its rows now live in Results/sheet_notes.py
            del wb["Provenance"]
            notes.append("Provenance sheet removed: its rows are the notes under each sheet")
        if path == FINAL:
            write_summary(wb)
        else:
            write_about(wb)
        for note in notes + diff(path, wb):
            print(f"{os.path.basename(path)} › {note}")
        built[path] = wb
    # a Final cell that differs from Tempo's stops build_results_db.py; stop here instead
    for name in sheets(built[FINAL]):
        t, f = built[TEMPO][name], built[FINAL][name]
        assert result_label(t) == result_label(f), name
        for col, c in columns(f).items():
            a, b = t.cell(label_rows(t)[result_label(t)], columns(t)[col]).value, f.cell(label_rows(f)[result_label(f)], c).value
            assert a == b, (name, col, a, b)
    if args.dry_run:
        print("dry run: nothing written")
        return
    for path, wb in built.items():
        save(wb, path)


if __name__ == "__main__":
    main()
