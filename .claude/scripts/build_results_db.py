#!/usr/bin/env python3
"""Build Results/results.db: every sub-benchmark score and the six criteria, queryable with sqlite3.

    python3 .claude/scripts/build_results_db.py            # rebuild
    python3 .claude/scripts/build_results_db.py --check    # exit 1 if a source changed since the build

The database is derived and never edited by hand. Sources, never another summary of them:
- scores: Results/Tempo_results.xlsx and Results/Final_result.xlsx. `selected` means the column
  exists in Final_result. A Final_result cell that differs from Tempo_results stops the build.
- a benchmark's result row: the one highlighted row of its sheet (Results/result_rows.py writes the
  highlight). A sheet without exactly one, two workbooks that disagree on it, or a `Summary` cell
  that differs from its sheet stops the build.
- how each column was run, and what the benchmark is: the block under each sheet's score table
  (Results/result_rows.py writes it from Results/sheet_notes.py). A selected column whose settings
  are missing, or differ between the two workbooks, stops the build.
- criteria: the same files and the same reading code as build_criteria_workbook.py, so the database
  and Criteria_results.xlsx cannot compute a criterion differently.

A blank stays NULL, with its reason beside it where one is known; it is never written as 0.
Schema and queries: .claude/references/results-db.md.
"""
import argparse
import csv
import hashlib
import json
import os
import sqlite3
import sys
import tempfile

from openpyxl import load_workbook

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_criteria_workbook as cw  # noqa: E402

ROOT = cw.ROOT
OUT = os.path.join(ROOT, "Results", "results.db")

# criteria name, process group and workbook sheet per benchmark; a None sheet has no reported result
BENCHMARKS = [
    ("BBH", "tasks", "Big Bench Hard"), ("MMLU", "tasks", "MMLU"), ("DocVQA", "tasks", "DocVQA"),
    ("EmoBench", "interpersonal", "Emo"), ("NegotiationToM", "interpersonal", "NegotiationToM"),
    ("AwareBench", "transition", "Awareness"), ("PlanBench", "transition", "PlanBench"),
    ("Multi-party Goal Tracking", "transition", "Multi-party Goal Tracking"),
    ("Wonderbread", "action", "Wonderbread"), ("MultiChallenge", "action", "MultiChallenge"),
]
# a section header row (no values) -> the group row its sub rows belong to; mpgt's labels are
# written by Results/record_mpgt.py
SECTIONS = {"Emotional Understanding (EU)": "eu_overall", "Emotional Application (EA)": "ea_overall",
            "Dialogue state tracking (DST), zero-shot": "dst (mean of 6 styles)",
            "Goal tracking, zero-shot": "goal (mean of 6 styles)"}
GROUP_ROWS = {"eu_overall", "ea_overall", "mission", "dst (mean of 6 styles)", "goal (mean of 6 styles)"}
OVERALL_ROWS = {"ANLS", "Overall accuracy"}
RESULT_FILL = "FFE699"   # the fill of a sheet's result row — written by Results/result_rows.py, read here
SUMMARY = "Summary"      # Final_result's first sheet: the result rows copied, one line a benchmark
ABOUT = "About"          # Tempo_results' first sheet: what the workbook is
# the headers of the blocks under a sheet's score table, and of the workbook's own block — written by
# Results/result_rows.py, read here. Each block runs from its header row to the next blank row.
SETTINGS_HEAD = "How each column was run"
ABOUT_HEAD = "About this benchmark"
NOTES_HEAD = "Notes"
WORKBOOK_HEAD = "About this workbook"
BLOCKS = {SETTINGS_HEAD: "settings", ABOUT_HEAD: "about", NOTES_HEAD: "notes", WORKBOOK_HEAD: "workbook"}
# separate metrics, never averaged across benchmarks: All_EM is not NegotiationToM's total, and
# MultiChallenge's micro is the same items counted another way — beside its macro, not part of it
STANDALONE_ROWS = {"All_EM", "Overall (micro)"}
CRITERIA = {1: "Cost", 2: "Token efficiency", 3: "Latency", 4: "Stability", 5: "Robustness", 6: "Reliability"}

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE sources (path TEXT PRIMARY KEY, md5 TEXT NOT NULL);
CREATE TABLE benchmarks (
    benchmark TEXT PRIMARY KEY, process_group TEXT NOT NULL, workbook_sheet TEXT,
    result_row TEXT);                -- the sheet's highlighted row: the benchmark's one number
CREATE TABLE runs (
    benchmark TEXT NOT NULL REFERENCES benchmarks, model_column TEXT NOT NULL,
    model_config TEXT, selected INTEGER NOT NULL, PRIMARY KEY (benchmark, model_column));
CREATE TABLE scores (
    benchmark TEXT NOT NULL, subbench TEXT NOT NULL, parent TEXT,
    level TEXT NOT NULL CHECK (level IN ('sub', 'group', 'overall', 'standalone')),
    model_column TEXT NOT NULL, value REAL, position INTEGER NOT NULL,
    PRIMARY KEY (benchmark, subbench, model_column),
    FOREIGN KEY (benchmark, model_column) REFERENCES runs);
CREATE TABLE criteria (
    benchmark TEXT NOT NULL, model_column TEXT NOT NULL,
    task TEXT NOT NULL,              -- ALL = the benchmark, pooled item-weighted; else one task
    criterion_no INTEGER NOT NULL CHECK (criterion_no BETWEEN 1 AND 6),
    criterion TEXT NOT NULL, metric TEXT NOT NULL,
    value REAL, value_text TEXT, reason TEXT, source TEXT,
    PRIMARY KEY (benchmark, model_column, task, metric),
    FOREIGN KEY (benchmark, model_column) REFERENCES runs);
CREATE TABLE criteria_inputs (
    benchmark TEXT NOT NULL, model_column TEXT NOT NULL, source TEXT NOT NULL,
    rows_total INTEGER, rows_scored INTEGER, scorer TEXT, price_source TEXT,
    PRIMARY KEY (benchmark, model_column));
CREATE TABLE settings (           -- how each column was run: the block under the sheet's scores
    benchmark TEXT NOT NULL, model_column TEXT NOT NULL, field TEXT NOT NULL, value TEXT,
    position INTEGER NOT NULL, PRIMARY KEY (benchmark, model_column, field),
    FOREIGN KEY (benchmark, model_column) REFERENCES runs);
CREATE TABLE notes (              -- the text under each sheet, and each workbook's own block
    workbook TEXT NOT NULL, sheet TEXT NOT NULL,
    section TEXT NOT NULL CHECK (section IN ('about', 'notes', 'workbook')),
    label TEXT NOT NULL, text TEXT, position INTEGER NOT NULL,
    PRIMARY KEY (workbook, sheet, section, position));
CREATE VIEW final_scores AS
    SELECT s.benchmark, s.subbench, s.parent, s.level, s.model_column, r.model_config, s.value
    FROM scores s JOIN runs r USING (benchmark, model_column) WHERE r.selected = 1;
CREATE VIEW final_results AS
    SELECT b.benchmark, b.process_group, b.result_row, s.model_column, r.model_config, s.value
    FROM benchmarks b JOIN scores s ON s.benchmark = b.benchmark AND s.subbench = b.result_row
    JOIN runs r ON r.benchmark = s.benchmark AND r.model_column = s.model_column WHERE r.selected = 1;
CREATE VIEW final_settings AS   -- one row per benchmark and selected model, every field a column
    SELECT b.benchmark, s.model_column,
        MAX(CASE WHEN s.field = 'Model id sent' THEN s.value END) AS model_id,
        MAX(CASE WHEN s.field = 'Route' THEN s.value END) AS route,
        MAX(CASE WHEN s.field = 'Reasoning / thinking' THEN s.value END) AS reasoning,
        MAX(CASE WHEN s.field = 'Max output tokens' THEN s.value END) AS max_output_tokens,
        MAX(CASE WHEN s.field = 'Temperature' THEN s.value END) AS temperature,
        MAX(CASE WHEN s.field = 'Seed' THEN s.value END) AS seed,
        MAX(CASE WHEN s.field = 'Retries' THEN s.value END) AS retries,
        MAX(CASE WHEN s.field = 'Prompt' THEN s.value END) AS prompt,
        MAX(CASE WHEN s.field = 'Scorer' THEN s.value END) AS scorer,
        MAX(CASE WHEN s.field = 'Rows scored' THEN s.value END) AS rows_scored,
        MAX(CASE WHEN s.field = 'Run' THEN s.value END) AS run
    FROM settings s JOIN benchmarks b USING (benchmark)
    JOIN runs r ON r.benchmark = s.benchmark AND r.model_column = s.model_column
    WHERE r.selected = 1 GROUP BY b.benchmark, s.model_column;
CREATE VIEW gaps AS
    SELECT benchmark, model_column, criterion_no, criterion, COUNT(*) AS metrics, MIN(reason) AS reason
    FROM criteria WHERE task = 'ALL' AND value IS NULL AND value_text IS NULL
    GROUP BY benchmark, model_column, criterion_no;
"""


def rel(path):
    return os.path.relpath(path, ROOT)


def md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def source_files():
    paths = [cw.TEMPO, cw.FINAL, cw.AWARE_CSV]
    for slots in cw.FOLDERS.values():
        for folder, *_ in slots.values():
            path = folder and os.path.join(folder, "criteria_summary.json")
            if path and os.path.exists(path):
                paths.append(path)
    return sorted(paths)


def model_columns(ws):
    """{header: column index} of a sheet's model columns — row 1, from column B."""
    return {ws.cell(1, c).value: c for c in range(2, ws.max_column + 1) if ws.cell(1, c).value}


def read_sheet(path, sheet):
    """(model columns, {column: row-2 model text}, score rows as tuples) — the score table only."""
    ws = load_workbook(path, data_only=True)[sheet]
    cols = model_columns(ws)
    rows = [tuple([ws.cell(r, 1).value] + [ws.cell(r, c).value for c in cols.values()]) for r in cw.table_rows(ws)]
    return list(cols), {h: ws.cell(2, c).value for h, c in cols.items()}, rows


def blocks(ws, start):
    """{block: [(label, [cell values])]} for every block from row `start` down: a header row named in
    BLOCKS, then its rows to the next blank one. Anything else below the table stops the build."""
    out, block, width = {}, None, ws.max_column
    for r in range(start, ws.max_row + 1):
        label = ws.cell(r, 1).value
        if label in (None, ""):
            block = None
            continue
        if block is None:
            if label not in BLOCKS:
                raise SystemExit(f"{ws.title}: row {r} {label!r} is below the score table "
                                 f"and is not a block header ({sorted(BLOCKS)}) — run python3 Results/result_rows.py")
            block = BLOCKS[label]
            out.setdefault(block, [])
            continue
        out[block].append((label, [ws.cell(r, c).value for c in range(2, width + 1)]))
    return out


def sheet_blocks(path, sheet):
    ws = load_workbook(path, data_only=True)[sheet]
    table = cw.table_rows(ws)
    return blocks(ws, (table[-1] if table else 2) + 1), model_columns(ws)


def highlighted(cell):
    rgb = cell.fill.fgColor.rgb if cell.fill.fill_type == "solid" else None
    return isinstance(rgb, str) and rgb[-6:] == RESULT_FILL


def result_row(sheet):
    """The label of the sheet's one highlighted row, the same in both workbooks."""
    found = {}
    for path in (cw.TEMPO, cw.FINAL):
        ws = load_workbook(path)[sheet]
        hits = [ws.cell(r, 1).value for r in cw.table_rows(ws) if highlighted(ws.cell(r, 1))]
        if len(hits) != 1:
            raise SystemExit(f"{rel(path)} › {sheet}: {len(hits)} highlighted result rows, expected 1 — "
                             "run python3 Results/result_rows.py")
        found[path] = hits[0]
    if found[cw.TEMPO] != found[cw.FINAL]:
        raise SystemExit(f"{sheet}: result row is {found[cw.TEMPO]!r} in Tempo_results and "
                         f"{found[cw.FINAL]!r} in Final_result")
    return found[cw.FINAL]


def check_summary(db):
    """Final_result's Summary sheet is a copy of the result rows; a cell that differs stops the build."""
    ws = load_workbook(cw.FINAL, data_only=True)[SUMMARY]
    head = [c.value for c in ws[1]]
    by_sheet = {sheet: (name, label) for name, _, sheet, label in db.execute("SELECT * FROM benchmarks") if sheet}
    seen = []
    for r in cw.table_rows(ws):
        row = [ws.cell(r, c).value for c in range(1, len(head) + 1)]
        if row[0] not in by_sheet:
            raise SystemExit(f"{SUMMARY} › row {r}: {row[0]!r} is not a benchmark sheet — run python3 Results/result_rows.py")
        name, label = by_sheet[row[0]]
        seen.append(row[0])
        stored = dict(db.execute("SELECT model_column, value FROM final_results WHERE benchmark = ?", (name,)))
        shown = {h: (None if v == "N/A" else v) for h, v in zip(head, row) if h in stored}
        if row[2] != label or shown != stored:
            raise SystemExit(f"{SUMMARY} › {row[0]}: shows {row[2]!r} {shown}, the sheet has {label!r} {stored} "
                             "— run python3 Results/result_rows.py")
    if sorted(seen) != sorted(by_sheet):
        raise SystemExit(f"{SUMMARY}: lists {seen}, the workbook's benchmark sheets are {sorted(by_sheet)}")


def classify(label, section):
    """(level, parent) of one workbook row. Labels are matched exactly, never by substring."""
    if label == "Overall Score" or label.startswith("Overall Score (") or label in OVERALL_ROWS:
        return "overall", None
    if label in STANDALONE_ROWS:
        return "standalone", None
    if label in GROUP_ROWS:
        return "group", None
    if label.startswith("mission_"):
        return "sub", "mission"
    return "sub", section


def load_scores(db, name, sheet):
    columns, config, rows = read_sheet(cw.TEMPO, sheet)
    final_cols, final_model, final_rows = read_sheet(cw.FINAL, sheet)
    final = {r[0]: dict(zip(final_cols, r[1:])) for r in final_rows}
    db.executemany("INSERT INTO runs VALUES (?,?,?,?)",
                   [(name, c, config.get(c), int(c in final_cols)) for c in columns])
    section, position = None, 0
    for row in rows:
        label, values = row[0], dict(zip(columns, row[1:]))
        if label in SECTIONS:
            section = SECTIONS[label]
            continue
        position += 1
        level, parent = classify(label, section)
        for column in columns:
            value = values.get(column)
            if column in final_cols and final[label].get(column) != value:
                raise SystemExit(f"{sheet} › {label} › {column}: Final_result has "
                                 f"{final[label].get(column)!r}, Tempo_results has {value!r}")
            db.execute("INSERT INTO scores VALUES (?,?,?,?,?,?,?)",
                       (name, label, parent, level, column, value, position))


def put_criterion(db, name, slot, task, no, metric, value, reason, source):
    number, text = (value, None) if isinstance(value, (int, float)) else (None, value)
    db.execute("INSERT INTO criteria VALUES (?,?,?,?,?,?,?,?,?,?)",
               (name, slot, task, no, CRITERIA[no], metric, number, text, None if value is not None else reason,
                source))


def load_task_rows(db, name, slot, task, t, ratio, source):
    stability, robustness = t["stability"], t["robustness"]
    rows = [(2, "tokens wrong ÷ right", ratio), (4, "items", t["items"]),
            (4, "identical in all 5", stability["identical_all_5"]), (4, "pass@1", stability["pass@1"]),
            (4, "pass^5", stability["pass^5"]), (4, "accuracy min", stability["accuracy_min"]),
            (4, "accuracy max", stability["accuracy_max"]),
            (5, "noise flip (rep1 vs rep2)", robustness["baseline_flip_rep1_vs_rep2"])]
    for key, label in (("perturb-shuffle", "shuffle"), ("perturb-paraphrase", "paraphrase")):
        r = robustness[key]
        low, high = r["excess_flip_95ci_cluster"]
        rows += [(5, f"{label} flip vs rep1", r["flip_vs_rep1"]), (5, f"{label} excess flip", r["excess_flip"]),
                 (5, f"{label} excess 95% CI low", low), (5, f"{label} excess 95% CI high", high),
                 (5, f"{label} p", r["excess_mcnemar"]["p"]),
                 (5, f"{label} accuracy", r["accuracy_perturbed"]), (5, f"{label} accuracy p", r["accuracy_mcnemar"]["p"])]
    for no, metric, value in rows:
        put_criterion(db, name, slot, task, no, metric, value, None, source)


def load_criteria(db, name, sheet, aware):
    final = cw.sheet_values(cw.FINAL, sheet)[0]
    for slot in cw.SLOTS:
        _, usage, stab, task_rows, notes, _ = cw.model_row(name, slot, [], final, aware)
        na = cw.NOT_APPLICABLE.get((name, slot))
        why_usage = na or next((n.split(": ", 1)[1] for n in notes if n.startswith("1·2·3·6:")), None)
        why_stab = na or next((n.split(": ", 1)[1] for n in notes if n.startswith("4·5:")), None)
        source, main = None, None
        if name == "AwareBench":
            source, main = rel(cw.AWARE_CSV), aware[slot]
            db.execute("INSERT INTO criteria_inputs VALUES (?,?,?,?,?,?,?)",
                       (name, slot, source, int(main["rows"]), None, main["scorer"], main["1_price_source"]))
            put_criterion(db, name, slot, "ALL", 5, "shuffle flip, full run (not noise-corrected)",
                          float(main["5_shuffle_flip_rate_full_run"]), None, source)
        elif name in cw.FOLDERS and cw.FOLDERS[name][slot][0]:
            source = rel(os.path.join(cw.FOLDERS[name][slot][0], "criteria_summary.json"))
            main = cw.summary(cw.FOLDERS[name][slot][0])["main_run"]
            db.execute("INSERT INTO criteria_inputs VALUES (?,?,?,?,?,?,?)",
                       (name, slot, source, main.get("rows"), main.get("scored_rows"), None,
                        main.get("1_price_source")))
        for _, metric, key, _ in cw.USAGE:
            put_criterion(db, name, slot, "ALL", int(key[0]), metric, usage.get(key) if usage else None,
                          why_usage, source if usage else None)
        for _, metric, key, _ in cw.RELIAB:
            put_criterion(db, name, slot, "ALL", int(key[0]), metric, usage.get(key) if usage else None,
                          why_usage, source if usage else None)
        for group, metric, key, _ in cw.STAB:
            put_criterion(db, name, slot, "ALL", int(group[0]), metric, stab[key] if stab else None,
                          why_stab, source if stab else None)
        for task, t, ratio in task_rows:
            load_task_rows(db, name, slot, task, t, ratio, source)


def text(values):
    """The text of an about, notes or workbook row: column B, which spans the row."""
    return values[0] if values else None


def load_notes(db, name, sheet):
    """The block under one sheet's score table, from both workbooks. Settings come from Tempo_results,
    which has every column; a selected column must have every field, the same in Final_result."""
    found = {}
    for label, path in (("Tempo_results", cw.TEMPO), ("Final_result", cw.FINAL)):
        got, cols = sheet_blocks(path, sheet)
        found[label] = (got, cols)
        for section in ("about", "notes"):
            for i, (row_label, values) in enumerate(got.get(section, []), 1):
                db.execute("INSERT INTO notes VALUES (?,?,?,?,?,?)", (label, sheet, section, row_label, text(values), i))
    (tempo, tempo_cols), (final, final_cols) = found["Tempo_results"], found["Final_result"]
    settings = {}
    for i, (field, values) in enumerate(tempo.get("settings", []), 1):
        for column, c in tempo_cols.items():
            value = values[c - 2] if c - 2 < len(values) else None
            settings[(column, field)] = value
            if value not in (None, ""):
                db.execute("INSERT INTO settings VALUES (?,?,?,?,?)", (name, column, field, str(value), i))
    final_settings = {(column, field): values[c - 2] if c - 2 < len(values) else None
                      for field, values in final.get("settings", []) for column, c in final_cols.items()}
    fields = [f for f, _ in final.get("settings", [])]
    if not fields or not final.get("about"):
        raise SystemExit(f"Final_result › {sheet}: no '{SETTINGS_HEAD}' or '{ABOUT_HEAD}' block under the scores — "
                         "run python3 Results/result_rows.py")
    for column in final_cols:
        for field in fields:
            value = final_settings[(column, field)]
            if value in (None, ""):
                raise SystemExit(f"Final_result › {sheet} › {column}: '{field}' is blank — every selected column "
                                 "states how it was run (Results/sheet_notes.py)")
            if settings.get((column, field)) != value:
                raise SystemExit(f"{sheet} › {column} › {field}: Final_result has {value!r}, Tempo_results has "
                                 f"{settings.get((column, field))!r}")


def load_workbook_notes(db, label, path, sheet):
    """The workbook's own block — under Final_result's Summary, on Tempo_results' About sheet."""
    ws = load_workbook(path, data_only=True)[sheet]
    start = next((r for r in range(1, ws.max_row + 1) if ws.cell(r, 1).value == WORKBOOK_HEAD), None)
    if start is None:
        raise SystemExit(f"{label} › {sheet}: no '{WORKBOOK_HEAD}' block — run python3 Results/result_rows.py")
    rows = blocks(ws, start).get("workbook", [])
    for i, (row_label, values) in enumerate(rows, 1):
        db.execute("INSERT INTO notes VALUES (?,?,?,?,?,?)", (label, sheet, "workbook", row_label, text(values), i))
    db.execute("INSERT INTO meta VALUES (?,?)", (f"{label} title", text(rows[0][1]) if rows else None))


def build(path):
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO sources VALUES (?,?)", [(rel(p), md5(p)) for p in source_files()])
    db.execute("INSERT INTO meta VALUES ('built_by', '.claude/scripts/build_results_db.py')")
    db.executemany("INSERT INTO benchmarks VALUES (?,?,?,?)",
                   [(name, group, sheet, result_row(sheet) if sheet else None) for name, group, sheet in BENCHMARKS])
    with open(cw.AWARE_CSV) as fh:
        aware = {r["slot"]: r for r in csv.DictReader(fh)}
    for name, _, sheet in BENCHMARKS:
        if sheet:
            load_scores(db, name, sheet)
            load_notes(db, name, sheet)
            load_criteria(db, name, sheet, aware)
    bad = db.execute("SELECT b.benchmark, b.result_row FROM benchmarks b WHERE b.result_row IS NOT NULL AND NOT EXISTS "
                     "(SELECT 1 FROM scores s WHERE s.benchmark = b.benchmark AND s.subbench = b.result_row "
                     "AND s.level = 'overall')").fetchall()
    if bad:
        raise SystemExit(f"highlighted row is not an overall row: {bad}")
    check_summary(db)
    load_workbook_notes(db, "Tempo_results", cw.TEMPO, ABOUT)
    load_workbook_notes(db, "Final_result", cw.FINAL, SUMMARY)
    db.commit()
    broken = db.execute("PRAGMA foreign_key_check").fetchall()
    if broken:
        raise SystemExit(f"foreign key violations: {broken[:5]}")
    db.close()


def summary_stale(path):
    """Tables of Results/RESULTS_SUMMARY.md — the summary handed to other people — that differ from
    this database. A printed number nobody rechecks is how a summary goes stale."""
    sys.path.insert(0, os.path.join(ROOT, "Results"))
    import summary_tables
    return summary_tables.stale(path)


def check(path):
    """Compare the sources recorded at build time with the files on disk, then the tables printed in
    Results/RESULTS_SUMMARY.md with the database."""
    if not os.path.exists(path):
        print(f"missing: {rel(path)}")
        return 1
    db = sqlite3.connect(path)
    recorded = dict(db.execute("SELECT path, md5 FROM sources"))
    db.close()
    current = {rel(p): md5(p) for p in source_files()}
    stale = sorted(p for p in recorded.keys() | current.keys() if recorded.get(p) != current.get(p))
    for p in stale:
        print(f"stale: {p}")
    print(f"{rel(path)}: {'out of date, rebuild it' if stale else 'up to date'} ({len(current)} sources)")
    drift = [] if stale else summary_stale(path)
    for line in drift:
        print(f"stale: Results/RESULTS_SUMMARY.md › {line}")
    if not stale:
        print("Results/RESULTS_SUMMARY.md: " + ("rerun python3 Results/summary_tables.py" if drift
                                               else "tables match the database"))
    return 1 if stale or drift else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        sys.exit(check(args.out))
    fd, tmp = tempfile.mkstemp(suffix=".db", dir=os.path.dirname(os.path.abspath(args.out)))
    os.close(fd)
    os.unlink(tmp)
    try:
        build(tmp)
        os.replace(tmp, args.out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print(f"written: {args.out}")
    if summary_stale(args.out):
        print("Results/RESULTS_SUMMARY.md is behind the database: python3 Results/summary_tables.py")


if __name__ == "__main__":
    main()
