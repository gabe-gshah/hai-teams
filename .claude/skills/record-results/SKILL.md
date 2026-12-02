---
name: record-results
description: Put a finished, user-confirmed model's numbers into its benchmark page and both workbooks in one edit, rebuilt from the result files on disk. Use only after the user has confirmed the run (sync layer 4).
---

# record-results

Layer 4 · run by `executor` or the planner · used by `finish-run`.

## Steps

0. **Gate: the user has confirmed this run.** Rows on disk are not a result until they say so.
1. **Which workbook takes this model:** `PLAN.md` § Two workbooks. The wide one takes every model;
   the reported one takes only the selected models, and a selected model that has not run stays
   blank — never the number of the model that held the slot before.
2. **Recompute from the per-task result files on disk**, not from a roll-up another run wrote.
3. **Edit by exact value.** Copy the workbook first; locate cells by exact header and row value,
   never by substring. After the edit, diff every cell against the copy: only the intended ones
   changed. A recorder writes the score table only.
4. **The sheet's notes in the same edit:** `Results/sheet_notes.py` — the column's row of settings
   (model id sent, route, reasoning, output cap, temperature, seed, retries, prompt, scorer, rows, run),
   read from the code and the rows that ran, never from memory; then source, scorer tag, coverage and
   unusable-row counts in its notes. A selected column with a setting blank stops the database build.
5. **The benchmark page's results table, same edit.** Then `check_docs.py --impact <benchmark>`:
   coverage sentences in `PLAN.md` and `INDEX.md` that this run just made false.
6. **Result rows and notes:** `python3 Results/result_rows.py` — a recorder recreates its sheet
   without the highlight or the notes; this recomputes the three result rows that are ours,
   highlights each sheet's one result row, writes the notes under every sheet from
   `Results/sheet_notes.py` and refreshes `Final_result`'s `Summary`. The database build stops until
   it has run.
7. **Rebuild the database:** `python3 .claude/scripts/build_results_db.py`.
8. **The handed-out summary:** `python3 Results/summary_tables.py` refills the number tables of
   `Results/RESULTS_SUMMARY.md`; read its prose for sentences this run made false (a pilot replaced,
   a count changed). It names the workbook and nothing else local — keep it so. Then
   `build_results_db.py --check`, which fails while the summary is behind the database.
9. **`sync-pass`.**

## Done when

Page, both workbooks and the sheet's notes agree, the cell diff shows only intended changes, every sheet
has its one highlighted result row, `results.db` is rebuilt, the summary's tables match it, and the
commit is on both remotes.

## Never

- Record before the user confirms.
- Edit a workbook in place without a before-copy to diff against.
- Slice a document or sheet by assumed position — use explicit anchors.

## Detail

[sync-and-consistency.md](../../references/sync-and-consistency.md) § Layer 4 · `PLAN.md` § Two
workbooks
