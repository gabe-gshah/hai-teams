"""Draw NegotiationToM's 5% sample for the sample rerun — `sample5.json`, beside the data.

    python3 build_sample5.py            # write sample5.json
    python3 build_sample5.py --check    # prove the committed file is what this script draws

The user's rule of 2026-11-30: the large benchmarks run 5% ("大的用 5%，小的用 10%"). For NegotiationToM
that is the first ceil(0.05 x 2,380) = **119** dialogues of the same `random.Random(42)` order that
`--pilot` uses and that `criteria_subsample.json` (the first 150) was drawn from — so the sample is
a prefix of the criteria subsample, and the rows it produces can be paired with the criteria runs.
Whole dialogues, no strata: every task's rows come from the same dialogues
(`.claude/references/sample10-plan.md` § WP1).

The file has `criteria_subsample.json`'s format (`dialogue_ids`, read by `neg_eval_core.parse_cli`),
plus what the scaling needs: rows per task in the sample and in a full run, and how many of each
are scored (desire and belief exclude the unannotated "None" rows, `neg_eval_core.scorable`).

`--check` rebuilds in memory and fails unless: the order reproduces `criteria_subsample.json`'s 150
ids exactly, the sample is their first 119, every id is in the data and none repeats, the row counts
equal what the core's run_* functions would build, and the file on disk is byte-identical.
"""

import argparse
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "NegotiationToM.json")
CRITERIA = os.path.join(ROOT, "criteria_subsample.json")
OUT = os.path.join(ROOT, "sample5.json")
SEED = 42
FRACTION = 0.05
CREATED = "2026-11-30"


def unannotated(values):
    # The same test as neg_eval_core.is_unannotated, kept here so this script needs no pandas.
    return all(str(v).strip() == "None" for v in values)


def rows(samples):
    """(rows, scored rows) per task, built the way neg_eval_core.run_* builds them."""
    out = {"desire": [0, 0], "belief": [0, 0], "intention": [0, 0]}
    for s in samples:
        for a in ("agent1", "agent2"):
            for task in ("desire", "belief"):
                out[task][0] += 1
                out[task][1] += not unannotated(
                    [s[f"{a}_{task}_{k}"] for k in ("high", "medium", "low")])
        n = 1 if s["utterance2_intent"] == "None" else 2
        out["intention"][0] += n
        out["intention"][1] += n
    return out


def build():
    with open(DATA, encoding="utf-8") as handle:
        data = json.load(handle)
    order = list(range(len(data)))
    random.Random(SEED).shuffle(order)
    ids = [data[i]["dialogue_id"] for i in order]
    k = math.ceil(FRACTION * len(data))
    by_id = {s["dialogue_id"]: s for s in data}
    sample = [by_id[d] for d in ids[:k]]
    full, part = rows(data), rows(sample)
    doc = {
        "purpose": "The 5% sample rerun (.claude/references/sample10-plan.md, the user's rule of "
                   "2026-11-30): criteria 1, 2, 3 and 6 for Qwen, Gemma and Deepseek. Every model runs "
                   "exactly these dialogues.",
        "method": f"random.Random({SEED}).shuffle over the indices of NegotiationToM.json, first "
                  f"ceil({FRACTION} x {len(data)}) = {k} — the order --pilot uses, so these are the "
                  "first 119 of criteria_subsample.json's 150. Built by build_sample5.py.",
        "seed": SEED,
        "fraction": FRACTION,
        "created": CREATED,
        "n_dialogues": k,
        "n_dialogues_full": len(data),
        "rows_per_task": {t: v[0] for t, v in part.items()},
        "scored_rows_per_task": {t: v[1] for t, v in part.items()},
        "full_rows_per_task": {t: v[0] for t, v in full.items()},
        "full_scored_rows_per_task": {t: v[1] for t, v in full.items()},
        "dialogue_ids": ids[:k],
    }
    return doc, ids, set(by_id)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify, write nothing")
    args = ap.parse_args()
    doc, order, known = build()
    text = json.dumps(doc, indent=1)

    with open(CRITERIA, encoding="utf-8") as handle:
        criteria = json.load(handle)["dialogue_ids"]
    sample = doc["dialogue_ids"]
    checks = {
        "the seed-42 order reproduces criteria_subsample.json's 150 ids, in order": order[:150] == criteria,
        "the sample is criteria_subsample.json's first 119 (a subset of the 150)":
            sample == criteria[:len(sample)] and set(sample) <= set(criteria),
        "every id is in NegotiationToM.json": all(d in known for d in sample),
        "no id repeats": len(set(sample)) == len(sample),
        "119 dialogues": doc["n_dialogues"] == 119 == len(sample),
        "full-run rows match negotiationtom.md (4,760 / 4,760 / 4,618; 4,604 scored)":
            doc["full_rows_per_task"] == {"desire": 4760, "belief": 4760, "intention": 4618}
            and doc["full_scored_rows_per_task"]["desire"] == 4604
            and doc["full_scored_rows_per_task"]["belief"] == 4604,
    }
    if args.check:
        with open(OUT, encoding="utf-8") as handle:
            checks["sample5.json is byte-identical to a rebuild"] = handle.read() == text
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(f"rows per task {doc['rows_per_task']}, scored {doc['scored_rows_per_task']}; "
          f"full {doc['full_rows_per_task']}")
    if not all(checks.values()):
        sys.exit(1)
    if not args.check:
        with open(OUT, "w", encoding="utf-8") as handle:
            handle.write(text)
        print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
