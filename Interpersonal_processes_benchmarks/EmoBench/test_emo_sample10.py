"""Offline tests for EmoBench's 10% sample rerun (`emo_sample_core.py` and the four `*_emo_sample.py`
runners) — no provider is contacted.

    /path/to/python Interpersonal_processes_benchmarks/EmoBench/test_emo_sample10.py
    # needs pyyaml and python-dotenv; the runners are driven against a fake `openai` module

A · the legacy runners are untouched — pinned md5s (works anywhere) and, where git exists, no change
    to any tracked EmoBench file and nothing new or changed inside any `results/` (SKIPPED on Quest).
B · the prompt: for every English item of both tasks, the core renders exactly the messages each
    legacy runner sends (its own builders, extracted from its source by `ast`, not re-typed here);
    with CutRetry the ceiling sits between them and both are untouched.
C · the sample: `load_sample` selects exactly `sample10.json`'s ids; each runner, run as a subprocess
    in a copied tree with a fake `openai`, writes those 41 rows — 41 calls, one per item, EU included —
    into `results_sample10/` only (`smoke_sample10/` under `--limit`), sends its settled config, builds
    its client with max_retries=0, and leaves a `results/` beside it byte-identical.
D · the scorer: `score()` reproduces every legacy `_en_overall.csv` of the four models and GPT from
    their stored rows — the rule that produced the workbooks' EmoBench numbers.
E · the harness: a failed row is written as failed and counted (exit 1), its retry keeps its bill;
    resume refuses a changed config; thinking on a thinking-off model halts with exit 3; CutRetry;
    the billed ledger sums every attempt; a JSON list is no answer.
"""

import ast
import glob
import hashlib
import json
import os
import shutil
import string
import subprocess
import sys
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import emo_sample_core as core  # noqa: E402
import yaml  # noqa: E402

# md5 of each file at the commit this package was written on (HEAD 33cac6fb). The sample adds files;
# it changes none of these.
PINNED = {
    "EMO_Qwen/qwen_emo_eval.py": "7e9ec2ea95a09ac540a7afc4046cb5b2",
    "EMO_Qwen/run_emobench.sh": "a56731c5a674431df77e59fc7abccc20",
    "EMO_Gemma/gemma_emo_eval.py": "a2d7b2e9e653a58f1670b06a7b399f03",
    "EMO_Gemma/run_emobench.sh": "25859f389c273108f359c9fca0cf728c",
    "EMO_Deepseek/deepseek_emo_eval.py": "580e1ff52d9edd954337c8831f31ff96",
    "EMO_Deepseek/run_emobench.sh": "e7dde96850556a891275cff21ed7d7f1",
    "EMO_Gemini_Flash3.5lite_OpenRouter/gemini35lite_or_emo_eval.py": "78eaf44ce90d6faf1774dd1d6399ca2b",
    "EMO_Gemini_Flash3.5lite_OpenRouter/run_emobench.sh": "0156e80c5deff4cf90aec050e5ff763d",
    "EMO_GPT_5.6_Luna/gpt56luna_emo_eval.py": "4ee53458b6f306760a359f4d6ae1e205",
    "src/configs/prompts.yaml": "0f35316e1d32912acc345d42e5d964fb",
    "src/configs/response.yaml": "3f67210b5b22debe6dd7f0e535ec79cf",
    "README.md": "99adf288d5d9a285dc4939872faf2a73",
    "reasoning_visibility.py": "f475899093c2bce1308a9a12f089b984",
    "data/EA.jsonl": "9b0ad128425d82cdd56ec2aa4adb6ced",
    "data/EU.jsonl": "8556880092fd8cf2dcf385229499b8c7",
}
LEGACY = {"Qwen": "EMO_Qwen/qwen_emo_eval.py", "Gemma": "EMO_Gemma/gemma_emo_eval.py",
          "Deepseek": "EMO_Deepseek/deepseek_emo_eval.py",
          "Gemini": "EMO_Gemini_Flash3.5lite_OpenRouter/gemini35lite_or_emo_eval.py",
          "GPT": "EMO_GPT_5.6_Luna/gpt56luna_emo_eval.py"}
LEGACY_RESULTS = {"Qwen": "EMO_Qwen", "Gemma": "EMO_Gemma", "Deepseek": "EMO_Deepseek",
                  "Gemini": "EMO_Gemini_Flash3.5lite_OpenRouter", "GPT": "EMO_GPT_5.6_Luna"}
# folder, script, model id, key variable, and the settled request each runner must send
RUNNERS = {
    "Gemini": ("EMO_Gemini_Flash3.5lite_OpenRouter", "gemini35lite_or_emo_sample.py",
               "google/gemini-3.5-flash-lite", "OPENROUTER_API_KEY",
               {"max_tokens": 2048, "seed": 42, "extra_body": {"reasoning": {"effort": "minimal"}}}),
    "Qwen": ("EMO_Qwen_DeepInfra", "qwen_di_emo_sample.py", "Qwen/Qwen3.5-9B", "DEEPINFRA_API_KEY",
             {"temperature": 0, "max_tokens": 8192, "seed": 42,
              "extra_body": {"reasoning": {"enabled": False}}}),
    "Gemma": ("EMO_Gemma_DeepInfra", "gemma_di_emo_sample.py", "google/gemma-4-31B-it",
              "DEEPINFRA_API_KEY", {"temperature": 0, "max_tokens": 4096, "seed": 42}),
    "Deepseek": ("EMO_Deepseek", "deepseek_emo_sample.py", "deepseek-flash", "DEEPSEEK_API_KEY",
                 {"temperature": 0, "max_tokens": 16384, "seed": 42}),
}
CEILED = ("Qwen", "Deepseek")
PASSED, SKIPPED = [], []


def ok(name):
    PASSED.append(name)
    print(f"  PASS  {name}", flush=True)


def skip(name, why):
    SKIPPED.append(name)
    print(f"  SKIPPED  {name}: {why}", flush=True)


def md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


# ------------------------------------------------------------------------------------------ A

def test_legacy_untouched():
    for rel, want in PINNED.items():
        got = md5(os.path.join(HERE, rel))
        assert got == want, f"{rel} changed: md5 {got}, pinned {want}"
    ok(f"A1 {len(PINNED)} legacy runner, sbatch, prompt, README and data files match their pinned md5")
    try:
        rel = os.path.relpath(HERE, REPO)
        diff = subprocess.run(["git", "-C", REPO, "diff", "--name-only", "HEAD", "--", rel],
                              capture_output=True, text=True, check=True).stdout.split()
        status = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=all",
                                 "--", rel], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        skip("A2 git: no tracked EmoBench file changed, nothing new in any results/", str(error)[:80])
        return
    assert not diff, f"tracked EmoBench files changed: {diff}"
    in_results = [line for line in status.splitlines() if "/results/" in line]
    assert not in_results, f"new or changed files inside a results/ directory: {in_results[:5]}"
    ok("A2 git: no tracked EmoBench file changed, nothing new or changed in any results/")


# ------------------------------------------------------------------------------------------ B

def legacy_builders(rel):
    """The legacy runner's own prompt functions, compiled from its source — nothing re-typed."""
    with open(os.path.join(HERE, rel), encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    wanted = {"load_yaml", "rank_choices", "build_system_prompt", "build_user_prompt"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {n.name for n in nodes} == wanted, f"{rel}: missing {wanted - {n.name for n in nodes}}"
    ns = {"os": os, "yaml": yaml, "ROOT": HERE, "LETTERS": string.ascii_uppercase,
          "PERTURB": {"name": None, "seed": 42},
          "criteria_perturb": types.SimpleNamespace(PARAPHRASE_SYS_EN=None)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), rel, "exec"), ns)
    return ns


def test_prompts_match_legacy():
    items = {task: core.load_task(task) for task in core.TASKS}
    assert {t: len(v) for t, v in items.items()} == {"EU": 200, "EA": 200}
    for name, rel in LEGACY.items():
        ns = legacy_builders(rel)
        takes_cot = ns["build_system_prompt"].__code__.co_argcount == 2     # (task, use_cot)
        for use_cot in ((False, True) if takes_cot else (False,)):
            for task in core.TASKS:
                system = (ns["build_system_prompt"](task, use_cot) if takes_cot
                          else ns["build_system_prompt"](task))
                for item in items[task]:
                    legacy = [{"role": "system", "content": system},
                              {"role": "user", "content": ns["build_user_prompt"](task, item)}]
                    mine = core.build_messages(task, item, use_cot)
                    assert mine == legacy, f"{name} {task}#{item['qid']} use_cot={use_cot} differs"
        ok(f"B1 {name}: the core's messages equal {rel}'s for all 400 English items"
           + (" (use_cot False and True)" if takes_cot else ""))
    cut = core.CutRetry("CEILING", "RETRY", "FORCE", 9)
    item = items["EU"][0]
    base = core.build_messages("EU", item, False)
    sent = cut.with_system(base, "CEILING")
    assert sent == [base[0], {"role": "system", "content": "CEILING"}, base[1]], sent
    ok("B2 CutRetry sends [upstream system, ceiling, user] with both upstream messages untouched")


# ------------------------------------------------------------------------------------------ C

FAKE_OPENAI = r'''
import json, os, types
LOG = os.environ["FAKE_OPENAI_LOG"]
class _Completions:
    def create(self, **kw):
        with open(LOG, "a") as fh:
            fh.write(json.dumps(kw, sort_keys=True, default=str) + "\n")
        system = kw["messages"][0]["content"]
        if kw["messages"][-1]["content"] == "Reply with: ok":
            text = "ok"
        elif '"answer_q1"' in system:
            text = '```json\n{"answer_q1": "A", "answer_q2": "B"}\n```'
        else:
            text = '```json\n{"answer": "A"}\n```'
        message = types.SimpleNamespace(content=text, reasoning_content=None, reasoning=None)
        usage = types.SimpleNamespace(prompt_tokens=100, completion_tokens=10,
                                      completion_tokens_details=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message,
                                                                    finish_reason="stop")],
                                     usage=usage, model=kw["model"], system_fingerprint=None)
class OpenAI:
    def __init__(self, **kw):
        with open(LOG + ".clients", "a") as fh:
            fh.write(json.dumps({k: v for k, v in kw.items() if k != "api_key"}) + "\n")
        self.chat = types.SimpleNamespace(completions=_Completions())
'''


def copy_tree(dst):
    """The code, data, prompts and sample a runner needs — and a sentinel `results/` in each folder."""
    for rel in ("emo_sample_core.py", "reasoning_visibility.py", "README.md", "sample10.json",
                "data/EA.jsonl", "data/EU.jsonl", "src/configs/prompts.yaml",
                "src/configs/response.yaml"):
        os.makedirs(os.path.dirname(os.path.join(dst, rel)) or dst, exist_ok=True)
        shutil.copy(os.path.join(HERE, rel), os.path.join(dst, rel))
    for folder, script, *_ in RUNNERS.values():
        os.makedirs(os.path.join(dst, folder, "results", "EU"), exist_ok=True)
        shutil.copy(os.path.join(HERE, folder, script), os.path.join(dst, folder, script))
        with open(os.path.join(dst, folder, "results", "EU", "sentinel.jsonl"), "w") as fh:
            fh.write('{"legacy": true}\n')


def tree_files(top):
    return sorted(os.path.relpath(os.path.join(d, f), top) for d, _, fs in os.walk(top) for f in fs
                  if "__pycache__" not in d)


def test_sample_selection():
    by_task, sizes, _ = core.load_sample("sample10")
    spec = json.load(open(os.path.join(HERE, "sample10.json")))
    for task in core.TASKS:
        want = {q for s, st in spec["strata"].items() if s.startswith(task + "/") for q in st["ids"]}
        assert set(by_task[task]) == want and len(by_task[task]) == len(want), task
        order = [r["qid"] for r in core.load_task(task)]
        assert by_task[task] == [q for q in order if q in want], f"{task}: not in data-file order"
    assert sum(len(v) for v in by_task.values()) == 41 and len(sizes) == 8
    assert (len(by_task["EA"]), len(by_task["EU"])) == (20, 21)
    ok("C1 load_sample selects exactly sample10.json's 41 ids (EA 20, EU 21), in data-file order")


def test_runners_end_to_end():
    tmp = tempfile.mkdtemp(prefix="emo_s10_")
    try:
        copy_tree(tmp)
        lib = os.path.join(tmp, "fakelib", "openai")
        os.makedirs(lib)
        with open(os.path.join(lib, "__init__.py"), "w") as fh:
            fh.write(FAKE_OPENAI)
        spec = json.load(open(os.path.join(HERE, "sample10.json")))
        for name, (folder, script, model, key, settled) in RUNNERS.items():
            mdir = os.path.join(tmp, folder)
            sentinel = md5(os.path.join(mdir, "results", "EU", "sentinel.jsonl"))
            for limit in (1, 0):
                log = os.path.join(tmp, f"{name}_{limit}.log")
                env = dict(os.environ, PYTHONPATH=os.path.join(tmp, "fakelib"), FAKE_OPENAI_LOG=log,
                           PYTHONDONTWRITEBYTECODE="1", **{key: "dummy-not-a-key"})
                args = [sys.executable, script] + (["--limit", str(limit)] if limit else [])
                run = subprocess.run(args, cwd=mdir, env=env, capture_output=True, text=True,
                                     timeout=300)
                assert run.returncode == 0, f"{name} --limit {limit}: exit {run.returncode}\n" \
                                            f"{run.stdout[-1500:]}\n{run.stderr[-1500:]}"
                out = os.path.join(mdir, ("smoke_" if limit else "results_") + "sample10")
                rows = [json.loads(line) for p in sorted(glob.glob(os.path.join(out, "*", "*_en.jsonl")))
                        for line in open(p)]
                calls = [json.loads(line) for line in open(log)]
                probe, item_calls = calls[0], calls[1:]
                assert probe["messages"][-1]["content"] == "Reply with: ok"
                if limit:
                    assert len(rows) == 2 and len(item_calls) == 2, (len(rows), len(item_calls))
                    continue
                got = {(r["task"], r["stratum"], r["qid"]) for r in rows}
                want = {(s.split("/")[0], s, q) for s, st in spec["strata"].items() for q in st["ids"]}
                assert got == want and len(rows) == 41, f"{name}: rows are not the sample's 41"
                assert len(item_calls) == 41, f"{name}: {len(item_calls)} calls for 41 items"
                for c in calls:
                    sent = {k: v for k, v in c.items() if k not in ("model", "messages")}
                    assert sent == settled, f"{name} sent {sent}, settled {settled}"
                    assert c["model"] == model
                for c in item_calls:
                    roles = [m["role"] for m in c["messages"]]
                    assert roles == (["system", "system", "user"] if name in CEILED
                                     else ["system", "user"]), roles
                fields = ("prompt_tokens", "completion_tokens", "latency_s", "finish_reason",
                          "n_attempts", "parse_ok", "billed_prompt_tokens",
                          "billed_completion_tokens", "attempts_without_usage", "config", "score")
                for r in rows:
                    assert all(f in r for f in fields) and r["parse_ok"] and not r["failed"], r["qid"]
                    assert r["n_attempts"] == 1 and r["billed_completion_tokens"] == 10
                clients = [json.loads(line) for line in open(log + ".clients")]
                assert clients and all(c.get("max_retries") == 0 for c in clients), clients
                files = tree_files(mdir)
                assert all(f.startswith(("results_sample10/", "smoke_sample10/", "results/EU/sentinel",
                                         script)) for f in files), files
                assert md5(os.path.join(mdir, "results", "EU", "sentinel.jsonl")) == sentinel
                assert files.count("results/EU/sentinel.jsonl") == 1 and \
                    not any(f.startswith("results/") and "sentinel" not in f for f in files)
            ok(f"C2 {name}: 41 rows = the sample's ids, 41 calls (one per item) + 1 probe, the "
               f"settled request, max_retries=0, output only in results_sample10/ "
               f"(smoke_sample10/ under --limit), results/ untouched")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------ D

def test_scorer_reproduces_legacy():
    for name, folder in LEGACY_RESULTS.items():
        for task in core.TASKS:
            rows = [json.loads(line) for p in sorted(glob.glob(os.path.join(HERE, folder, "results", task,
                                                                             "*.jsonl")))
                    for line in open(p)]
            overall = glob.glob(os.path.join(HERE, folder, "results", task, "*_en_overall.csv"))
            if not rows or len(overall) != 1:
                skip(f"D1 {name} {task}", "no stored legacy rows here")
                continue
            assert len(rows) == 200 and len({r["qid"] for r in rows}) == 200, (name, task)
            key = core.STRATUM_KEY[task]
            acc = {}
            for r in rows:
                acc.setdefault(r[key], []).append(core.score(task, r))
            acc["Overall"] = [s for v in list(acc.values()) for s in v]
            legacy = {line.split(",")[0]: float(line.split(",")[1])
                      for line in open(overall[0]).read().splitlines()[1:]}
            assert set(legacy) == set(acc), (name, task, set(legacy) ^ set(acc))
            for cat, scores in acc.items():
                assert abs(sum(scores) / len(scores) - legacy[cat]) < 5e-5, (name, task, cat)
        ok(f"D1 {name}: score() on the stored legacy rows reproduces its EU and EA _en_overall.csv, "
           f"every category and Overall")


# ------------------------------------------------------------------------------------------ E

def fake_response(text, completion=10, reasoning=None, finish="stop"):
    message = types.SimpleNamespace(content=text, reasoning_content=reasoning, reasoning=None)
    usage = types.SimpleNamespace(prompt_tokens=100, completion_tokens=completion,
                                  completion_tokens_details=None)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message, finish_reason=finish)],
                                 usage=usage, model="fake-model", system_fingerprint=None)


class FakeClient:
    def __init__(self, script):
        self.script, self.sent = script, []
        self.chat = types.SimpleNamespace(completions=self)

    def create(self, **kw):
        self.sent.append(kw)
        if kw["messages"][-1]["content"] == "Reply with: ok":
            return fake_response("ok")
        return self.script(kw, len(self.sent))


def run_inprocess(model_dir, client, once, *, task="EA", limit=0, extra_config=None,
                  forbid_thinking=False):
    args = types.SimpleNamespace(model="fake/model", task=task, sample="sample10", limit=limit,
                                 save_every=1, sleep=0.0, use_cot=None)
    core._recent.clear()                   # the failure window is process-wide
    core._consecutive[0] = 0
    return core.run_sample(args, model_dir=model_dir, client=client, once=once,
                           wanted={"max_tokens": 64}, required={"max_tokens": 64},
                           call_timeout=30, extra_config=extra_config,
                           forbid_thinking=forbid_thinking)


def plain_once(client):
    def once(messages, model, params):
        r = core.create(client, model=model, messages=messages, **params)
        return r.choices[0].message.content, core.openai_meta(r)
    return once


def rows_of(model_dir, task="EA", smoke=False):
    path = os.path.join(core.sample_out_dir(model_dir, "sample10", smoke), task, "fake-model_en.jsonl")
    return [json.loads(line) for line in open(path)]


def test_harness():
    real_sleep = time.sleep
    time.sleep = lambda s: None            # the retry loop's back-off, not under test here
    try:
        tmp = tempfile.mkdtemp(prefix="emo_s10_h_")
        # E1 — the first EA item answers empty five times; the rest answer
        first = core.load_sample("sample10")[0]["EA"][0]

        def script(kw, n):
            user = kw["messages"][-1]["content"]
            item = next(r for r in core.load_task("EA") if r["qid"] == first)
            return fake_response("" if item["scenario"] in user else '{"answer": "A"}', completion=7)
        client = FakeClient(script)
        code = run_inprocess(tmp, client, plain_once(client))
        rows = rows_of(tmp)
        bad = [r for r in rows if r["qid"] == first][0]
        assert code == 1 and len(rows) == 20, (code, len(rows))
        assert bad["failed"] and not bad["parse_ok"] and bad["score"] == 0 and bad["n_attempts"] == 5
        assert bad["billed_completion_tokens"] == 35 and bad["completion_tokens"] == 7
        ok("E1 a row empty on all 5 attempts is written failed, scored 0, counted (exit 1); its "
           "billed_* sum all 5 attempts")
        # E2 — the resubmit calls exactly that row and keeps its history
        client2 = FakeClient(lambda kw, n: fake_response('{"answer": "A"}', completion=3))
        code = run_inprocess(tmp, client2, plain_once(client2))
        rows = rows_of(tmp)
        fixed = [r for r in rows if r["qid"] == first][0]
        assert code == 0 and len(client2.sent) == 2, (code, len(client2.sent))   # probe + 1 row
        assert fixed["resumed_after_failure"] and fixed["prior_n_attempts"] == 5
        assert fixed["billed_completion_tokens"] == 38 and fixed["n_attempts"] == 1
        ok("E2 resume calls only the failed row; the new row carries prior_n_attempts=5 and the old bill")
        # E3 — a changed config is refused before any row is called
        client3 = FakeClient(lambda kw, n: fake_response('{"answer": "A"}'))
        try:
            run_inprocess(tmp, client3, plain_once(client3), extra_config={"route": "other"})
            raise AssertionError("a changed config was resumed")
        except SystemExit as stop:
            assert "different config" in str(stop) and len(client3.sent) == 1
        ok("E3 resume under a changed config is refused, nothing called")
        # E4 — thinking on a thinking-off model: exit 3, marker, row saved
        tmp4 = tempfile.mkdtemp(prefix="emo_s10_t_")
        client4 = FakeClient(lambda kw, n: fake_response('{"answer": "A"}', reasoning="hmm, let me think"))
        try:
            run_inprocess(tmp4, client4, plain_once(client4), forbid_thinking=True)
            raise AssertionError("thinking did not halt")
        except SystemExit as stop:
            assert stop.code == 3, stop.code
        assert os.path.exists(os.path.join(tmp4, "sample10_THINKING_HALT.txt"))
        assert len(rows_of(tmp4)) == 1 and rows_of(tmp4)[0]["reasoning_chars"] > 0
        ok("E4 reasoning on a thinking-off model halts at that row: exit 3, THINKING_HALT, row saved")
        # E5 — CutRetry: cut at the cap, called again with the retry ceiling, answered
        tmp5 = tempfile.mkdtemp(prefix="emo_s10_c_")
        cut = core.CutRetry("CEILING", "RETRY", "FORCE", 16)

        def cut_script(kw, n):
            ceiling = kw["messages"][1]["content"]
            return (fake_response("", completion=64, finish="length") if ceiling == "CEILING"
                    else fake_response('{"answer": "A"}', completion=5))
        client5 = FakeClient(cut_script)

        def cut_once(messages, model, params):
            def call(sent, stage):
                r = core.create(client5, model=model, messages=sent, **params)
                text = r.choices[0].message.content or ""
                return text, text, core.openai_meta(r)
            return cut(messages, call, model)
        code = run_inprocess(tmp5, client5, cut_once, limit=1,
                             extra_config=dict(cut.config(), route="fake"))
        row = rows_of(tmp5, smoke=True)[0]
        sent = client5.sent[1:]
        assert code == 0 and row["cut_retry"] and row["first_finish_reason"] == "length"
        assert [m["content"] for m in sent[0]["messages"]][1] == "CEILING"
        assert [m["content"] for m in sent[1]["messages"]][1] == "RETRY"
        assert row["billed_completion_tokens"] == 69 and row["completion_tokens"] == 69
        assert os.path.isdir(os.path.join(tmp5, "smoke_sample10")) and \
            not os.path.exists(os.path.join(tmp5, "results_sample10")) and \
            not os.path.exists(os.path.join(tmp5, "results"))
        ok("E5 CutRetry: a cut reply is called again with the retry ceiling, both calls billed; "
           "--limit writes only smoke_sample10/")
        # E6 — a JSON list or a null answer is no prediction, and nothing crashes
        item = core.load_task("EA")[0]
        for text in ('["A"]', '{"answer": null}', '{"answer": 1}'):
            f = core.item_fields("EA", item, core.parse_json(text))
            assert not f["parse_ok"], text
        eu = core.load_task("EU")[0]
        f = core.item_fields("EU", eu, core.parse_json('{"answer_q1": "A"}'))
        assert not f["parse_ok"]
        ok("E6 a JSON list, null or number is no answer; an EU reply with one of two answers is not parsed")
    finally:
        time.sleep = real_sleep


if __name__ == "__main__":
    print("A · legacy untouched", flush=True)
    test_legacy_untouched()
    print("B · prompts", flush=True)
    test_prompts_match_legacy()
    print("C · sample and runners", flush=True)
    test_sample_selection()
    test_runners_end_to_end()
    print("D · scorer", flush=True)
    test_scorer_reproduces_legacy()
    print("E · harness", flush=True)
    test_harness()
    print(f"\n{len(PASSED)} passed, {len(SKIPPED)} skipped", flush=True)
    print("ALL PASSED" if not SKIPPED else "PASSED WITH SKIPS (see above)", flush=True)
