"""Tests for the 5% sample rerun's changes to neg_eval_core.py (sample10-plan.md § WP6). No API call.

    python3 test_neg_sample5.py          # needs pandas and scikit-learn, as the core does

Part A — **without the sample tag nothing changed.** The core at BASE (its last commit before this
change) and the working core run the same invocations side by side — untagged, sharded, pilot,
rep1, perturb-shuffle, smoke-<name>, a resume, each with and without enable_row_fields() — on a
fake model, and every file they write must be byte-identical (run_config.json less its start time).
The prompt builders must render identical messages for 300 real dialogues in all three perturbation
modes, and parse_cli must accept and reject the same command lines. Part A needs git to fetch BASE;
without it (on Quest) it prints SKIPPED, and only "ALL PASSED" with Part A run is the full proof.

Part B — **the sample path.** sample5 is accepted only with sample5.json, smoke-sample5 only with a
subset of it; rows go to results_sample5/ / smoke_sample5/ and carry every per-row field; CutRetry's
three stages mark the row and sum its tokens; a failed row is written failed, the run exits 1, and a
resume calls it again keeping what it cost (prior_*); a changed runner config is refused on resume;
a reply that thinks halts a thinking-off run without writing the row; the three runners refuse to
start without the sample tag; criteria_report.py does not read the sample rows.
"""

import contextlib
import glob
import hashlib
import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BASE = "6d050464"           # neg_eval_core.py's last commit before the sample rerun
CORE_PATH = "Interpersonal_processes_benchmarks/NegotiationToM/neg_eval_core.py"
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if detail and not ok else ""))


_LOADED = [0]


def load_core(path):
    """A fresh module instance: the core keeps run state (STATS, _ROW, PERTURB) in globals."""
    _LOADED[0] += 1
    spec = importlib.util.spec_from_file_location(f"neg_core_{_LOADED[0]}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def small_data(tmp, n=7):
    """n real dialogues — one odd-length (single intention target) and one unannotated included."""
    with open(os.path.join(HERE, "NegotiationToM.json"), encoding="utf-8") as handle:
        data = json.load(handle)
    odd = next(d for d in data if d["utterance2_intent"] == "None")
    unannotated = next(d for d in data if str(d["agent1_desire_high"]).strip() == "None")
    picked = [odd, unannotated] + [d for d in data[:40] if d not in (odd, unannotated)][:n - 2]
    path = os.path.join(tmp, "NegotiationToM.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(picked, handle)
    return path, [d["dialogue_id"] for d in picked]


def write_ids(path, ids):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"dialogue_ids": ids}, handle)
    return path


def fake_call_api(core):
    """Deterministic by the prompt: some rows fail outright, some never parse, the rest answer."""
    def call_api(messages, model):
        digest = int(hashlib.md5(json.dumps(messages).encode()).hexdigest(), 16)
        if digest % 11 == 0:
            core.record_error()
            return None
        core.record_call(100, 7, True, finish_reason="stop", reasoning_tokens=None, latency_s=0.25)
        if digest % 11 == 1:
            return "not json"
        if "intents" in messages[0]["content"]:
            return json.dumps({"intents": [["Show-Empathy"], ["no-need", "Describe Need"]][digest % 2]})
        items = ["Food", "water", "Firewood", "Not Given"]
        return json.dumps({"high": items[digest % 4], "medium": items[(digest >> 3) % 4],
                           "low": items[(digest >> 5) % 4]})
    return call_api


def run(core, script_dir, argv, call_api, row_fields=False):
    """run_cli as a runner would, stdout swallowed. Returns the SystemExit code, or None."""
    os.makedirs(script_dir, exist_ok=True)
    if row_fields:
        core.enable_row_fields()
    old_argv = sys.argv
    sys.argv = ["runner.py"] + argv
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            core.run_cli(call_api, "fake/model-1.0", os.path.join(script_dir, "runner.py"))
    except SystemExit as stop:
        return stop.code
    finally:
        sys.argv = old_argv
    return None


def tree(root):
    """{relative path: bytes} of every file under root, run_config.json without its start time."""
    out = {}
    for path in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
        if os.path.isdir(path):
            continue
        with open(path, "rb") as handle:
            body = handle.read()
        if path.endswith("run_config.json"):
            config = json.loads(body)
            config.pop("started", None)
            config["subsample"] = os.path.basename(config["subsample"])
            body = json.dumps(config, sort_keys=True).encode()
        out[os.path.relpath(path, root)] = body
    return out


def parse_code(core, argv, script_file):
    old_argv = sys.argv
    sys.argv = ["runner.py"] + argv
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            args = core.parse_cli("fake/model-1.0", script_file)
        return 0, args
    except SystemExit as stop:
        # the process's exit status: SystemExit("message") exits 1, as the interpreter does
        return (1 if isinstance(stop.code, str) else stop.code), None
    finally:
        sys.argv = old_argv


# ── Part A ─────────────────────────────────────────────────────────────────────────────────────

def part_a(tmp):
    try:
        old_src = subprocess.run(["git", "-C", REPO, "show", f"{BASE}:{CORE_PATH}"], check=True,
                                 capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"SKIPPED Part A: no git history here ({type(error).__name__}) — run it in the repo")
        return False
    old_path = os.path.join(tmp, "old_core.py")
    with open(old_path, "w", encoding="utf-8") as handle:
        handle.write(old_src)
    new_path = os.path.join(HERE, "neg_eval_core.py")

    # A1 · prompts, all three modes, 300 real dialogues
    with open(os.path.join(HERE, "NegotiationToM.json"), encoding="utf-8") as handle:
        data = json.load(handle)[:300]
    old, new = load_core(old_path), load_core(new_path)
    same, fingerprints = True, True
    for mode in (None, "shuffle", "paraphrase"):
        old.PERTURB["name"] = new.PERTURB["name"] = mode
        fingerprints &= old.prompt_fingerprint() == new.prompt_fingerprint()
        for d in data:
            t = d["dialogue"]
            for builder, call in (("desire_messages", (t, "agent_2")),
                                  ("belief_messages", (t, "agent_1", "agent_2")),
                                  ("intention_messages", (t, t[-1]))):
                same &= getattr(old, builder)(*call) == getattr(new, builder)(*call)
    check("A1 prompts identical: 300 dialogues x 3 tasks x {none, shuffle, paraphrase}", same)
    check("A1 prompt_fingerprint identical in all three modes", fingerprints)

    # A2 · every existing invocation writes byte-identical files under both cores
    data_path, ids = small_data(tmp)
    subsample = write_ids(os.path.join(tmp, "criteria_subsample.json"), ids[:4])
    scenarios = {
        "untagged full": ["--task", "all", "--data", data_path, "--save-every", "2"],
        "shard 1 of 3": ["--task", "all", "--data", data_path, "--shard", "1", "--total-shards", "3"],
        "pilot": ["--task", "all", "--data", data_path, "--pilot", "--pilot-frac", "0.5"],
        "rep1": ["--task", "all", "--data", data_path, "--subsample", subsample, "--tag", "rep1"],
        "perturb-shuffle": ["--task", "desire", "--data", data_path, "--subsample", subsample,
                            "--tag", "perturb-shuffle", "--perturb", "shuffle"],
        "smoke-x": ["--task", "intention", "--data", data_path, "--subsample", subsample,
                    "--tag", "smoke-x"],
    }
    for row_fields in (False, True):
        for name, argv in scenarios.items():
            outs, codes = [], []
            for which, path in (("old", old_path), ("new", new_path)):
                folder = os.path.join(tmp, f"A2_{which}_{row_fields}_{name.replace(' ', '_')}", "NEG_Fake")
                core = load_core(path)
                codes.append(run(core, folder, argv, fake_call_api(core), row_fields))
                # a resume over the same files: every stored uid skipped, as before
                core = load_core(path)
                codes.append(run(core, folder, argv, fake_call_api(core), row_fields))
                outs.append(tree(folder))
            rows = sum(body.count(b"\n") for p, body in outs[0].items() if p.endswith(".jsonl"))
            check(f"A2 {name}, row fields {'on' if row_fields else 'off'}: identical files "
                  f"({len(outs[0])} files, {rows} rows), run and resume",
                  outs[0] == outs[1] and codes[:2] == codes[2:] and rows > 0,
                  f"files {sorted(set(outs[0]) ^ set(outs[1]))} differ-in-set; "
                  f"{[p for p in outs[0] if outs[1].get(p) != outs[0][p]]} differ; codes {codes}")

    # A3 · parse_cli accepts and rejects the same command lines (the reject message may name sample5)
    script_file = os.path.join(tmp, "A3", "NEG_Fake", "runner.py")
    os.makedirs(os.path.dirname(script_file), exist_ok=True)
    lines = [["--task", "all"], ["--tag", "rep1"], ["--tag", "shard0of5", "--subsample", subsample],
             ["--tag", "full", "--subsample", subsample], ["--subsample", subsample],
             ["--perturb", "shuffle"], ["--tag", "rep1", "--subsample", subsample, "--pilot"],
             ["--tag", "rep2", "--subsample", subsample, "--total-shards", "2"],
             ["--tag", "perturb-shuffle", "--subsample", subsample],
             ["--shard", "3", "--total-shards", "2"], ["--pilot", "--pilot-frac", "0"],
             ["--tag", "rep3", "--subsample", subsample], ["--tag", "smoke-abc", "--subsample", subsample],
             ["--pilot"],
             ["--shard", "1", "--total-shards", "5"]]
    agree = True
    for argv in lines:
        argv = argv + ["--data", data_path]
        a, b = parse_code(load_core(old_path), argv, script_file), parse_code(load_core(new_path), argv, script_file)
        agree &= a[0] == b[0] and (a[1] is None or vars(a[1]) == vars(b[1]))
    check(f"A3 parse_cli: same verdict and same parsed args on {len(lines)} command lines", agree)

    # A4 · negotiate() without `fixed` sends exactly what it sent before, and settles the same way
    def probe_client(log):
        def create(**kwargs):
            log.append(kwargs)
            if kwargs.get("reasoning_effort") == "minimal":
                raise RuntimeError("Unsupported value: 'reasoning_effort' does not support 'minimal'. "
                                   "Supported values are: 'low', 'medium', and 'high'.")
            if "max_tokens" in kwargs:
                raise RuntimeError("Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead.")
            return SimpleNamespace()
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    outcomes, logs = [], []
    for path in (old_path, new_path):
        log = []
        with contextlib.redirect_stdout(io.StringIO()):
            outcomes.append(load_core(path).negotiate(
                probe_client(log), "m", {"max_tokens": 8, "seed": 42, "reasoning_effort": "minimal"}))
        logs.append(log)
    check("A4 negotiate() with no `fixed`: identical probe calls and identical result",
          logs[0] == logs[1] and outcomes[0] == outcomes[1] and len(logs[0]) == 3, str(logs))

    # A5 · error classification: unchanged except DeepInfra's out-of-balance 402
    errors = ["Error code: 429 - rate limit, try again in 8.64s", "insufficient_quota",
              "HTTP 503 upstream unavailable", "used all available credits or reached its monthly spending limit",
              "This request requires more credits, or fewer max_tokens. You requested up to 8192 tokens, "
              "but can only afford 8119", "generate_requests_per_model_per_day, limit: 10000. Please retry in 18h7m",
              "Error code: 429 - Model busy, retry later (engine_overloaded)", "billing details", "14012 tokens"]
    old, new = load_core(old_path), load_core(new_path)
    same = all(old.is_billing_failure(e) == new.is_billing_failure(e)
               and old.is_daily_quota_failure(e) == new.is_daily_quota_failure(e) for e in errors)
    deepinfra = ("Error code: 402 - {'error': {'message': 'You need positive balance to do inference. "
                 "Please add balance manually or setup top-up'}}")
    check("A5 is_billing_failure / is_daily_quota_failure unchanged on 9 known errors; DeepInfra's "
          "402 now halts (it retried before)",
          same and not old.is_billing_failure(deepinfra) and new.is_billing_failure(deepinfra))
    return True


# ── Part B ─────────────────────────────────────────────────────────────────────────────────────

def reply(content="", reasoning=None, finish="stop", prompt=50, completion=9, reasoning_tokens=None,
          cost=0.0001):
    message = SimpleNamespace(content=content, reasoning_content=reasoning)
    usage = SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, estimated_cost=cost,
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens))
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)],
                           usage=usage, model="fake/served-model")


def sample_runner(core, script_dir, behaviour, thinking_off=False):
    """A sample runner's call_api over a scripted fake client: behaviour(sent, stage) -> reply."""
    cut = core.CutRetry("CEILING", "RETRY", "FORCE", 64)

    def read(response, stage):
        message = response.choices[0].message
        return message.content or "", (message.reasoning_content or message.content or "")

    def call_api(messages, model):
        return cut(messages, lambda sent, stage: core.sample_call(
            behaviour, read, sent, stage, model, script_dir, thinking_off=thinking_off), model)
    return call_api


def quiet(core):
    core.retry_delay = lambda *a, **k: 0.0
    core.backoff_sleep = lambda seconds: None


def runner_core(path, config=None):
    """A core as a sample runner leaves it: its config registered before parse_cli."""
    core = load_core(path)
    core.set_runner_config(config or {"route": "fake"})
    return core


def part_b(tmp):
    data_path, ids = small_data(tmp)
    bench = os.path.dirname(data_path)
    sample5 = write_ids(os.path.join(bench, "sample5.json"), ids[:4])
    smoke = write_ids(os.path.join(tmp, "smoke.json"), ids[:1])
    outside = write_ids(os.path.join(tmp, "outside.json"), ids[5:6])
    criteria = write_ids(os.path.join(tmp, "criteria.json"), ids[:4])
    folder = os.path.join(bench, "NEG_Fake")
    os.makedirs(folder, exist_ok=True)
    script_file = os.path.join(folder, "runner.py")
    new_path = os.path.join(HERE, "neg_eval_core.py")
    base = ["--task", "all", "--data", data_path]

    # B1 · the tag and its subsample
    core = runner_core(new_path)
    ok_tag, args = parse_code(core, base + ["--subsample", sample5, "--tag", "sample5"], script_file)
    check("B1 --tag sample5 with sample5.json accepted; writes results_sample5/",
          ok_tag == 0 and core.tag_root(folder, "sample5") == os.path.join(folder, "results_sample5")
          and core.output_paths(folder, "desire", "m", 0, 1, tag="sample5")[0]
          == os.path.join(folder, "results_sample5", "desire"))
    check("B1 --tag sample5 with another subsample refused (exit 1)",
          parse_code(runner_core(new_path), base + ["--subsample", criteria, "--tag", "sample5"],
                     script_file)[0] == 1)
    check("B1 --tag smoke-sample5 with a subset accepted, writes smoke_sample5/; outside refused",
          parse_code(runner_core(new_path), base + ["--subsample", smoke, "--tag", "smoke-sample5"],
                     script_file)[0] == 0
          and core.tag_root(folder, "smoke-sample5") == os.path.join(folder, "smoke_sample5")
          and parse_code(runner_core(new_path), base + ["--subsample", outside, "--tag", "smoke-sample5"],
                         script_file)[0] == 1)
    check("B1 sample5 cannot be sharded or piloted (exit 1)",
          parse_code(runner_core(new_path), base + ["--subsample", sample5, "--tag", "sample5",
                                                   "--total-shards", "2"], script_file)[0] == 1
          and parse_code(runner_core(new_path), base + ["--subsample", sample5, "--tag", "sample5",
                                                       "--pilot"], script_file)[0] == 1)
    check("B1 (fix 4) a legacy runner — no runner config registered — is refused sample5 and "
          "smoke-sample5 (exit 1)",
          parse_code(load_core(new_path), base + ["--subsample", sample5, "--tag", "sample5"],
                     script_file)[0] == 1
          and parse_code(load_core(new_path), base + ["--subsample", smoke, "--tag", "smoke-sample5"],
                         script_file)[0] == 1)

    # B2 · a run: one row cut twice and forced, one failing every attempt, the rest answering
    with open(data_path, encoding="utf-8") as handle:
        first_dialogue = "\n".join(json.load(handle)[0]["dialogue"])
    state = {"fail": True, "calls": []}

    def behaviour(sent, stage):
        state["calls"].append(stage)
        user = sent[-1]["content"] if stage != "forced" else sent[-3]["content"]
        if "What are agent_2's High" in user and first_dialogue in user:   # one desire row
            if stage == "forced":
                return reply('{"high":"Food","medium":"Water","low":"Firewood"}', prompt=70, completion=12)
            return reply("I think... " * 5, finish="length", completion=8192)
        if "agent_1 believe" in user and first_dialogue in user and state["fail"]:
            raise RuntimeError("HTTP 503 upstream unavailable")      # one belief row, every attempt
        if "intents" in sent[0]["content"]:
            return reply('{"intents":["Show-Empathy"]}')
        return reply('{"high":"Food","medium":"Not Given","low":"water"}')

    core = load_core(new_path)
    quiet(core)
    core.set_runner_config({"route": "fake", "ceiling": "CEILING"})
    core.enable_sample_fields(sample="sample5", seed=42)
    code = run(core, folder, base + ["--subsample", sample5, "--tag", "sample5", "--save-every", "1"],
               sample_runner(core, folder, behaviour))
    root = os.path.join(folder, "results_sample5")
    rows = {t: core.load_checkpoint(os.path.join(root, t, "model-1_0.jsonl"))[1]
            for t in ("desire", "belief", "intention")}
    every = [r for t in rows.values() for r in t]
    fields = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "latency_s", "finish_reason",
              "n_attempts", "parse_ok", "failed", "ts", "sample", "seed", "served_model",
              "reasoning_chars", "think_tag_calls", "attempts_without_usage", "billed_estimated_cost",
              "cut_retry", "forced_answer", "prior_failed_runs", "halted")
    check(f"B2 {len(every)} rows, every one carries every sample field",
          len(every) == 8 + 8 + sum(1 for _ in rows["intention"]) and len(rows["intention"]) > 0
          and all(all(f in r for f in fields) for r in every)
          and not os.path.exists(os.path.join(folder, "results")))
    forced = [r for r in rows["desire"] if r.get("forced_answer")]
    f = forced[0] if forced else {}
    check("B2 CutRetry: cut, retried, forced — marked, tokens summed, n_attempts counts every request",
          len(forced) == 1 and f["cut_retry"] and f["first_finish_reason"] == "length"
          and f["retry_finish_reason"] == "length" and f["finish_reason"] == "stop"
          and f["n_attempts"] == 3 and f["completion_tokens"] == 8192 * 2 + 12
          and f["prompt_tokens"] == 50 + 50 + 70 and f["desire_em"] in (0, 1) and f["parse_ok"]
          and f["first_response"].startswith("I think"), json.dumps(f)[:400])
    failed = [r for r in rows["belief"] if r["failed"]]
    g = failed[0] if failed else {}
    check("B2 a row that fails every attempt is written failed, 5 attempts, none with usage; exit 1",
          len(failed) == 1 and g["raw_response"] == "" and g["n_attempts"] == 5
          and g["attempts_without_usage"] == 5 and g["belief_em"] == 0 and not g["parse_ok"]
          and code == 1, f"code {code} {json.dumps(g)[:300]}")
    plain = [r for r in every if not r["failed"] and not r["cut_retry"]]
    check("B2 an ordinary row: 1 attempt, served_model and seed recorded, DeepInfra cost summed",
          plain and all(r["n_attempts"] == 1 and r["served_model"] == "fake/served-model"
                        and r["seed"] == 42 and abs(r["billed_estimated_cost"] - 0.0001) < 1e-12
                        for r in plain))
    with open(os.path.join(root, "run_config.json"), encoding="utf-8") as handle:
        stored = json.load(handle)
    check("B2 run_config.json records the runner config", stored.get("runner_config")
          == {"ceiling": "CEILING", "route": "fake"})

    # B3 · resume: only the failed row is called again, and keeps what it cost
    state["fail"], state["calls"] = False, []
    core = load_core(new_path)
    quiet(core)
    core.set_runner_config({"route": "fake", "ceiling": "CEILING"})
    core.enable_sample_fields(sample="sample5", seed=42)
    code = run(core, folder, base + ["--subsample", sample5, "--tag", "sample5", "--save-every", "1"],
               sample_runner(core, folder, behaviour))
    again = {t: core.load_checkpoint(os.path.join(root, t, "model-1_0.jsonl"))[1]
             for t in ("desire", "belief", "intention")}
    redone = [r for r in again["belief"] if r["uid"] == g.get("uid")]
    h = redone[0] if redone else {}
    unchanged = all(a == b for t in ("desire", "intention") for a, b in zip(rows[t], again[t]))
    check("B3 resume called exactly one request (the failed row) and exits 0",
          state["calls"] == ["first"] and code == 0, f"{state['calls']} code {code}")
    check("B3 the redone row is answered and carries prior_* from the failed run",
          len(redone) == 1 and not h["failed"] and h["n_attempts"] == 1
          and h["prior_n_attempts"] == 5 and h["prior_failed_runs"] == 1
          and h["prior_attempts_without_usage"] == 5 and len(again["belief"]) == 8, json.dumps(h)[:300])
    check("B3 every other stored row untouched", unchanged)

    # B4 · a changed runner config is refused before any call
    core = load_core(new_path)
    core.set_runner_config({"route": "fake", "ceiling": "A DIFFERENT CEILING"})
    check("B4 resume under a different runner config refused before any call (exit 1, as bbh)",
          parse_code(core, base + ["--subsample", sample5, "--tag", "sample5"], script_file)[0] == 1)
    bare = os.path.join(bench, "NEG_Bare")
    os.makedirs(os.path.join(bare, "results_sample5", "desire"))
    with open(os.path.join(bare, "results_sample5", "desire", "model-1_0.jsonl"), "w") as handle:
        handle.write('{"uid": "x"}\n')
    check("B4 sample rows without run_config.json refused (exit 1)",
          parse_code(runner_core(new_path), base + ["--subsample", sample5, "--tag", "sample5"],
                     os.path.join(bare, "runner.py"))[0] == 1)
    crit_codes = []
    for path in (os.path.join(tmp, "..", "a", "old_core.py"), new_path):
        crit = os.path.join(bench, f"NEG_Crit_{len(crit_codes)}")
        os.makedirs(os.path.join(crit, "results", "rep1"))
        with open(os.path.join(crit, "results", "rep1", "run_config.json"), "w") as handle:
            json.dump({"model": "another/model"}, handle)
        if os.path.exists(path):
            crit_codes.append(parse_code(load_core(path), base + ["--subsample", criteria, "--tag", "rep1"],
                                         os.path.join(crit, "runner.py"))[0])
    old_ran = os.path.exists(os.path.join(tmp, "..", "a", "old_core.py"))
    check("B4 a criteria tag's changed-config refusal keeps exit 2 (old core and new agree where "
          "Part A ran)", len(crit_codes) == (2 if old_ran else 1) and all(c == 2 for c in crit_codes),
          str(crit_codes))

    # B5 · (fix 2) thinking-off: a reply with reasoning halts with exit 3; the row in flight is
    # written failed with its reasoning; a new run never clears the marker and refuses to start
    # (exit 3, no call) while it exists, or while a stored row shows thinking.
    think_folder = os.path.join(bench, "NEG_Think")
    think_argv = base + ["--subsample", smoke, "--tag", "smoke-sample5"]
    calls = []

    def thinking(sent, stage):
        calls.append(stage)
        return reply('{"high":"Food"}', reasoning="hmm")

    def think_run():
        core = runner_core(new_path, {"route": "fake", "thinking_off": True})
        quiet(core)
        core.enable_sample_fields(sample="smoke-sample5", seed=42)
        return run(core, think_folder, think_argv,
                   sample_runner(core, think_folder, thinking, thinking_off=True))
    marker = os.path.join(think_folder, "smoke-sample5_THINKING_HALT.txt")
    code = think_run()
    stored = [json.loads(line) for p in glob.glob(os.path.join(think_folder, "smoke_sample5", "*",
                                                               "*.jsonl")) for line in open(p) if line.strip()]
    first = stored[0] if stored else {}
    check("B5 a thinking reply halts with exit 3, marker written, the row in flight written failed "
          "with halted=THINKING and its reasoning",
          code == 3 and os.path.exists(marker) and len(stored) == 1 and first["failed"] == 1
          and first["halted"] == "THINKING" and first["reasoning_chars"] == 3
          and first["n_attempts"] == 1, f"code {code}, {json.dumps(stored)[:300]}")
    calls.clear()
    code = think_run()
    check("B5 a resubmit refuses to start (exit 3, no call) and leaves the marker",
          code == 3 and not calls and os.path.exists(marker), f"code {code}, calls {calls}")
    direct = load_core(new_path)
    direct._RUN_CONTEXT["tag"] = "smoke-sample5"
    with contextlib.redirect_stdout(io.StringIO()):
        direct.clear_stale_halt_markers(think_folder)
    check("B5 clear_stale_halt_markers leaves a THINKING_HALT marker in place", os.path.exists(marker))
    os.remove(marker)
    code = think_run()
    check("B5 marker deleted but the thinking row not archived: refused again (exit 3, no call), "
          "marker rewritten", code == 3 and not calls and os.path.exists(marker),
          f"code {code}, calls {calls}")

    # B6 · the runners refuse to start without the sample tag (no call: refused before the probe)
    env = dict(os.environ, DEEPINFRA_API_KEY="x", DEEPSEEK_API_KEY="x")
    refused = []
    for runner in ("NEG_Qwen_DeepInfra/qwen_di_neg_sample.py", "NEG_Gemma_DeepInfra/gemma_di_neg_sample.py",
                   "NEG_Deepseek/deepseek_neg_sample.py"):
        done = subprocess.run([sys.executable, os.path.join(HERE, runner), "--task", "all"],
                              capture_output=True, text=True, env=env, timeout=120)
        refused.append(done.returncode != 0 and "sample rerun only" in done.stderr + done.stdout)
    check("B6 the three sample runners refuse to run without --tag sample5", all(refused), str(refused))

    # B7 · criteria_report.py does not read the sample rows, as the main run or as a tagged run
    report = os.path.join(REPO, ".claude", "scripts", "criteria_report.py")
    fake = os.path.join(tmp, "crit", "NEG_GPT_5.6_Luna")        # a folder the report prices
    shutil.copytree(root, os.path.join(fake, "results_sample5"))
    shutil.copy(new_path, os.path.join(tmp, "crit", "neg_eval_core.py"))
    done = subprocess.run([sys.executable, report, "neg", fake], capture_output=True, text=True,
                          timeout=120)
    try:
        with open(os.path.join(fake, "criteria_summary.json"), encoding="utf-8") as handle:
            summary = json.load(handle)
    except OSError:
        summary = {}
    check("B7 criteria_report.py: no main run and 0/7 tagged runs from a folder holding only "
          "results_sample5/",
          str(summary.get("main_run", {}).get("status", "")).startswith("not available")
          and str(summary.get("tasks", "")).startswith("pending — 0/7"),
          done.stdout[-300:] + done.stderr[-300:])


# ── Part C — the review's fixes (2026-11-30), one scenario each ─────────────────────────────────

def sample_setup(tmp, name, n_ids=4):
    """A fresh benchmark root with its own sample5.json and a model folder."""
    root = os.path.join(tmp, name)
    os.makedirs(root)
    data_path, ids = small_data(root)
    sample5 = write_ids(os.path.join(root, "sample5.json"), ids[:n_ids])
    folder = os.path.join(root, "NEG_Fake")
    with open(data_path, encoding="utf-8") as handle:
        dialogues = {d["dialogue_id"]: "\n".join(d["dialogue"]) for d in json.load(handle)}
    argv = ["--task", "desire", "--data", data_path, "--subsample", sample5, "--tag", "sample5",
            "--save-every", "1"]
    return folder, argv, ids, dialogues


def sample_go(folder, argv, behaviour, config=None, thinking_off=False, cut=True, patch=True,
              timeout=None, sleep=0.0, read=None):
    # a CutRetry runner's config carries forced_answer (CutRetry.config()), as the real ones do
    core = runner_core(os.path.join(HERE, "neg_eval_core.py"),
                       config or ({"route": "fake", "forced_answer": {"prompt": "FORCE"}} if cut
                                  else {"route": "fake"}))
    if patch:
        quiet(core)
    else:
        core.retry_delay = lambda *a, **k: 0.0
    core.enable_sample_fields(sample="sample5", seed=42)
    if timeout:
        core.set_call_timeout(timeout)
    read = read or (lambda r, st: (r.choices[0].message.content or "",
                                   r.choices[0].message.reasoning_content
                                   or r.choices[0].message.content or ""))
    if cut:
        retry = core.CutRetry("CEILING", "RETRY", "FORCE", 64)
        call_api = lambda m, model: retry(m, lambda sent, stage: core.sample_call(   # noqa: E731
            behaviour, read, sent, stage, model, folder, thinking_off=thinking_off, sleep=sleep), model)
    else:
        def call_api(m, model):
            got = core.sample_call(behaviour, read, m, "first", model, folder,
                                   thinking_off=thinking_off, sleep=sleep)
            return None if got is None else got["answer"]
    return run(core, folder, argv, call_api), core


def desire_rows(folder):
    path = os.path.join(folder, "results_sample5", "desire", "model-1_0.jsonl")
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def core_done(row):
    """sample_row_done as a reader calls it — sample10_report.py, one row, no runner registered."""
    return load_core(os.path.join(HERE, "neg_eval_core.py")).sample_row_done(row)


ANSWER = '{"high":"Food","medium":"Not Given","low":"water"}'


def part_c(tmp):
    # C1 · (must-fix 1) a resume stopped part-way keeps the failed rows it has not re-called yet,
    # with their cost; the row in flight at the halt is written too; a later resume conserves it all
    folder, argv, ids, dialogues = sample_setup(tmp, "c1")
    fail_ids = ids[1:3]
    mode = {"phase": 1, "hits": 0}

    def behaviour(sent, stage):
        user = sent[-1]["content"]
        hit = any(f"dialogue:\n{dialogues[i]}\n\nWhat" in user for i in fail_ids)
        if mode["phase"] == 1 and hit:
            return reply("", completion=33, prompt=500)            # billed, empty: retried, then failed
        if mode["phase"] == 2 and hit:
            mode["hits"] += 1
            if mode["hits"] == 2:
                raise RuntimeError("Error code: 402 - {'error': {'message': 'You need positive balance "
                                   "to do inference. Please add balance manually or setup top-up'}}")
        return reply(ANSWER)

    def bill(rows):
        return (sum(r["n_attempts"] + (r["prior_n_attempts"] or 0) for r in rows),
                sum((r["completion_tokens"] or 0) + (r["prior_completion_tokens"] or 0) for r in rows))
    code1, _ = sample_go(folder, argv, behaviour)
    run1 = desire_rows(folder)
    mode["phase"] = 2
    code2, _ = sample_go(folder, argv, behaviour)
    run2 = desire_rows(folder)
    halted = [r for r in run2 if r["halted"]]
    check("C1 run 1: 4 rows fail, exit 1; run 2 halts on billing at its 2nd re-call and still holds "
          "all 8 rows — the 2 not yet re-called untouched, the one in flight written failed",
          code1 == 1 and sum(r["failed"] for r in run1) == 4 and code2 not in (0, 1, None)
          and len(run2) == 8 and sum(r["failed"] for r in run2) == 3
          and len(halted) == 1 and halted[0]["halted"] == "BILLING"
          and halted[0]["prior_failed_runs"] == 1 and halted[0]["prior_n_attempts"] == 5
          and sum(1 for a in run1 for b in run2 if a["failed"] and a == b) == 2,
          f"codes {code1!r} {str(code2)[:40]}; {len(run2)} rows, halted {halted}")
    mode["phase"] = 3
    code3, _ = sample_go(folder, argv, behaviour)
    run3 = desire_rows(folder)
    redone = [r for r in run3 if any(r["uid"].startswith(i + "_") for i in fail_ids)]
    check("C1 run 3: exit 0, 8 rows; every originally failed row carries its history and the bill "
          "is conserved across all three runs (29 requests, 732 completion tokens)",
          code3 == 0 and len(run3) == 8 and not any(r["failed"] for r in run3)
          and all(r["prior_failed_runs"] >= 1 for r in redone)
          and sorted(r["prior_failed_runs"] for r in redone) == [1, 1, 1, 2]
          and bill(run3) == (24 + 2 + 3, 696 + 9 + 3 * 9),
          f"code {code3}, bill {bill(run3)}, prior_failed_runs {[r['prior_failed_runs'] for r in redone]}")

    # C2 · (fix 5) the pacing sleep runs outside the watchdog: an answer just under the ceiling is kept
    folder, argv, ids, _ = sample_setup(tmp, "c2", n_ids=1)
    slow = {"n": 0}

    def slow_first(sent, stage):
        slow["n"] += 1
        if slow["n"] == 1:
            import time
            time.sleep(1.5)
        return reply(ANSWER)
    code, core = sample_go(folder, argv, slow_first, patch=False, timeout=2, sleep=1.0)
    rows = desire_rows(folder)
    check("C2 answered at 1.5 s of a 2 s ceiling, then 1 s of pacing: kept, 1 attempt, no timeout",
          code == 0 and core.STATS["timeouts"] == 0 and rows[0]["n_attempts"] == 1
          and slow["n"] == len(rows), f"code {code}, timeouts {core.STATS['timeouts']}, calls {slow['n']}")

    # C3 · exit codes. A runner WITHOUT CutRetry (Gemma) whose reply ends at max_tokens: done, as in
    # bbh — finish_reason says length, the run exits 0, a resubmit calls nothing and bills nothing
    # (re-review r7). A CutRetry runner's row left at length with no forced answer IS unfinished:
    # exit 1, and resume calls it again. A forced answer at its cap, or one that reasoned: exit 2.
    folder, argv, ids, dialogues = sample_setup(tmp, "c3", n_ids=2)
    target = f"dialogue:\n{dialogues[ids[1]]}\n\nWhat"
    phase = {"calls": 0}

    def gemma(sent, stage):
        phase["calls"] += 1
        cut = target in sent[-1]["content"]                   # deterministic: cut on every call
        return reply(ANSWER, finish="length" if cut else "stop", completion=4096 if cut else 9)
    codes = []
    for _ in range(3):
        codes.append(sample_go(folder, argv, gemma, cut=False)[0])
        if len(codes) == 1:
            first_calls, phase["calls"] = phase["calls"], 0
    rows = desire_rows(folder)
    cut_rows = [r for r in rows if r["uid"].startswith(ids[1] + "_")]
    check("C3 Gemma (no CutRetry) cut at max_tokens on every call: done — exit 0 three times, the "
          "resubmits call nothing, the rows keep finish_reason length and are billed once",
          codes == [0, 0, 0] and first_calls == 4 and phase["calls"] == 0 and len(cut_rows) == 2
          and all(r["finish_reason"] == "length" and r["cut_retry_runner"] is False
                  and r["prior_failed_runs"] == 0 and r["completion_tokens"] == 4096 for r in cut_rows)
          and all(core_done(r) for r in rows),
          f"codes {codes}, calls {first_calls} then {phase['calls']}")

    folder, argv, ids, dialogues = sample_setup(tmp, "c3cut", n_ids=1)
    phase = {"n": 1, "calls": 0}

    def retry_cut_nothing_back(sent, stage):
        phase["calls"] += 1
        if phase["n"] == 1:   # both stages cut; the retry hands back no reasoning, so no forced answer
            return reply(ANSWER, finish="length", completion=8192)
        return reply(ANSWER)
    deepseek_read = lambda r, st: (r.choices[0].message.content or "",                # noqa: E731
                                   r.choices[0].message.reasoning_content or "")
    code1, _ = sample_go(folder, argv, retry_cut_nothing_back, read=deepseek_read)
    first_calls, phase["n"], phase["calls"] = phase["calls"], 2, 0
    code2, _ = sample_go(folder, argv, retry_cut_nothing_back, read=deepseek_read)
    rows = desire_rows(folder)
    check("C3 a CutRetry runner's row left at length with no forced answer: unfinished, exit 1; "
          "resume calls exactly those (exit 0, prior_failed_runs 1)",
          code1 == 1 and first_calls == 4 and code2 == 0 and phase["calls"] == 2
          and all(r["cut_retry_runner"] is True and r["finish_reason"] == "stop"
                  and r["prior_failed_runs"] == 1 for r in rows),
          f"codes {code1} {code2}, calls {first_calls} then {phase['calls']}")
    for label, forced in (("at its cap", reply(ANSWER, finish="length")),
                          ("that reasoned", reply(ANSWER, reasoning="again"))):
        folder, argv, ids, dialogues = sample_setup(tmp, "c3" + label.replace(" ", "_"), n_ids=1)
        n = {"calls": 0}

        def cut_twice(sent, stage, forced=forced):
            n["calls"] += 1
            if stage == "forced":
                return forced
            return reply("thinking " * 3, finish="length", completion=8192)
        code1, _ = sample_go(folder, argv, cut_twice)
        first_calls, n["calls"] = n["calls"], 0
        code2, _ = sample_go(folder, argv, cut_twice)
        check(f"C3 a forced answer {label}: exit 2, kept on resume (no call, exit 2 again)",
              code1 == 2 and code2 == 2 and first_calls == 6 and n["calls"] == 0,
              f"codes {code1} {code2}, calls {first_calls} then {n['calls']}")

    # C4 · (fix 7) a sample run's halt advice says resubmit, not prune_failed_rows.py
    core = load_core(os.path.join(HERE, "neg_eval_core.py"))
    core.STATS["errors"] = 3
    legacy = core._prune_advice()
    core._RUN_CONTEXT["tag"] = "sample5"
    sample = core._prune_advice()
    check("C4 _prune_advice: a sample run is told to resubmit; every other run keeps its advice",
          "prune_failed_rows.py before resubmitting" in legacy and sample.startswith("Resubmit")
          and "Do not run prune_failed_rows.py" in sample)

    # C5 · (fix 8) sample saves are atomic: every save goes through os.replace, no .tmp is left
    folder, argv, ids, _ = sample_setup(tmp, "c5", n_ids=2)
    replaced, real_replace = [], os.replace
    os.replace = lambda a, b: (replaced.append((a, b)), real_replace(a, b))[1]
    try:
        code, _ = sample_go(folder, argv, lambda sent, stage: reply(ANSWER))
    finally:
        os.replace = real_replace
    jsonl = os.path.join(folder, "results_sample5", "desire", "model-1_0.jsonl")
    check("C5 every sample save is tmp + os.replace (one per row and the final), no .tmp left",
          code == 0 and len(replaced) == 5 and all(a == jsonl + ".tmp" and b == jsonl for a, b in replaced)
          and not glob.glob(os.path.join(folder, "**", "*.tmp"), recursive=True), str(replaced[:2]))

    # C6 · SIGTERM (scancel, wall clock) mid-row: exit 143, the row in flight written failed
    folder, argv, ids, _ = sample_setup(tmp, "c6", n_ids=2)
    sent_term = {"n": 0}

    def terminated(sent, stage):
        sent_term["n"] += 1
        if sent_term["n"] == 3:
            os.kill(os.getpid(), signal.SIGTERM)
        return reply(ANSWER)
    try:
        code, _ = sample_go(folder, argv, terminated)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    rows = desire_rows(folder)
    stopped = [r for r in rows if r["halted"]]
    check("C6 SIGTERM mid-row: exit 143, 2 answered rows and the one in flight written failed "
          "(halted SystemExit: 143); resume calls it",
          code == 143 and len(rows) == 3 and len(stopped) == 1 and stopped[0]["failed"] == 1
          and stopped[0]["halted"] == "SystemExit: 143", f"code {code}, {json.dumps(stopped)[:200]}")

    # C7 · (must-fix 3) a runner whose provider key is unset refuses before building a client — even
    # with OPENAI_API_KEY set, which the SDK would otherwise send to DeepInfra or DeepSeek
    outcomes = []
    for runner, var in (("NEG_Qwen_DeepInfra/qwen_di_neg_sample.py", "DEEPINFRA_API_KEY"),
                        ("NEG_Gemma_DeepInfra/gemma_di_neg_sample.py", "DEEPINFRA_API_KEY"),
                        ("NEG_Deepseek/deepseek_neg_sample.py", "DEEPSEEK_API_KEY")):
        env = dict(os.environ, OPENAI_API_KEY="sk-must-not-leave-this-machine")
        env[var] = ""                         # present but empty: ../.env cannot fill it in
        done = subprocess.run([sys.executable, os.path.join(HERE, runner), "--task", "all"],
                              capture_output=True, text=True, env=env, timeout=120)
        outcomes.append(done.returncode == 1 and f"{var} is not set" in done.stderr
                        and "negotiating" not in done.stdout)
    check("C7 an unset provider key: each runner exits 1 naming it, before any client or probe",
          all(outcomes), str(outcomes))

    # C8 · (fix 4) the legacy DeepSeek runner refuses --tag sample5 and writes nothing
    neg_deepseek = os.path.join(HERE, "NEG_Deepseek")
    before = os.path.exists(os.path.join(neg_deepseek, "results_sample5"))
    done = subprocess.run([sys.executable, os.path.join(neg_deepseek, "deepseek_neg_eval.py"),
                           "--tag", "sample5", "--subsample", os.path.join(HERE, "sample5.json")],
                          capture_output=True, text=True, timeout=120,
                          env=dict(os.environ, DEEPSEEK_API_KEY="x"))
    check("C8 legacy deepseek_neg_eval.py --tag sample5: refused (exit 1), no results_sample5/",
          done.returncode == 1 and "only a *_neg_sample.py runner" in done.stderr
          and os.path.exists(os.path.join(neg_deepseek, "results_sample5")) == before,
          done.stderr[-200:])


def main():
    tmp = tempfile.mkdtemp(prefix="neg_sample5_test_")
    try:
        os.makedirs(os.path.join(tmp, "a"))
        os.makedirs(os.path.join(tmp, "b"))
        os.makedirs(os.path.join(tmp, "c"))
        ran_a = part_a(os.path.join(tmp, "a"))
        part_b(os.path.join(tmp, "b"))
        part_c(os.path.join(tmp, "c"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    failed = [name for name, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} passed")
    if failed:
        print("FAILED:", *failed, sep="\n  ")
        sys.exit(1)
    print("ALL PASSED" if ran_a else "PASSED (Part A SKIPPED — not the full proof)")


if __name__ == "__main__":
    main()
