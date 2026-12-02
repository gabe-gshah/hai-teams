#!/usr/bin/env bash
#SBATCH --account=p32983
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=2GB
#SBATCH --time=24:00:00
#SBATCH --job-name=qwen_di_bbh_s5
#SBATCH --output=/projects/p32983/Tasks_benchmarks/bbh/BBH_Qwen_DeepInfra/log_sample5.txt
#SBATCH --error=/projects/p32983/Tasks_benchmarks/bbh/BBH_Qwen_DeepInfra/log_sample5.err
#SBATCH --open-mode=append

# The 5% sample rerun (the user, 2026-11-30; .claude/references/sample10-plan.md, bbh.md): the 252
# items of ../sample5.json at this model's settled config, into results_sample5/ — never results/.
# NOT SUBMITTED: phase 3 waits for the user to verify the scripts (CLAUDE.md).
#
# The log paths above and the runner path below are absolute, so this can be submitted from any
# directory; the logs append, so a resubmit adds to them rather than wiping the earlier attempt's.
# The legacy log.txt/log.err are left alone. The runner resolves its data and output from __file__;
# it needs, beside its folder on Quest: ../bbh_eval_core.py (this change's version), ../sample5.json,
# ../data/, and ../.env holding DEEPINFRA_API_KEY.
#
# One serial job, and no --workers: the SIGALRM watchdog only works on the main thread, so the core
# refuses --workers above 1 for --sample; 252 items do not need more (quest-cluster.md).
# Wall time: two local smokes of 60 rows took 786 s and 385 s an hour apart (2026-11-15; max 113 s a
# row), ~0.5-0.9 h for 252; this route's speed varied 4x on PlanBench, and CutRetry adds calls on a
# cut row — a wide margin.
# Arguments after the script name reach the runner: `sbatch run_bbh_sample5.sh --limit 3` is a
# pilot into smoke_sample5/, whose halt markers are smoke_sample5_*_HALT.txt — the real run's are
# sample5_*_HALT.txt, in the model folder, and a pilot never clears them.
# Exit 1: a row failed every attempt, or was left unfinished at the cap — resubmit: resume calls
# exactly those rows and keeps their history. Exit 2: a forced answer filled its cap or reasoned
# again — read those rows.
# Exit 3: THINKING CAME BACK ON — a call returned reasoning with the switch off; the run halts
# at that row and sample5_THINKING_HALT.txt blocks a restart until someone deletes it.

module purge
export PYTHONUNBUFFERED=1

/projects/p32983/pythonenvs/hai-teams/bin/python /projects/p32983/Tasks_benchmarks/bbh/BBH_Qwen_DeepInfra/qwen_di_bbh_sample.py \
    --model Qwen/Qwen3.5-9B \
    --task all \
    --sample sample5 \
    --prompt v1 \
    "$@"
