#!/usr/bin/env bash
#SBATCH --account=p32983
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=2GB
#SBATCH --time=04:00:00
#SBATCH --job-name=qwen_di_emo_s10
#SBATCH --output=/projects/p32983/Interpersonal_processes_benchmarks/EmoBench/EMO_Qwen_DeepInfra/log_sample10.txt
#SBATCH --error=/projects/p32983/Interpersonal_processes_benchmarks/EmoBench/EMO_Qwen_DeepInfra/log_sample10.err
#SBATCH --open-mode=append

# The 10% sample rerun (.claude/references/sample10-plan.md WP5, emobench.md): the 41 English items of
# ../sample10.json at this model's settled config, into results_sample10/<EU|EA>/ — never results/.
# Written 2026-11-30. NOT SUBMITTED: phase 3 waits for the user to verify the scripts (CLAUDE.md).
#
# The log paths above and the runner path below are absolute, so this can be submitted from any
# directory; the logs append, so a resubmit adds to them rather than wiping the earlier attempt's.
# The legacy logs in this folder are left alone. The runner resolves its data and output from
# __file__; it needs, beside its folder on Quest: ../emo_sample_core.py, ../sample10.json, ../data/,
# ../src/configs/, ../README.md (visible reasoning is read from it), ../reasoning_visibility.py, and
# ../.env holding DEEPINFRA_API_KEY.
#
# One serial job: 41 rows, one call each, on the main thread where the SIGALRM watchdog works.
# Wall time 4 h on `short` — chosen, not measured on Quest: the local --limit 3 smoke (2026-11-30) took 0.4-0.6 s a row, one call each, none cut; this
# route has run as slow as 12 tokens/s, and a cut row can make three calls of up to 900 s each.
# --save-every 1: a row is on disk as soon as it is paid for (scancel has never triggered the SIGTERM
# final save on Quest — quest-cluster.md).
# Arguments after the script name reach the runner: `--limit 3` appended is a pilot into
# smoke_sample10/, whose halt markers are smoke_sample10_*_HALT.txt — the real run's are
# sample10_*_HALT.txt, in this folder, and a pilot never clears them.
# Exit 1: a row failed every attempt, or was left unfinished at the cap — resubmit: resume calls
# exactly those rows and keeps their history.
# Exit 2: a forced answer filled its cap or reasoned again — read those rows.
# Exit 3: THINKING CAME BACK ON — a call returned reasoning with thinking off; the run halts
# at that row and writes sample10_THINKING_HALT.txt. The marker is cleared at the next start, and a
# restart stops only once it reaches the stored thinking row, after one paid probe: archive
# results_sample10/, do not resubmit (the config is no longer the settled one).

module purge
export PYTHONUNBUFFERED=1

/projects/p32983/pythonenvs/hai-teams/bin/python /projects/p32983/Interpersonal_processes_benchmarks/EmoBench/EMO_Qwen_DeepInfra/qwen_di_emo_sample.py \
    --model Qwen/Qwen3.5-9B \
    --task all \
    --sample sample10 \
    --save-every 1 \
    "$@"
