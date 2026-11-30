#!/usr/bin/env bash
#SBATCH --account=p32983
#SBATCH --partition=short
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=2GB
#SBATCH --time=04:00:00
#SBATCH --job-name=gemma_mmlu_s5
#SBATCH --output=/projects/p32983/Tasks_benchmarks/mmlu/MMLU_Gemma_DeepInfra/log_sample5_shard%a.txt
#SBATCH --error=/projects/p32983/Tasks_benchmarks/mmlu/MMLU_Gemma_DeepInfra/log_sample5_shard%a.err
#SBATCH --open-mode=append

# The 5% sample rerun (the user, 2026-11-30; .claude/references/sample10-plan.md, WP3/WP4b): the 204
# items of ../sample5.json under this model's settled config, PROMPT_V2, every row carrying the
# per-row usage fields. Output: results_sample5/<Subject>/<model>_shard<N>of5.jsonl -- never
# results/. Written 2026-11-15, switched to sample5 2026-11-30, and NOT SUBMITTED: WP9 submits it,
# once the user has verified the scripts.
#
# 5 shards, the project's standing ceiling (quest-cluster.md): each takes a contiguous fifth of every
# subject's sampled items, ~41 rows, one stream with the SIGALRM watchdog on.
# Wall clock 4 h on `short` -- chosen, not measured on a shard: the final --limit 3 smoke on disk (2026-11-15) took 925 s for 39 rows, latency p50 20.7 s,
# max 50 s, so a ~41-row shard needs about a quarter of an hour.
#
# Logs go to absolute paths in this folder, appended to rather than truncated, so a resubmitted
# shard keeps the earlier attempt's log above its own.
#
# Runs in /projects/p32983/Tasks_benchmarks/mmlu/MMLU_Gemma_DeepInfra
# -- it cds there itself, so it can be submitted from any directory.
# A shard that left a failed row exits 1 -- resubmit it; resume calls exactly those rows. A shard
# that gets a reply with reasoning stops at that row and exits 3, leaving
# sample5_shard<N>_THINKING_HALT.txt -- thinking came back on, so the config did not hold: stop and
# look, do not resubmit. Halt
# markers land here as sample5_shard<N>_{BILLING,QUOTA,FAILURE}_HALT.txt. When all five finish:
#   /projects/p32983/pythonenvs/hai-teams/bin/python ../merge_mmlu_shards.py \
#       --model google/gemma-4-31B-it --model-dir . --total-shards 5 --sample sample5
# The merge exits 1 on a missing shard, a failed row, more than one config, or ids that are not
# exactly the sample's.

module purge
export PYTHONUNBUFFERED=1

# the runner resolves its paths from its own location, but the relative script name below
# does not: run from the folder whatever directory sbatch was called in
cd /projects/p32983/Tasks_benchmarks/mmlu/MMLU_Gemma_DeepInfra || exit 1

/projects/p32983/pythonenvs/hai-teams/bin/python gemma_di_mmlu_sample.py \
    --model google/gemma-4-31B-it \
    --sample sample5 \
    --subject all \
    --prompt v2 \
    --shard "$SLURM_ARRAY_TASK_ID" \
    --total-shards 5
