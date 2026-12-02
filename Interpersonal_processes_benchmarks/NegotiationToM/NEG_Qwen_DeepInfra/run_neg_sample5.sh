#!/usr/bin/env bash
#SBATCH --account=p32983
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8GB
#SBATCH --time=48:00:00
#SBATCH --job-name=neg_s5_qwen_di
#SBATCH --output=/gpfs/projects/p32983/Interpersonal_processes_benchmarks/NegotiationToM/NEG_Qwen_DeepInfra/log_sample5.txt
#SBATCH --error=/gpfs/projects/p32983/Interpersonal_processes_benchmarks/NegotiationToM/NEG_Qwen_DeepInfra/log_sample5.err
#SBATCH --open-mode=append

# NOT SUBMITTED. Phase 3 waits for the user to verify the scripts (CLAUDE.md); nothing of the sample
# rerun is on Quest yet.
#
# The 5% sample rerun (2026-11-30; .claude/references/sample10-plan.md § WP6, negotiationtom.md):
# the 119 dialogues of ../sample5.json — 238 desire + 238 belief + 233 intention rows — at this
# model's settled config, into results_sample5/, never results/. One serial job, not sharded: a
# tagged run refuses --total-shards, and 709 rows do not need more.
#
# Paths are absolute, so this can be submitted from any directory; the logs append, so a resubmit
# adds to them. The runner needs, beside its folder on Quest: ../neg_eval_core.py (this change's
# version), ../sample5.json, ../NegotiationToM.json, and ../.env holding the provider's key.
#
# --save-every 1, and every save atomic: a scancel or wall-clock kill has never triggered a
# final save on Quest (quest-cluster.md). A SIGTERM that does arrive writes the row in flight
# as failed (halted "SystemExit: 143") and exits 143.
# Wall time: this route ran 17-46 s for a 12-token reply on 2026-11-09 and 1 s on 2026-11-04
# (the local smoke, 2026-11-30: 0.5-0.6 s a row, 11-15 completion tokens, nothing cut);
# at 30 s a row plus the 1 s pacing, 709 rows are ~6 h, and CutRetry adds calls on a cut row.
# An answer here is one JSON line; 48 h (the normal partition's limit) is margin for a slow day,
# not an expectation.
#
# Exit codes (the [sample audit] block at the end of the log; bbh's convention):
#   0  every row present and answered.
#   1  rows missing, failed or unfinished (cut at the cap with no forced answer), a BILLING /
#      QUOTA / FAILURE halt, or a refusal at start (another config, rows without run_config.json)
#      — read NEG_Qwen_DeepInfra/sample5_*_HALT.txt and the log, and fix what they name. Then resubmit
#      this script: resume keeps the answered rows and calls exactly the others again; a held row
#      stays on disk until replaced, and prior_* keeps what earlier runs spent.
#   2  a forced answer filled its own cap or reasoned again — read those rows before scoring.
#   3  THINKING CAME BACK ON (sample5_THINKING_HALT.txt): a call returned reasoning on this
#      thinking-off route. Do NOT resubmit — a new run refuses to start while the marker exists or
#      a stored row shows thinking. Archive results_sample5/ and ask the planner (sample10-plan.md).
#   143 SIGTERM (scancel, wall clock): the row in flight is written failed; resubmit.

module purge
export PYTHONUNBUFFERED=1

DIR=/gpfs/projects/p32983/Interpersonal_processes_benchmarks/NegotiationToM
/projects/p32983/pythonenvs/hai-teams/bin/python "$DIR/NEG_Qwen_DeepInfra/qwen_di_neg_sample.py" \
    --model Qwen/Qwen3.5-9B \
    --task all \
    --subsample "$DIR/sample5.json" \
    --tag sample5 \
    --save-every 1
