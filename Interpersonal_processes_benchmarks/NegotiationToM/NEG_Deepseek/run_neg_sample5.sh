#!/usr/bin/env bash
#SBATCH --account=p32983
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8GB
#SBATCH --time=24:00:00
#SBATCH --job-name=neg_s5_deepseek
#SBATCH --output=/gpfs/projects/p32983/Interpersonal_processes_benchmarks/NegotiationToM/NEG_Deepseek/log_sample5.txt
#SBATCH --error=/gpfs/projects/p32983/Interpersonal_processes_benchmarks/NegotiationToM/NEG_Deepseek/log_sample5.err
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
# Wall time: thinking is on, capped by the prompt (five sentences) and max_tokens=16384. Three local
# smokes (2026-11-30, one dialogue, 5 rows each) took 1.9-24 s a row at 166-2,594 completion tokens
# and cut nothing, so 709 rows are ~1-3 h; DeepSeek queues rather than refusing, so 24 h is margin.
#
# Exit codes (the [sample audit] block at the end of the log; bbh's convention):
#   0  every row present and answered.
#   1  rows missing, failed or unfinished (cut at the cap with no forced answer), a BILLING /
#      QUOTA / FAILURE halt, or a refusal at start (another config, rows without run_config.json)
#      — read NEG_Deepseek/sample5_*_HALT.txt and the log, and fix what they name. Then resubmit
#      this script: resume keeps the answered rows and calls exactly the others again; a held row
#      stays on disk until replaced, and prior_* keeps what earlier runs spent.
#   2  a forced answer filled its own cap or reasoned again — read those rows before scoring.
#   143 SIGTERM (scancel, wall clock): the row in flight is written failed; resubmit.

module purge
export PYTHONUNBUFFERED=1

DIR=/gpfs/projects/p32983/Interpersonal_processes_benchmarks/NegotiationToM
/projects/p32983/pythonenvs/hai-teams/bin/python "$DIR/NEG_Deepseek/deepseek_neg_sample.py" \
    --model deepseek-flash \
    --task all \
    --subsample "$DIR/sample5.json" \
    --tag sample5 \
    --save-every 1
