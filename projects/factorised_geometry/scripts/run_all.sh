#!/usr/bin/env bash
# One command for everything: tests -> smoke run -> pilot run -> core results
# (each run = build, download, extract; then the write-up analyses on the pilot).
#
#   bash projects/factorised_geometry/scripts/run_all.sh
#
# Output is shown on screen and saved to
# projects/factorised_geometry/data/logs/latest.log. The Mac is kept
# awake while it runs. Safe to rerun: finished work is skipped, so after
# an interruption or once Llama access comes through, run it again.
set -uo pipefail

REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO"
source interp/bin/activate
export PYTHONUNBUFFERED=1

LOG_DIR=projects/factorised_geometry/data/logs
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/run_$(date +%Y%m%d_%H%M%S).log"
ln -sf "$(basename "$LOG")" "$LOG_DIR/latest.log"
exec > >(tee -a "$LOG") 2>&1

caffeinate -dims -w $$ &   # keep the Mac awake until this script exits

step() { echo; echo "=== $(date '+%H:%M:%S') $* ==="; }
CFG=projects/factorised_geometry/configs

step "1/4 tests"
pytest -q interplib/tests projects/factorised_geometry/tests || { echo "TESTS FAILED, stopping"; exit 1; }

step "2/4 smoke run (Qwen2.5-0.5B, 4 topics)"
python projects/factorised_geometry/scripts/run_pipeline.py --config "$CFG/smoke.yaml" \
  || { echo "SMOKE RUN FAILED, stopping"; exit 1; }

step "3/4 pilot run (Qwen2.5-7B, Gemma-2-9B, Llama-3.1-8B)"
echo "Finished stages are skipped; activations -> projects/factorised_geometry/data/activations/pilot/"
python projects/factorised_geometry/scripts/run_pipeline.py --config "$CFG/pilot.yaml"
status=$?

step "4/4 core results (write-up figures)"
python projects/factorised_geometry/scripts/07_core_results.py --config "$CFG/pilot.yaml" || status=1

step "finished (exit $status)"
[ $status -ne 0 ] && echo "Some models were skipped (probably Llama, pending access). Rerun this script once access is granted."
exit $status
