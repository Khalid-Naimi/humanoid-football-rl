#!/usr/bin/env bash
# Run all training stages one after another, each resuming the previous one.
# Waits for stage 0 to finish first. Progress: runs/pipeline.log
#   nohup caffeinate -i -s bash scripts/run_stages.sh >/dev/null 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
LOG=runs/pipeline.log
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

while pgrep -f "scripts/train.py --stage 0" >/dev/null; do sleep 30; done
[ -f runs/stage0/model.zip ] || { log "stage0 model missing, stopping"; exit 1; }
log "stage 0 finished"

prev=stage0
for spec in "1 40000000" "2 60000000" "3 100000000"; do
  set -- $spec
  stage=$1
  steps=$2
  log "start stage $stage ($steps steps) from $prev"
  if ! .venv/bin/python scripts/train.py --stage "$stage" --steps "$steps" \
      --envs 8 --name "stage$stage" --resume "runs/$prev" \
      > "runs/stage${stage}_train.log" 2>&1; then
    log "stage $stage FAILED, see runs/stage${stage}_train.log"
    exit 1
  fi
  log "finished stage $stage"
  prev="stage$stage"
done
log "all stages done"
