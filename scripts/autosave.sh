#!/usr/bin/env bash
# Periodically commit data/scripts/README and push to origin while GPU jobs run.
# Usage: setsid nohup bash scripts/autosave.sh [interval_s] > logs/autosave.log 2>&1 &
# Runs while logs/.autosave_on exists; delete it to stop after one final save.
# gpu_pipeline.log is excluded: it grows by tens of MB of kernel debug output.
cd "$(dirname "$0")/.." || exit 1
INTERVAL=${1:-1800}
export GIT_TERMINAL_PROMPT=0

save() {
  git add data scripts README.md logs/collect.log logs/origin32_fix.log logs/backfill.log 2>/dev/null
  if ! git diff --cached --quiet; then
    git commit -q -m "autosave $(date '+%F %T')" && echo "$(date +%T) committed"
  fi
  if timeout 120 git push -q origin HEAD 2>&1; then
    echo "$(date +%T) pushed"
  else
    echo "$(date +%T) push failed (commits kept locally)"
  fi
}

touch logs/.autosave_on
while [ -e logs/.autosave_on ]; do
  save
  sleep "$INTERVAL"
done
save
echo "$(date +%T) autosave finished"
