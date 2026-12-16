#!/bin/bash
# Live test status window: runs the whole test suite whenever the code changes
# (and at least every 30 min), prints PASS/FAIL with the time. Low priority so it
# never slows the training. Stop with Ctrl-C.
cd "$(dirname "$0")/.." || exit 1
last=""
while true; do
  now=$(git rev-parse HEAD 2>/dev/null)-$(git status --porcelain | md5)
  if [ "$now" != "$last" ] || [ $(( $(date +%s) - ${ran:-0} )) -gt 1800 ]; then
    last="$now"; ran=$(date +%s)
    echo "=== $(date '+%H:%M:%S') running tests ($(git log -1 --format=%h))"
    out=$(PYTHONPATH=. nice -n 15 .venv/bin/python -m pytest -q -p no:cacheprovider 2>&1)
    summary=$(echo "$out" | tail -1)
    if echo "$summary" | grep -q failed; then
      echo "FAIL  $summary"; echo "$out" | grep -E "^(FAILED|ERROR)" | head -10
    else
      echo "PASS  $summary"
    fi
  fi
  sleep 60
done
