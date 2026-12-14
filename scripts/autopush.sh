#!/bin/bash
# Commit and push code + results every INTERVAL seconds while the Phase 3 queue runs; final push when it ends.
# Respects .gitignore (no FLORES+ text, no venv, no logs).
cd "$(dirname "$0")/.." || exit 1
INTERVAL=${INTERVAL:-3600}
push() {
  git add -A
  if ! git diff --cached --quiet; then
    n=$(cat results/phase3/*/*/timing.jsonl 2>/dev/null | wc -l | tr -d ' ')
    last=$(grep -E "START|DONE|ANALYZED|FAILED|FINISHED" results/phase3/queue.log 2>/dev/null | tail -1 | cut -c12-)
    git commit -q -m "Phase 3 progress: ${n} items processed; queue: ${last:-n/a}

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  fi
  git push -q origin main 2>&1 | tail -2
  echo "[$(date '+%F %T')] pushed $(git rev-parse --short HEAD)"
}
while true; do
  push
  grep -q "QUEUE FINISHED" results/phase3/queue.log 2>/dev/null && { push; echo "queue finished; autopush stopping"; break; }
  sleep "$INTERVAL"
done
