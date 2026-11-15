#!/usr/bin/env bash
# Push section 5.72's third wave when the platform frees one of the two GPU
# sessions the first two waves hold. Re-running the Python pusher would
# republish the code dataset, so this pushes the already-staged folder and
# refuses to create a duplicate c version.
set -u

OWNER="sid123123234"
BASE="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$BASE/artifacts/real-text-null/push-c.log"
mkdir -p "$(dirname "$LOG")"

log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

for attempt in $(seq 1 360); do
  statuses=""
  for wave in a b; do
    status=$(kaggle kernels status "$OWNER/act-realtext-null-$wave" 2>&1 | tail -1)
    statuses="$statuses $wave:${status##* }"
    if echo "$status" | grep -qE 'COMPLETE|ERROR|CANCEL'; then
      if kaggle kernels list -m --page-size 100 2>/dev/null \
          | grep -q "$OWNER/act-realtext-null-c"; then
        log "c already exists; nothing to do"
        exit 0
      fi
      log "pushing c after $wave: $status"
      output=$(kaggle kernels push -p "$BASE/artifacts/real-text-null/kernel/c" 2>&1)
      log "push output: $output"
      if echo "$output" | grep -qi "successfully pushed"; then
        exit 0
      fi
      if echo "$output" | grep -qi "Maximum batch GPU session"; then
        log "slot taken again; waiting for the next poll"
        break
      fi
    fi
  done
  log "poll $attempt:$statuses"
  sleep 120
done
log "gave up waiting for a slot after 12 h"
exit 1
