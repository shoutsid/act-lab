#!/usr/bin/env bash
# Run the two arms pre-registered on 2026-11-17, in the only order the quota
# allows: the 400-step screen-validity check first (≈0.4 billed hours), then the
# head-paired 12,000-step arm as two T4x2 sessions of two seeds (≈4.2 h each).
#
# Why one script rather than three commands typed later:
#   - the screen arm is the cheap test of the same launch path the expensive arm
#     uses, so a plumbing failure costs 24 minutes rather than six hours;
#   - the head arm's second session must start only after the first has imported
#     its ledgers, because both write the same experiment directory and a re-push
#     of the whole block would retrain seeds 54/55;
#   - the analysis is the record, not an afterthought: the screen's rank report
#     runs as soon as its rows land, and the head arm's branch is analysed only
#     after all 32 rows exist.
#
# set -e is not used: every step's exit status is logged and decides the next
# step explicitly, so a failed session leaves a named line rather than a silent
# stop. Progress and the drivers' own output go to the log below.
#
# Launch detached:  setsid bash scripts/run_registered_horizon_arms.sh &
set -u -o pipefail

cd "$(dirname "$0")/.." || exit 1

LOG=artifacts/horizon-arms-launch.log
mkdir -p artifacts
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

run() {
    log "+ $*"
    "$@" >> "$LOG" 2>&1
    status=$?
    log "exit=$status: $*"
    return "$status"
}

# The one-shot driver does not gate quota. A session pushed into the tail of a
# week bills what it uses and can be killed before the kernel output is saved,
# which is the failure mode the queue driver's quota gate exists for and this
# path lacks. Each head session measures 4.19 h at the horizon arm's own rate,
# so 4.5 h is the floor. An unreadable quota is not a reason to stall - that is
# the driver's own rule - but a readable shortfall is a reason to stop and
# finish the arm after the 2026-11-21 refresh.
require_quota() {
    need=$1
    remaining=$(kaggle quota --format json 2>/dev/null | python -c '
import json, sys
rows = json.load(sys.stdin)
print(next(float(r["remaining"].rstrip("h")) for r in rows if r["resource"] == "GPU"))
' 2>/dev/null)
    if [ -z "$remaining" ]; then
        log "quota unreadable; proceeding (the driver would not gate this either)"
        return 0
    fi
    log "quota: ${remaining}h remaining, a session needs ${need}h"
    python -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)' \
        "$remaining" "$need" || {
        log "refusing: ${remaining}h left cannot finish a ${need}h session"
        return 1
    }
}

export PYTHONPATH=src

log "=== registered horizon arms: screen-validity-400, then head-horizon12k ==="

run python scripts/kaggle_queue.py --queue archzoo \
    --archzoo-arm screen-validity-400 --poll 60 --timeout 7200
screen_status=$?
if [ "$screen_status" -ne 0 ]; then
    log "screen-validity-400 did not land (exit $screen_status); refusing to spend the head arm's hours on an unproven launch path"
    exit 2
fi
run python scripts/arch_zoo_analyze.py \
    --experiment-id arch-zoo-screen-validity-12k \
    --rank-against arch-zoo-100m-v3-crossed-horizon10x --write
if [ $? -ne 0 ]; then
    log "the screen arm's record did not write; stopping before the head arm"
    exit 2
fi

require_quota 4.5 || exit 3
run python scripts/kaggle_queue.py --queue archzoo \
    --archzoo-arm head-horizon12k --seeds 54,55 --poll 60 --timeout 21600
if [ $? -ne 0 ]; then
    log "head-horizon12k session 1 (seeds 54/55) did not land; stopping"
    exit 3
fi
require_quota 4.5 || exit 3
run python scripts/kaggle_queue.py --queue archzoo \
    --archzoo-arm head-horizon12k --seeds 56,57 --poll 60 --timeout 21600
if [ $? -ne 0 ]; then
    log "head-horizon12k session 2 (seeds 56/57) did not land; the arm is partial and the rule refuses a verdict"
    exit 3
fi

run python scripts/arch_zoo_analyze.py \
    --experiment-id arch-zoo-100m-v4-head-paired-horizon12k \
    --samples 200000 --write
if [ $? -ne 0 ]; then
    log "the head arm's record did not write"
    exit 4
fi

# The landing is the record reproducing from its own runbook, not the analysis
# exiting 0: a killed write leaves the driver's kernel-side artifact in place,
# which is the failure this repository has already paid for once.
run python scripts/check_record_freshness.py \
    --only arch-zoo-100m-v4-head-paired-horizon12k
if [ $? -ne 0 ]; then
    log "the head arm's decision.md does not reproduce from its NOTES.md"
    exit 4
fi

log "=== both registered arms landed; read their decision.md files ==="
