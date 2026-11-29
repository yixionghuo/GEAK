#!/usr/bin/env bash
# fence_lane.sh <exp_root> <task-dir basename>
# Fence the newest kernel-lane eval dir of a task the e2e workflow has given up on (failed or abandoned lane):
#  1. write .geak_abandoned in it, so gpu_lock.sh refuses every later GPU command under it (exit 75);
#  2. stop the processes still working under it (cwd inside the lane dir: a background agent's commands),
#     by pid, TERM then KILL, never by name pattern;
#  3. remove GPU leases whose manager process is gone.
# Prints one JSON line {"lane", "fenced", "stopped"}. Exit 0 also when there is nothing to fence.
set -u
ROOT="${1:?exp_root}"; TASK="${2:?task basename}"
LANE=$(ls -dt "$ROOT"/team_"$TASK"_* 2>/dev/null | head -1)
if [ -z "$LANE" ] || [ ! -d "$LANE" ]; then echo "{\"lane\": \"\", \"fenced\": false, \"stopped\": []}"; exit 0; fi
LANE=$(cd "$LANE" && pwd -P)
date -u +%FT%TZ > "$LANE/.geak_abandoned"
pids=()
for d in /proc/[0-9]*; do
    p=${d#/proc/}; [ "$p" = "$$" ] && continue; [ "$p" = "$PPID" ] && continue
    c=$(readlink "$d/cwd" 2>/dev/null) || continue
    case "$c" in "$LANE"|"$LANE"/*) pids+=("$p") ;; esac
done
[ ${#pids[@]} -gt 0 ] && kill -TERM "${pids[@]}" 2>/dev/null
sleep 3
for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && kill -KILL "$p" 2>/dev/null; done
LOCKS="${GEAK_GPU_LOCK_DIR:-/tmp/team_gpu_locks}"
for f in "$LOCKS"/lease_*.json; do
    [ -e "$f" ] || continue
    m=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('manager_pid',''))" "$f" 2>/dev/null)
    [ -n "$m" ] && ! kill -0 "$m" 2>/dev/null && rm -f "$f"
done
printf '{"lane": "%s", "fenced": true, "stopped": [%s]}\n' "$LANE" "$(IFS=,; echo "${pids[*]}")"
