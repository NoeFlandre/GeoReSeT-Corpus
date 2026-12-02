#!/usr/bin/env bash
# CPU job, the controller of one site's queue: the only committer to the Hub. Every 10 minutes it requeues the
# claims of dead jobs, commits the finished vectors in one batch, and places worker jobs on abaca GPUs (at most
# two waiting per cluster). It chains one successor (-a) while work is left, and cancels it when done.
set -euo pipefail
source "$(dirname "$0")/embed_missing_env.sh"
# Where the Hub-writing controller runs its oarsub: on nancy, or on this frontend when LOCAL_SITE is set.
if [ -n "${LOCAL_SITE:-}" ]; then RUN() { bash -c "$1"; }; else RUN() { RUN "$1"; }; fi
Q="$HOME/georeset-embed"
SRC="$HOME/georeset-src"
LOGS="$Q/logs"
CLUSTERS="${CLUSTERS:-granite gres gruss}"  # abaca clusters of this site
MAX_WORKERS=12
mkdir -p "$LOGS" "$Q/queue"
# Duplicate guard: of several running controllers, the oldest keeps the queue.
running=$(oarstat -u nflandre 2>/dev/null | awk 'NR>2 && $2=="embed-missing-controller" && $6=="R" {print $1}')
for other in $running; do if [ "$other" -lt "$OAR_JOB_ID" ]; then echo "older controller $other runs: exiting"; exit 0; fi; done
# Crash-loop guard: no successor after five starts within an hour.
echo "$(date +%s)" >> "$Q/controller.starts"
recent=$(awk -v now="$(date +%s)" '$1 > now - 3600' "$Q/controller.starts" | wc -l)

pending() { find "$QUEUE/items" "$QUEUE/claims" "$QUEUE/outbox" -name '*.parquet' 2>/dev/null | wc -l; }
submit_workers() {
  local total c waiting blocked now
  now=$(date +%s)
  total=$(oarstat -u nflandre 2>/dev/null | awk 'NR>2 && $2 ~ /^embed-missing-worker/' | wc -l)
  for c in $CLUSTERS; do
    waiting=$(oarstat -u nflandre 2>/dev/null | awk -v n="embed-missing-worker-$c" 'NR>2 && $2==n && $6=="W"' | wc -l)
    blocked=$(cat "$Q/blocked-$c" 2>/dev/null || echo 0)
    if [ "$((now - blocked))" -lt 7200 ]; then continue; fi  # refused twice: left alone for two hours
    if [ "$waiting" -lt 2 ] && [ "$total" -lt "$MAX_WORKERS" ] && [ "$(ls "$QUEUE/items" | wc -l)" -gt 0 ]; then
      RUN "oarsub -q abaca -p \"cluster='$c'\" -l gpu=1,walltime=1:00:00 -n embed-missing-worker-$c -O $LOGS/%jobid%.out -E $LOGS/%jobid%.err \"env MINUTES=40 bash $SRC/scripts/g5k/embed_missing_worker_job.sh\"" || { echo "$now" > "$Q/blocked-$c"; continue; }
      total=$((total + 1))
    fi
  done
}

if [ "$(pending)" -gt 0 ] && [ "$recent" -le 5 ]; then
  successor=$(RUN "oarsub -a $OAR_JOB_ID -q abaca -p gpu_count=0 -l core=2,walltime=12:00:00 -n embed-missing-controller -O $LOGS/%jobid%.out -E $LOGS/%jobid%.err \"bash $SRC/scripts/g5k/embed_missing_controller_job.sh\"" | grep -o 'OAR_JOB_ID=[0-9]*' | cut -d= -f2 || true)
  echo "${successor:-}" > "$Q/controller.successor"
fi

while true; do
  alive=$(oarstat -u nflandre 2>/dev/null | awk 'NR>2 && $2 ~ /^embed-missing-/ {print $1}' | paste -sd, -)
  "$GEORESET" embed-missing-requeue --queue "$QUEUE" --alive "$alive"
  "$GEORESET" embed-missing-commit --queue "$QUEUE"
  if [ "$(pending)" -eq 0 ] && [ -z "$(find "$QUEUE/outbox" -name '*.parquet' 2>/dev/null)" ]; then
    if [ -s "$Q/controller.successor" ]; then RUN "oardel $(cat "$Q/controller.successor")" || true; fi
    echo "queue done"
    break
  fi
  submit_workers
  sleep 600
done
