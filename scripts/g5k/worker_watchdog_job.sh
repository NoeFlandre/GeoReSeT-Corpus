#!/usr/bin/env bash
# CPU job on abaca: keeps embedding workers running on Nancy's free abaca GPU clusters until the queue is empty.
# Every 5 minutes: counts the live workers (oarstat runs on the Nancy frontend over ssh), submits up to TARGET
# more over the clusters in CLUSTERS, and exits when no item is left. Workers that die return their items to the
# queue through the committer's requeue.
set -uo pipefail
Q="$HOME/georeset-embed"
QUEUE="$Q/queue"
TARGET="${TARGET:-40}"
CLUSTERS=(${CLUSTERS:-granite gres gruss graffiti grue})  # grele failed every job with "no kernel image"
NANCY="nancy.grid5000.fr"
round=0
while true; do
  round=$((round + 1))
  left=$(find "$QUEUE/items" "$QUEUE/claims" -name "*.parquet" 2>/dev/null | wc -l)
  if [ "$left" -eq 0 ]; then
    echo "round $round: queue empty, watchdog done"
    break
  fi
  # Live jobs of this queue on Nancy: the committer, this watchdog, and the workers (names are cut by oarstat).
  live=$(ssh -o BatchMode=yes "$NANCY" "oarstat -u" 2>/dev/null | awk 'NR>2 && $2 ~ /^embed-missing-/ && $6 == "R" {n++} END {print n+0}')
  live=${live:-0}
  workers=$(( live > 2 ? live - 2 : 0 ))
  need=$(( TARGET - workers ))
  if [ "$need" -gt "$left" ]; then need=$left; fi
  echo "round $round: left $left, live workers $workers, submitting $need"
  i=0
  while [ "$need" -gt 0 ] && [ "$i" -lt 200 ]; do
    c=${CLUSTERS[$(( i % ${#CLUSTERS[@]} ))]}
    if ssh -o BatchMode=yes "$NANCY" "oarsub -q abaca -p \"cluster='$c'\" -l gpu=1,walltime=1:00:00 -n embed-missing-worker-$c -O $Q/logs/%jobid%.out -E $Q/logs/%jobid%.err \"env MINUTES=40 bash $HOME/georeset-src/scripts/g5k/embed_missing_worker_job.sh\"" >/dev/null 2>&1; then
      need=$((need - 1))
    else
      echo "submit failed on $c"
    fi
    i=$((i + 1))
  done
  sleep 300
done
