#!/usr/bin/env bash
# CPU job: the committer of one site's queue, without placing workers: requeues the claims of dead jobs, commits the
# finished vectors to the pull request, and stops when no item is left.
set -euo pipefail
source "$(dirname "$0")/embed_missing_env.sh"
while true; do
  alive=$(oarstat -u 2>/dev/null | awk 'NR>2 && $2 ~ /^embed-missing-/ {print $1}' | paste -sd, - || true)
  "$GEORESET" embed-missing-requeue --queue "$QUEUE" --alive "$alive"
  "$GEORESET" embed-missing-commit --queue "$QUEUE"
  if [ "$(find "$QUEUE/items" "$QUEUE/claims" "$QUEUE/outbox" -name "*.parquet" 2>/dev/null | wc -l)" -eq 0 ]; then
    echo "queue done"
    break
  fi
  sleep 300
done
