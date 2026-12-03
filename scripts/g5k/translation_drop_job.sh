#!/usr/bin/env bash
# CPU job, once per queue, before the workers: the English keys whose every translation is flagged, out of the
# English work items and targets; the English items held back in $Q/hold come back into the queue.
set -euo pipefail
source "$(dirname "$0")/embed_missing_env.sh"
H="$Q/hold"
"$GEORESET" translation-drop-keys --queue "$H"
cp "$H/dropped.parquet" "$QUEUE/dropped.parquet"
cp "$H/targets.parquet" "$QUEUE/targets.parquet"
mv "$H"/items/*.parquet "$QUEUE/items/"
echo "English items in the queue: $(ls "$QUEUE/items" | grep -c embeddings_en__)"
