#!/usr/bin/env bash
# CPU job: build the explorer Space's data from a corpus release (cells, sample, FAISS index, manifest), then
# publish it and the app in space/. Everything stays in node-local /tmp (~100 GB for the release), nothing in $HOME.
# Usage: oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=6:00 "scripts/g5k/explorer_job.sh v2.3"
set -euo pipefail
source "$(dirname "$0")/env.sh"
RELEASE="${1:-v2.3}"
df -h /tmp | tail -1
"$UV" sync --project "$SRC" --frozen --no-dev --extra explorer --quiet
"$UV" run --project "$SRC" --frozen --no-sync georeset explorer-build --release "$RELEASE" \
    --scratch "$WORK/release" --out "$WORK/out"
ls -la "$WORK/out"
"$UV" run --project "$SRC" --frozen --no-sync georeset explorer-publish --data "$WORK/out" --app "$SRC/space"
