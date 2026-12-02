#!/usr/bin/env bash
# CPU job: build the explorer Space's data from a corpus release (cells, sample, FAISS index, manifest) and
# keep it in ~/georeset-explorer/<release>/ for the upload. Needs ~100 GB of node-local /tmp for the release.
# Usage: oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=6:00 "scripts/g5k/explorer_job.sh v2.3"
set -euo pipefail
source "$(dirname "$0")/env.sh"
RELEASE="${1:-v2.3}"
df -h /tmp | tail -1
"$UV" sync --project "$SRC" --frozen --no-dev --extra explorer --quiet
"$UV" run --project "$SRC" --frozen --no-sync georeset explorer-build --release "$RELEASE" \
    --scratch "$WORK/release" --out "$WORK/out"
mkdir -p "$HOME/georeset-explorer/$RELEASE"
cp "$WORK"/out/* "$HOME/georeset-explorer/$RELEASE/"
ls -la "$HOME/georeset-explorer/$RELEASE"
