#!/usr/bin/env bash
# CPU job: one part of the explorer's per-source and per-language PCA colours, into the part's folder of the
# release. Parts run in parallel, on the same or other sites; ``explorer_job.sh`` builds the rest.
# Usage: oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=3:00 "scripts/g5k/explorer_scoped_job.sh v2.3 0 3"
set -euo pipefail
source "$(dirname "$0")/env.sh"
RELEASE="${1:-v2.3}"
PART="${2:?part, from 0}"
PARTS="${3:?number of parts}"
df -h /tmp | tail -1
"$UV" sync --project "$SRC" --frozen --no-dev --extra explorer --quiet
"$UV" run --project "$SRC" --frozen --no-sync georeset explorer-scoped --release "$RELEASE" \
    --part "$PART" --parts "$PARTS" --scratch "$WORK/release" --out "$WORK/parts"
mkdir -p "$HOME/georeset-explorer/$RELEASE/parts"
cp "$WORK"/parts/* "$HOME/georeset-explorer/$RELEASE/parts/"
ls -la "$HOME/georeset-explorer/$RELEASE/parts"
