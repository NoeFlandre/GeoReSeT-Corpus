#!/usr/bin/env bash
# CPU job, once: plan the vectors still missing: work shards, targets, a canary, and a pull request on the dataset.
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$UV" sync --project "$SRC" --frozen --no-dev --quiet
"$UV" run --project "$SRC" --frozen --no-sync georeset embed-missing-plan --scratch "$WORK/scratch"
