#!/usr/bin/env bash
# CPU job, once every shard is done: the pull request's new vectors against the targets. Nothing is merged here.
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$UV" sync --project "$SRC" --frozen --no-dev --quiet
"$UV" run --project "$SRC" --frozen --no-sync georeset embed-missing-check --scratch "$WORK/scratch"
