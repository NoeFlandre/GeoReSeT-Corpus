#!/usr/bin/env bash
# GPU job, once, before the work: the method must reproduce the stored vectors.
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$UV" sync --project "$SRC" --frozen --no-dev --extra embed --quiet
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$UV" run --project "$SRC" --frozen --no-sync georeset embed-missing-canary --scratch "$WORK/scratch"
