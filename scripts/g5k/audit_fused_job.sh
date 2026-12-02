#!/usr/bin/env bash
# CPU job, read-only: audit the Fused dataset against the corpus (no write to the Hub).
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$UV" sync --project "$SRC" --frozen --no-dev --quiet
"$UV" run --project "$SRC" --frozen --no-sync python "$SRC/scripts/g5k/audit_fused.py"
