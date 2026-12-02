#!/usr/bin/env bash
# CPU job, after the reviewed check: merge the pull request, tag v2.4, remove the queue.
set -euo pipefail
source "$(dirname "$0")/embed_missing_env.sh"
"$GEORESET" embed-missing-finalize --queue "$QUEUE"
