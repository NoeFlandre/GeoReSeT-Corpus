#!/usr/bin/env bash
# CPU job, after the reviewed check: number the vectors files train-NNNNN, merge the pull request, tag v2.4,
# remove the queue.
set -euo pipefail
source "$(dirname "$0")/embed_missing_env.sh"
"$GEORESET" embed-missing-tidy --queue "$QUEUE"
"$GEORESET" embed-missing-finalize --queue "$QUEUE"
