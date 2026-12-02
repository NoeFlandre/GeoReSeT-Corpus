#!/usr/bin/env bash
# CPU job, once every item is committed: the pull request's new vectors against the targets. Merges nothing.
set -euo pipefail
source "$(dirname "$0")/embed_missing_env.sh"
"$GEORESET" embed-missing-check --queue "$QUEUE"
