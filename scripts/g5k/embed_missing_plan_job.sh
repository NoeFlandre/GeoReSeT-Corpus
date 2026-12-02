#!/usr/bin/env bash
# CPU job, once per site: plan the missing vectors into the site's queue and open the pull request.
set -euo pipefail
source "$(dirname "$0")/embed_missing_env.sh"
"$GEORESET" embed-missing-plan --queue "$QUEUE"
