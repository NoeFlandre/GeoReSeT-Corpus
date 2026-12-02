#!/usr/bin/env bash
# GPU job (placed by the controller): claim queued items and embed them for about 40 minutes of a one-hour job.
set -euo pipefail
source "$(dirname "$0")/embed_missing_env.sh"
MODEL="/dev/shm/georeset-model-${OAR_JOB_ID:-$$}"
cp -r "$HOME/georeset-embed/model" "$MODEL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$GEORESET" embed-missing-work --queue "$QUEUE" --model "$MODEL" --job "$OAR_JOB_ID" --minutes "${MINUTES:-40}"
