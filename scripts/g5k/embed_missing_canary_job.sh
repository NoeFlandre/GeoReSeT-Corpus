#!/usr/bin/env bash
# GPU job, once: the method must reproduce the stored vectors before any worker runs.
set -euo pipefail
source "$(dirname "$0")/embed_missing_env.sh"
MODEL="/dev/shm/georeset-model-${OAR_JOB_ID:-$$}"
cp -r "$HOME/georeset-embed/model" "$MODEL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$GEORESET" embed-missing-canary --queue "$QUEUE" --model "$MODEL"
