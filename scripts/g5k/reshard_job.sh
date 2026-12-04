#!/usr/bin/env bash
# CPU job: rewrite one folder of the dataset as train-NNNNN-of-MMMMM files of about TARGET_MB (default 300),
# in one commit. FOLDER names it (embeddings, embeddings_en, unlabelled, labels/<round>/raw). The node needs
# about twice the folder's size free in /tmp.
set -euo pipefail
source "$(dirname "$0")/env.sh"
: "${FOLDER:?set FOLDER to the dataset folder to reshard}"
df -h /tmp | tail -1
"$UV" sync --project "$SRC" --frozen --no-dev --quiet
"$UV" run --project "$SRC" --frozen --no-sync georeset reshard --folder "$FOLDER" --target-mb "${TARGET_MB:-300}" \
  --work "$WORK/reshard"
