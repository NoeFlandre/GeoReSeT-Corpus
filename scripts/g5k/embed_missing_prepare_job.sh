#!/usr/bin/env bash
# CPU job, once per lockfile and site: the environment (system Python), the uv binary and the model, packed on NFS.
# READY records the lockfile and model revisions; the other jobs refuse an environment that does not match.
set -euo pipefail
source "$(dirname "$0")/env.sh"
Q="${SITE_Q:-$HOME/georeset-embed}"
VENV=/tmp/georeset-venv
export UV_PYTHON_PREFERENCE=only-system UV_PROJECT_ENVIRONMENT="$VENV"
rm -rf "$VENV"
"$UV" sync --project "$SRC" --frozen --extra embed --quiet
mkdir -p "$Q/env" "$Q/bin"
cp "$UV" "$Q/bin/uv"
"$VENV/bin/georeset" embed-missing-model --dest "$Q/model"
tar -C "$VENV" -cf - . | zstd -T0 -q -f -o "$Q/env/venv.tar.zst.tmp"
mv "$Q/env/venv.tar.zst.tmp" "$Q/env/venv.tar.zst"
model=$("$VENV/bin/python" -c "from huggingface_hub import HfApi; from georeset.publish import themes; print(HfApi().model_info(themes.MODEL).sha)")
echo "$(sha256sum "$SRC/uv.lock" | cut -d' ' -f1) model $model" > "$Q/env/READY"
cat "$Q/env/READY"
