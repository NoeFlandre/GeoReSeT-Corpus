# Sourced by the embedding jobs. The site's environment is packed on NFS once (embed_missing_prepare_job.sh), with
# its uv binary and the model; each job unpacks it to a fixed node-local path, checks it against the lockfile
# (READY), and works offline: nothing is installed or downloaded per job. The Hub is written only by the controller.
set -euo pipefail
SRC="$HOME/georeset-src"
Q="${SITE_Q:-$HOME/georeset-embed}"  # a site whose home is full keeps its queue, environment and model in /tmp
VENV="/tmp/georeset-venv-${OAR_JOB_ID:-$$}"  # per job: jobs sharing a node must not unpack over each other
GEORESET="$VENV/bin/georeset"
QUEUE="$Q/queue"
trap 'rm -rf "$VENV" "/dev/shm/georeset-model-${OAR_JOB_ID:-$$}"' EXIT
lock=$(sha256sum "$SRC/uv.lock" | cut -d' ' -f1)
if ! grep -q "^$lock " "$Q/env/READY" 2>/dev/null; then
  echo "stale or missing environment for this lockfile: run scripts/g5k/embed_missing_prepare_job.sh" >&2
  exit 1
fi
rm -rf "$VENV" && mkdir -p "$VENV"
zstd -dc "$Q/env/venv.tar.zst" | tar -x -C "$VENV"
export UV_OFFLINE=1 UV_PROJECT_ENVIRONMENT="$VENV" HF_HOME="/tmp/georeset-hf-${OAR_JOB_ID:-$$}"
if [ -r "$HOME/.hf_token" ]; then export HF_TOKEN="$(cat "$HOME/.hf_token")"; fi
