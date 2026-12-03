#!/usr/bin/env bash
# Run on a Grid'5000 abaca frontend: stage what a site needs to embed the queue of ORIGIN (default nancy).
# The queue, packed environment, model and uv binary are copied into node-local /tmp, not the home (homes are
# nearly full). The code is a clone of BRANCH. Checks READY against the lockfile. Writes nothing to the Hub.
#   ssh grenoble 'bash -s' < scripts/g5k/site_setup.sh
set -euo pipefail
ORIGIN="${ORIGIN:-nancy.grid5000.fr}"
BRANCH="${BRANCH:-pca-by-text-key}"
REPO_URL="${REPO_URL:-https://github.com/NoeFlandre/GeoReSeT-Corpus.git}"
SITE_TMP="/tmp/georeset-site"
SRC="$HOME/georeset-src"
mkdir -p "$SITE_TMP"
if [ -d "$SRC/.git" ]; then
  git -C "$SRC" fetch -q origin "$BRANCH"
  git -C "$SRC" checkout -q "$BRANCH"
  git -C "$SRC" reset -q --hard "origin/$BRANCH"
else
  git clone -q --branch "$BRANCH" "$REPO_URL" "$SRC"
fi
for part in env model bin queue hold; do
  rsync -a --delete "$ORIGIN:georeset-embed/$part/" "$SITE_TMP/$part/"
done
lock=$(sha256sum "$SRC/uv.lock" | cut -d' ' -f1)
if grep -q "^$lock " "$SITE_TMP/env/READY"; then
  echo "READY matches $SRC/uv.lock"
else
  echo "stale environment: uv.lock differs from $SITE_TMP/env/READY; run embed_missing_prepare_job.sh on ORIGIN" >&2
  exit 1
fi
echo "site ready: $(hostname -s), queue items $(ls "$SITE_TMP/queue/items" | wc -l)"
