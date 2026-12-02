#!/usr/bin/env bash
# CPU job: the full check (format, lint, types, tests at 100% coverage) from the site's environment, offline.
set -euo pipefail
source "$(dirname "$0")/embed_missing_env.sh"
export PATH="$HOME/georeset-embed/bin:$PATH"
cd "$SRC"
uv run ruff format .
make check
