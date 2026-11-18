#!/usr/bin/env bash
# Source from the launchers to use the same interpreter for all three demos.
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export NEWTON_PYTHON="${NEWTON_PYTHON:-$repo_root/.venv/bin/python}"
if [[ ! -x "$NEWTON_PYTHON" ]]; then
    printf '%s\n' 'Run scripts/setup.sh or set NEWTON_PYTHON to the path of the Newton interpreter.' >&2
    exit 1
fi
