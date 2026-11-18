#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${NEWTON_PYTHON:-}" ]]; then
    "${PYTHON_BOOTSTRAP:-python3.12}" -m venv "$repo_root/.venv"
    NEWTON_PYTHON="$repo_root/.venv/bin/python"
    "$NEWTON_PYTHON" -m pip install -r "$repo_root/requirements.txt"
fi

source "$repo_root/scripts/newton_python.sh"
"$NEWTON_PYTHON" "$repo_root/shadow_hand_tendon_newton/prepare_assets.py"
"$NEWTON_PYTHON" "$repo_root/flex2_tendon_newton/prepare_assets.py"
mkdir -p "$repo_root"/{shadow_hand_tendon_newton,flex2_tendon_newton,wrist_tendon_lab}/outputs
