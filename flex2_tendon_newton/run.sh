#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../scripts/newton_python.sh
exec "$NEWTON_PYTHON" demo.py "$@"
