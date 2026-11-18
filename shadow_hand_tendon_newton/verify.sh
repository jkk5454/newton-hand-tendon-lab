#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../scripts/newton_python.sh
mkdir -p outputs
for solver in xpbd vbd; do
  bash run.sh --solver "$solver" --seconds 14 > "outputs/$solver.log" 2>&1
  bash run.sh --solver "$solver" --seconds 7 --disable-tendons > "outputs/${solver}_no_tendons.log" 2>&1
done
"$NEWTON_PYTHON" validate.py
