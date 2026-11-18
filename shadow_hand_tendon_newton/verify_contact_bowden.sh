#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../scripts/newton_python.sh
lab_python="$NEWTON_PYTHON"
mkdir -p outputs/hydro_bowden
"$lab_python" check_physics.py
for solver in xpbd vbd; do
  bash run.sh --solver "$solver" --contact hydro --transmission bowden \
    --bowden-compensation on --seconds 7 --output outputs/hydro_bowden \
    > "outputs/hydro_bowden/${solver}_combined.log" 2>&1
done
bash run.sh --solver vbd --contact hydro --seconds 7 --output outputs/hydro_bowden \
  > outputs/hydro_bowden/native_hydro.log 2>&1
bash run_contact_bowden.sh --seconds 7 --show-contact-surface \
  --video outputs/hydro_bowden/grasp_ovrtx.mp4 > outputs/hydro_bowden/grasp_ovrtx.log 2>&1
"$lab_python" validate_contact_bowden.py
