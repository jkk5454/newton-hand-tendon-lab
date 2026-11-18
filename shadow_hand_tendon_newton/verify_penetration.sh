#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../scripts/newton_python.sh
lab_python="$NEWTON_PYTHON"
mkdir -p outputs/penetration_fix
"$lab_python" audit_previous_penetration.py > outputs/penetration_fix/previous_audit.log 2>&1
bash run_contact_bowden.sh --seconds 7 --show-contact-shapes --output outputs/penetration_fix \
  --video outputs/penetration_fix/grasp_backed_ovrtx.mp4 > outputs/penetration_fix/vbd_ovrtx.log 2>&1
bash run.sh --solver xpbd --contact hydro --transmission bowden --bowden-compensation on \
  --seconds 7 --output outputs/penetration_fix > outputs/penetration_fix/xpbd.log 2>&1
bash run.sh --solver vbd --contact hydro --transmission native --seconds 7 \
  --output outputs/penetration_fix > outputs/penetration_fix/native.log 2>&1
"$lab_python" validate_penetration.py
"$lab_python" plot_penetration.py
