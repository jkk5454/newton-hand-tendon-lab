#!/usr/bin/env bash
# Reproduce the surface geometry checks and full contact regressions.
set -euo pipefail
cd "$(dirname "$0")"
source ../scripts/newton_python.sh
lab_python="$NEWTON_PYTHON"
mkdir -p outputs/surface_alignment
"$lab_python" check_contact_geometry.py > outputs/surface_alignment/geometry_check.log 2>&1
bash run_contact_bowden.sh --seconds 7 --show-contact-shapes --show-contact-surface \
  --output outputs/surface_alignment --video outputs/surface_alignment/grasp_surface_ovrtx.mp4 \
  > outputs/surface_alignment/vbd_surface_ovrtx.log 2>&1
bash run.sh --solver xpbd --contact hydro --transmission bowden --bowden-compensation on \
  --seconds 7 --output outputs/surface_alignment > outputs/surface_alignment/xpbd_surface.log 2>&1
bash run.sh --solver vbd --contact hydro --transmission native --seconds 7 \
  --output outputs/surface_alignment > outputs/surface_alignment/native_surface.log 2>&1
bash run_contact_bowden.sh --closure 0 --seconds 0.1 --output outputs/surface_alignment/default_view \
  --video outputs/surface_alignment/default_view.mp4 > outputs/surface_alignment/default_view.log 2>&1
"$lab_python" validate_surface_alignment.py
