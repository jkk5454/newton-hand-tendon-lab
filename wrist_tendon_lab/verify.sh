#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
lab="$PWD"
root="$(dirname "$lab")"
source "$root/scripts/newton_python.sh"
mkdir -p "$lab/outputs"

cd "$root/shadow_hand_tendon_newton"
for solver in xpbd vbd; do
  bash run.sh --solver "$solver" --no-self-collision --wrist-routing pinhole --wrist-sweep --seconds 4 --output "$lab/outputs/shadow"
  bash run.sh --solver "$solver" --no-self-collision --wrist-routing pinhole --wrist-sweep --disable-tendons --seconds 4 --output "$lab/outputs/shadow"
  bash run.sh --solver "$solver" --no-self-collision --wrist-routing pinhole --seconds 7 --substeps 16 --output "$lab/outputs/shadow"
done

cd "$root/flex2_tendon_newton"
for solver in xpbd vbd; do
  bash run.sh --solver "$solver" --no-self-collision --drive native --wrist-sweep --seconds 4 --tag "flex2_wrist_${solver}"
  bash run.sh --solver "$solver" --no-self-collision --drive none --wrist-sweep --seconds 4 --tag "flex2_wrist_${solver}_off"
done
bash run.sh --solver xpbd --no-self-collision --drive native --seconds 8 --substeps 16 --tag flex2_wrist_cycle
bash run.sh --solver vbd --no-self-collision --drive native --seconds 8 --substeps 16 --tag flex2_wrist_cycle_vbd

"$NEWTON_PYTHON" "$lab/validate.py"
"$NEWTON_PYTHON" "$lab/plot.py"
