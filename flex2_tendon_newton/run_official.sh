#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
demo_root="$PWD/vendor/Demo-V1.1.0/Xynova_Hand_Flex2_Demo-V1.1.0"
engine="${1:-mujoco}"
if [ "$#" -gt 0 ]; then shift; fi
case "$engine" in
  mujoco)
    exec "${MUJOCO_PYTHON:-/usr/bin/python3}" "$demo_root/demo/mujoco/control_hand.py" "$@" ;;
  isaacsim)
    export OMNI_KIT_ACCEPT_EULA=YES
    isaacsim_root="${ISAACSIM_ROOT:-/opt/isaac/IsaacSim/_build/linux-x86_64/release}"
    exec "$isaacsim_root/python.sh" \
      "$demo_root/demo/isaacsim/control_demo/control_hand.py" "$@" ;;
  grasp)
    exec bash run_official_grasp.sh "$@" ;;
  *) echo 'Usage: bash run_official.sh mujoco|isaacsim|grasp [arguments]' >&2; exit 2 ;;
esac
