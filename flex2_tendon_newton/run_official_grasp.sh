#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
isaacsim_root="${ISAACSIM_ROOT:-/opt/isaac/IsaacSim/_build/linux-x86_64/release}"
isaaclab_python="${ISAACLAB_PYTHON:-/opt/isaac/IsaacLab/.venv/bin/python}"
isaaclab_site="$("$isaaclab_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
source "$isaacsim_root/setup_python_env.sh"
export PYTHONPATH="$isaaclab_site${PYTHONPATH:+:$PYTHONPATH}"
export ISAAC_PATH="$isaacsim_root"
export CARB_APP_PATH="$ISAAC_PATH/kit"
export EXP_PATH="$ISAAC_PATH/apps"
export OMNI_KIT_ACCEPT_EULA=YES
exec "$isaaclab_python" official_grasp.py "$@"
