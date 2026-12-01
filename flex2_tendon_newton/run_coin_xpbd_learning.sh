#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/scripts/newton_python.sh"
cd "$root"
archive="$root/flex2_tendon_newton/references/coin_xpbd"
old_archive="/home/horde/Project/newton-hand-tendon-lab/flex2_tendon_newton/outputs/coin_validation/winch_cycle/native_solver_training_70835126"
checkpoint="$archive/native_continuous_dorsal_materials_ppo/policy_0041.pt"
export PYTHONPATH="$root/flex2_tendon_newton:$root/shadow_hand_tendon_newton:$root/wrist_tendon_lab${PYTHONPATH:+:$PYTHONPATH}"

if [[ $# -lt 2 ]]; then
    printf 'Usage: %s {train|evaluate} OUTPUT [PPO options]\n' "$0" >&2
    exit 2
fi
mode="$1"
output="$2"
shift 2
case "$mode" in
    train)
        defaults=(--branch-from "$checkpoint" --seed 81042673 --updates 42)
        ;;
    evaluate)
        defaults=(--weights "$checkpoint" --seed 355094560 --gravity 9.81
                  --horizon 6000 --eval-loops 12 --frozen-actions mean)
        ;;
    *)
        printf 'Unsupported mode: %s\n' "$mode" >&2
        exit 2
        ;;
esac
exec "$NEWTON_PYTHON" flex2_tendon_newton/coin_winch_native_ppo.py "$mode" \
    --checkpoint-reference-roots "$old_archive" "$archive" \
    --opening "$archive/two_beat_ppo_41967513/nominal_0002" \
    --loop "$archive/whole_new_returns_ppo_72506194/nominal_record_0048" \
    --worlds 16 --physical-span .05 --receiver-face-reward --output "$output" \
    "${defaults[@]}" "$@"
