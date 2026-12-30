#!/usr/bin/env bash
# Roll out a checkpoint, then compare the runs with the training dataset's coverage.
# Usage: SEED=42 ./evaluate.sh <pretrained_model dir> <policy type, e.g. act> <stores/name> [rounds=50] [num_envs=5] [task=toy_blocks_collection]
# SEED is required (official protocol: 42/43/44 x 50 rounds x 5 envs). Optional env: EPISODE_S.
set -eo pipefail
cd "$(dirname "$0")"
. scripts/eval_common.sh
ckpt=$1 type=$2 store=$3 rounds=${4:-50} envs=${5:-5} task=${6:-toy_blocks_collection}
[ -f "$ckpt/config.json" ] && [ -f "$store/dataset.ttl" ] || { echo "missing $ckpt/config.json or $store/dataset.ttl" >&2; exit 1; }
mkdir -p outputs/rollout
out=$(mktemp)
trap 'rm -f "$out"' EXIT
# -u: SimulationApp.close() drops buffered output. Episode length defaults to the eval file's graded value.
( source scripts/sim_env.sh >/dev/null 2>&1
  python -u scripts/rollout.py --task="eval/${task}_eval.py" --policy_type="lerobot-$type" --policy_checkpoint_path="$ckpt" \
    --device=cuda --enable_cameras --headless --eval_rounds="$rounds" --num_envs="$envs" --seed="$SEED" \
    --save_videos ${EPISODE_S:+--episode_length_s=$EPISODE_S} ) 2>&1 | grep -E "\[Evaluation\]|Traceback|Error:|per-episode log:" | tee "$out"
# The log path comes from the rollout's own printed line, not from find -newer.
log=$(sed -n 's/.*per-episode log: //p' "$out" | tail -1)
[ -n "$log" ] || { echo "rollout wrote no log" >&2; exit 1; }
echo "log: $log"
official=false
[[ "$SEED" =~ ^(42|43|44)$ && "$rounds" == 50 && "$envs" == 5 && "$task" == toy_blocks_collection ]] && official=true
annotate_index "$log" "$store" "$official"
uv run python scripts/store.py compare --store "$store" --spec "my_specs/$task/object_pose.ttl" "my_specs/$task/image_augmentation.ttl" --rollout-log "$log"
# Held-out action error is a diagnostic, not the success metric. Skip if the reserved split is missing.
uv run python scripts/heldout_action_error.py "$ckpt" "$type" || echo "held-out check skipped"
uv run python scripts/judge_checkpoints.py
