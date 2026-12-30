# Usage: SEED=43 bash outputs/diagnostics/eval_traced.sh <model dir> <policy type> <name> [rounds=50]
# Optional env: EXTRA_PYTHONPATH (e.g. $PWD/outputs/tf_fork for pi0.5), HORIZON (action horizon),
#               INSTR ("...") (language instruction override).
cd "$(cd "$(dirname "$0")/../.." && pwd)"
set -eo pipefail
. scripts/eval_common.sh
out=$(mktemp)
trap 'rm -f "$out"' EXIT
( source scripts/sim_env.sh >/dev/null 2>&1
  PYTHONPATH=$EXTRA_PYTHONPATH TRACE_DIR=outputs/diagnostics/trace_$3 python -u outputs/diagnostics/rollout_trace.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-$2 --policy_checkpoint_path=$1 --device=cuda --enable_cameras --headless --eval_rounds=${4:-50} --num_envs=5 --seed="$SEED" ${HORIZON:+--policy_action_horizon=$HORIZON} ${INSTR:+"--policy_language_instruction=$INSTR"} ) 2>&1 | grep --line-buffered -E "\[Evaluation\]|n_action_steps|Traceback|Error|per-episode log:" | tee "$out"
log=$(sed -n 's/.*per-episode log: //p' "$out" | tail -1)
annotate_index "$log" "trace_$3" "false"
