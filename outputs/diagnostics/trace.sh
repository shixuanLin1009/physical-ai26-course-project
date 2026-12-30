cd "$(dirname "$0")/../.."
unset PYTHONPATH VIRTUAL_ENV
source scripts/sim_env.sh >/dev/null 2>&1
S=outputs/diagnostics/h_sweep
for h in 100 30; do
TRACE_DIR=$S/trace_h$h python -u outputs/diagnostics/rollout_trace.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --policy_checkpoint_path=outputs/train/act_toyblocks/checkpoints/last/pretrained_model --policy_action_horizon=$h --device=cuda --enable_cameras --headless --eval_rounds=20 --num_envs=5 --seed=42 2>&1 | grep -E "\[Evaluation\]|Traceback|Error|log:"
done
