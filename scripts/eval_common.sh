# Shared by evaluate.sh and outputs/diagnostics/eval_traced.sh.
# Caller must already be in the project root and have set -eo pipefail.
#
# SEED: required. The official protocol is 42/43/44 (3 seeds x 50 rounds x 5 envs,
#        task toy_blocks_collection); other seeds get a warning and are marked
#        non-official in outputs/rollout/index.json.
# Optional env: EPISODE_S (evaluate.sh), EXTRA_PYTHONPATH / HORIZON / INSTR (eval_traced.sh).
: "${SEED:?SEED is required, e.g. SEED=42 ./evaluate.sh ...}"
case "$SEED" in
42|43|44) ;;
*) echo "WARNING: seed $SEED is not part of the official protocol (42/43/44); the run will be marked non-official." ;;
esac
unset PYTHONPATH VIRTUAL_ENV

# annotate_index <rollout.jsonl> <name> <true|false>
# Records the store/eval name and whether the run counts as official in outputs/rollout/index.json
# (rollout.py already wrote the run's header there).
annotate_index() {
    python3 - "$1" "$2" "$3" <<'EOF'
import json, pathlib, sys
log, name, official = sys.argv[1], sys.argv[2], sys.argv[3]
p = pathlib.Path(log).parent / "index.json"
index = json.loads(p.read_text()) if p.is_file() else {}
entry = index.setdefault(pathlib.Path(log).name, {})
if name:
    entry["name"] = name
entry["official"] = official == "true"
p.write_text(json.dumps(index, indent=2) + "\n")
EOF
}
