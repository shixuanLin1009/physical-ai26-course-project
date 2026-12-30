# Usage: bash outputs/diagnostics/official_seeds.sh <model dir> <policy type> <name> [seeds...]
# Official protocol for one checkpoint: evaluate.sh on each seed, then label the runs with <name>.
cd "$(dirname "$0")/../.." && set -o pipefail
model=$1 type=$2 name=$3; shift 3
for s in ${@:-42 43 44}; do
  echo "=== $name seed $s start $(date '+%F %T')"
  SEED=$s ./evaluate.sh "$model" "$type" stores/toyblocks-v1/toyblocks-v1 | tee "/tmp/$name-s$s.out" || echo "FAILED seed $s"
  log=$(sed -n 's/^log: //p' "/tmp/$name-s$s.out" | tail -1)
  [ -n "$log" ] && (export SEED=$s; . scripts/eval_common.sh; annotate_index "$log" "$name-s$s" true)
  echo "=== $name seed $s end $(date '+%F %T') $log"
done
echo "=== $name ALL DONE"
