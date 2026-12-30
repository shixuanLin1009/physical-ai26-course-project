cd "$(dirname "$0")/../.."
for s in 42 43 44; do SEED=$s bash outputs/diagnostics/eval_traced.sh outputs/hf_models/groot-v1v2-2ep groot groot-v1v2-s$s; done
