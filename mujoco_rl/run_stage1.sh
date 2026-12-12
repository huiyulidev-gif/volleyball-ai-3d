#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset LD_LIBRARY_PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.75
export JAX_DEFAULT_MATMUL_PRECISION=highest
run_dir="$HOME/mjx_runs/stage1a_v3"
mkdir -p "$run_dir"
exec > >(tee -a "$run_dir/pipeline.log") 2>&1
JAX_PLATFORMS=cpu "$HOME/mjx/bin/python" -Bu validate_model.py | tee "$run_dir/model.json"
"$HOME/mjx/bin/python" -Bu train_locomotion.py "$@"
"$HOME/mjx/bin/python" -Bu eval_locomotion.py --select
"$HOME/mjx/bin/python" -Bu eval_locomotion.py
if "$HOME/mjx/bin/python" -B -c 'import json,sys; sys.exit(not json.load(open("stage1a_v3_metrics.json"))["stage1b_gate"])'; then
  "$HOME/mjx/bin/python" -Bu train_jump.py
else
  echo "Stage 1B skipped: CPU survival and target reach did not both pass the gate."
fi
