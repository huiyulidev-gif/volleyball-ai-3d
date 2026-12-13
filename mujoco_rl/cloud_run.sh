#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi

if [ ! -x "${HOME}/mjx/bin/python" ]; then
  uv venv --python 3.12 "${HOME}/mjx"
fi

uv pip install --python "${HOME}/mjx/bin/python" \
  "jax[cuda12]==0.9.2" \
  "flax==0.12.6" \
  "mujoco==3.16.0" \
  "mujoco-mjx==3.16.0" \
  "brax==0.14.2" \
  "playground==0.2.0" \
  "warp-lang==1.20.0" \
  "mediapy"

export JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
export XLA_PYTHON_CLIENT_PREALLOCATE=false

cd "${REPO_ROOT}"
# Round two defaults to 1a,2a,2c,2e,2f,2g,2h. Also accept --skills without a count.
num_envs=4096
if [[ ${1:-} =~ ^[0-9]+$ ]]; then
  num_envs=$1
  shift
fi
"${HOME}/mjx/bin/python" mujoco_rl/run_all_skills_cloud.py --num-envs "$num_envs" "$@"