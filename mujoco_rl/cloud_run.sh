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
"${HOME}/mjx/bin/python" mujoco_rl/run_all_skills_cloud.py --num-envs "${1:-4096}" "${@:2}"