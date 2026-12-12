"""Compare the native and MJX solvers from the same home keyframe."""
import json
import os

os.environ.pop("LD_LIBRARY_PATH", None)
os.environ.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.75",
                  JAX_DEFAULT_MATMUL_PRECISION="highest")

import jax
import mujoco
import numpy as np
from mujoco import mjx

from envs.locomotion_env import LocomotionEnv


def main():
    env = LocomotionEnv()
    native = env.task.home
    cpu = []
    for _ in range(300):
        mujoco.mj_step(env.mj_model, native)
        cpu.append(native.qpos.copy())

    @jax.jit
    def rollout(data):
        def step(frame, _):
            frame = mjx.step(env.mjx_model, frame)
            return frame, frame.qpos
        return jax.lax.scan(step, data, None, length=300)[1]

    cpu, warp = np.asarray(cpu), np.asarray(rollout(env.template))
    if not np.isfinite(warp).all():
        raise RuntimeError("Nonfinite state in static Warp trial")
    metric = {"samples": len(warp), "root_max_abs_m": float(np.max(np.abs(cpu[:, :3] - warp[:, :3]))),
              "joint_max_abs_rad": float(np.max(np.abs(cpu[:, 7:] - warp[:, 7:]))),
              "cpu_final_height_m": float(cpu[-1, 2]), "warp_final_height_m": float(warp[-1, 2])}
    print(json.dumps(metric))
    if metric["root_max_abs_m"] > .01 or metric["joint_max_abs_rad"] > .04:
        raise RuntimeError("Static CPU/Warp parity outside 1 cm / .04 rad tolerance")


if __name__ == "__main__":
    main()
