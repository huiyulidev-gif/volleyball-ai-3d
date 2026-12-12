"""Replay the nine recorded Stage 1A failures and measure missing telemetry."""
import json
import os
from pathlib import Path

os.environ.pop("LD_LIBRARY_PATH", None)
os.environ.update(JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.75", JAX_DEFAULT_MATMUL_PRECISION="highest")

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks

from envs.stage1a_legacy import COMMAND_LENGTH, DT, EPISODE_LENGTH, LocomotionTask, OBS_SIZE

ROOT = Path(__file__).resolve().parent


def main():
    original = json.loads((ROOT / "stage1a_metrics.json").read_text(encoding="utf-8"))["cpu"]["trial_seconds"]
    failures = [i for i, duration in enumerate(original) if duration < EPISODE_LENGTH * DT]
    task = LocomotionTask()
    mj = task.model
    data = mujoco.MjData(mj)
    net = networks.make_ppo_networks(OBS_SIZE, 23, policy_hidden_layer_sizes=(256, 256, 128),
                                    value_hidden_layer_sizes=(512, 256, 128), distribution_type="normal",
                                    noise_std_type="log", preprocess_observations_fn=running_statistics.normalize)
    actor = networks.make_inference_fn(net)(model.load_params(str(ROOT / "checkpoints/stage1a_v1.pkl")), deterministic=True)
    observe, init, transition, controls, actor = map(jax.jit, (task.observation, task.reset_info, task.transition,
                                                                task.controls, actor))
    prefixes = ("hip", "knee", "ankle")
    columns = {name: [int(i) for i in range(mj.nu) if "_" + name in mj.actuator(i).name] for name in prefixes}
    limit = mj.actuator_forcerange[:, 1]
    results = []

    def arrays():
        return tuple(np.array(item, copy=True) for item in task.arrays(data))

    for index in failures:
        key = jax.random.key(20261211 + index)
        mujoco.mj_resetDataKeyframe(mj, data, 0)
        mujoco.mj_forward(mj, data)
        info = init(key)
        velocity_samples, force_samples = [], []
        state = arrays()
        last_switch = 0.
        for tick in range(EPISODE_LENGTH):
            action, _ = actor(observe(state, info), key)
            action = jp.clip(action, -1., 1.)
            data.ctrl[:] = controls(action)
            for _ in range(4):
                mujoco.mj_step(mj, data)
                force_samples.append(np.abs(data.actuator_force) >= .99 * limit)
            next_state = arrays()
            velocity_samples.append((np.asarray(data.xmat[task.pelvis]).reshape(3, 3).T @ data.qvel[:3])[0])
            after, _, done, _ = transition(state, next_state, info, action)
            if bool(done):
                break
            if int(after["step"]) % COMMAND_LENGTH == 0:
                last_switch = data.time
            info, state = after, next_state
        stats = {"episode": index + 1, "expected_s": original[index], "fall_s": round(data.time, 4),
                 "since_switch_s": round(data.time - last_switch, 4), "switch_occurred": last_switch > 0.,
                 "within_0_5s_after_switch": last_switch > 0 and data.time - last_switch <= .5,
                 "mean_local_vx_m_s": float(np.mean(velocity_samples)),
                 "saturated": {name: float(np.asarray(force_samples)[:, indices].mean())
                               for name, indices in columns.items()}}
        if abs(original[index] - data.time) > .021:
            raise RuntimeError(f"Legacy replay diverged: {stats}")
        results.append(stats)
        print(json.dumps(stats), flush=True)
    (ROOT / "stage1a_v2_diagnosis.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
