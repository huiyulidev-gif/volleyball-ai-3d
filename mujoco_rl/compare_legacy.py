"""Paired Stage 1 policy evaluation using the original model and command seeds."""
import json
import os
from pathlib import Path

os.environ.pop("LD_LIBRARY_PATH", None)
os.environ.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.75",
                  JAX_DEFAULT_MATMUL_PRECISION="highest")

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from brax.io import model
from brax.training.agents.ppo import networks

from envs.stage1_legacy import LocomotionEnv, EPISODE_LENGTH, DT

ROOT = Path(__file__).resolve().parent
RUN = Path.home() / "mjx_runs/stage1a_locomotion"


def main():
    env = LocomotionEnv()
    net = networks.make_ppo_networks(91, 23, policy_hidden_layer_sizes=(128, 128),
                                    value_hidden_layer_sizes=(128, 128), distribution_type="normal", noise_std_type="log")
    policy = networks.make_inference_fn(net)(model.load_params(str(ROOT / "checkpoints/stage1_locomotion.pkl")), deterministic=True)
    keys = jax.vmap(jax.random.key)(jnp.arange(20261211, 20261231))

    @jax.jit
    def rollout(keys):
        state = jax.vmap(env.reset)(keys)
        def loop(carry, _):
            state, alive, counts = carry
            actions, _ = jax.vmap(policy)(state.obs, keys)
            next_state = jax.vmap(env.step)(state, actions)
            return (next_state, alive & ~next_state.done.astype(bool), counts + alive), None
        return jax.lax.scan(loop, (state, jnp.ones(20, bool), jnp.zeros(20, int)), None, length=EPISODE_LENGTH)[0][1:]

    alive, counts = map(np.asarray, rollout(keys))
    with jax.default_device(jax.devices("cpu")[0]):
        command, observe, controls, transition, infer = map(jax.jit, (env.task.command, env.task.observation,
                                                                    env.task.controls, env.task.transition, policy))
        data = mujoco.MjData(env.mj_model)
        def arrays():
            return tuple(np.asarray(x).copy() for x in env.arrays(data))
        cpu = []
        cpu_finished = []
        for index in range(20):
            key = jax.random.key(20261211 + index)
            mujoco.mj_resetDataKeyframe(env.mj_model, data, 0)
            mujoco.mj_forward(env.mj_model, data)
            cmd = command(key, data.qpos)
            for tick in range(EPISODE_LENGTH):
                before = arrays()
                action, _ = infer(observe(before, cmd), key)
                data.ctrl[:] = controls(before, cmd, action)
                mujoco.mj_step(env.mj_model, data, nstep=4)
                cmd, _, done, _ = transition(before, arrays(), cmd, action)
                if bool(done):
                    break
            cpu.append((tick + 1) * DT)
            cpu_finished.append(not bool(done))
    result = {"mjx_seconds": float(np.mean(counts) * DT), "cpu_seconds": float(np.mean(cpu)),
              "mjx_survival": float(alive.mean()), "cpu_survival": float(np.mean(cpu_finished)),
              "mjx_trials": (counts * DT).tolist(), "cpu_trials": cpu}
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "legacy_parity.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
