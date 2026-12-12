"""Batched, non-training MJX rollouts for the three residual skills."""
import argparse
import importlib
import json
import os

os.environ.pop("LD_LIBRARY_PATH", None)
os.environ.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.75",
                  JAX_DEFAULT_MATMUL_PRECISION="highest")

import jax
import jax.numpy as jp
from mujoco_playground import wrapper


def run(skill):
    module = importlib.import_module("envs." + skill + "_env")
    assert module.NUM_ENVS == 512 and jax.default_backend() == "gpu"
    task = getattr(module, skill.title() + "Env")()
    env = wrapper.wrap_for_brax_training(task, episode_length=module.EPISODE_LENGTH,
                                         action_repeat=1, full_reset=True)
    reset = jax.jit(env.reset)

    @jax.jit
    def advance(state, key):
        # Small residual noise exercises both the reference and correction paths.
        action = .08 * jax.random.normal(key, (512, 23))
        out = env.step(state, action)
        invalid = (jp.any(out.metrics["nonfinite"] > 0) |
                   ~jp.all(jp.isfinite(out.obs)) | ~jp.all(jp.isfinite(out.reward)) |
                   ~jp.all(jp.isfinite(out.data.ctrl)))
        return out, invalid, jp.sum(out.done), jp.max(jp.abs(out.data.ctrl))

    state = reset(jax.random.split(jax.random.PRNGKey(981), 512))
    batches = (100_000 + 511) // 512
    invalid = jp.array(False)
    count, peak = 0, 0.
    for key in jax.random.split(jax.random.PRNGKey(462), batches):
        state, bad, done, amplitude = advance(state, key)
        invalid = invalid | bad
        count += done
        peak = jp.maximum(peak, amplitude)
    if bool(invalid) or not float(peak) > 0:
        raise RuntimeError("Nonfinite state or no actuator output")
    print(json.dumps(dict(skill=skill, steps=512*batches, resets=int(count),
                          peak_ctrl_rad=float(peak), training=False, nonfinite=False)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("skill", choices=["jump", "receive", "serve"])
    run(parser.parse_args().skill)
