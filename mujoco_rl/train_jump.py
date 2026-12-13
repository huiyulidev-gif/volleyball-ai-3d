"""Train Stage 1B jump & landing policy with Brax PPO and MJX Warp."""
import argparse
import os
import shutil
import time
from functools import partial
from pathlib import Path

os.environ.pop("LD_LIBRARY_PATH", None)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

import jax
from brax.io import model as brax_model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks, train
from amp.amp_discriminator import AMP

from envs.jump_env import EPISODE_LENGTH, JumpEnv, NUM_ENVS, OBS_SIZE

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "stage1b_jump.pkl"


def build_networks(obs_size, act_size, preprocess_observations_fn):
    return networks.make_ppo_networks(
        obs_size, act_size,
        preprocess_observations_fn=preprocess_observations_fn,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(512, 256, 128),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", type=str, default="stage1b_jump")
    parser.add_argument("--steps", type=int, default=30_000_000)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--jump-weight", type=float, default=6.0)
    parser.add_argument("--fall-penalty", type=float, default=50.0)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    args = parser.parse_args()

    if jax.default_backend() != "gpu":
        raise RuntimeError("Stage 1B requires CUDA GPU")

    run_dir = (ROOT / "runs" if args.run_name in ("1b_jump_v2","1b_amp_jump_test") else Path.home() / "mjx_runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    env = JumpEnv(jump_weight=args.jump_weight, fall_penalty=args.fall_penalty)
    eval_env = JumpEnv(jump_weight=args.jump_weight, fall_penalty=args.fall_penalty)
    restore = brax_model.load_params(str(args.init_checkpoint)) if args.init_checkpoint and args.init_checkpoint.exists() else None

    best_reward = -1e9
    best_path = run_dir / "best.pkl"
    pending = None

    def params_fn(step, _, params):
        nonlocal pending
        pending = params

    def progress(step, metrics):
        nonlocal best_reward
        rew = float(metrics.get("eval/episode_reward", 0.0))
        sps = float(metrics.get("training/sps", 0.0))
        if pending is not None and int(step) > 0:
            ckpt = run_dir / f"step_{int(step):09d}.pkl"
            brax_model.save_params(str(ckpt), pending)
            if rew >= best_reward:
                best_reward = rew
                shutil.copyfile(ckpt, best_path)
        print(f"[PROGRESS] step={int(step)} total={args.steps} sps={sps:.1f} reward={rew:.2f}", flush=True)

    train.train(
        environment=env, eval_env=eval_env,
        num_timesteps=args.steps, num_envs=args.num_envs, num_eval_envs=64,
        episode_length=EPISODE_LENGTH, action_repeat=1, num_evals=6,
        wrap_env_fn=partial(AMP, skill="jump"),
        learning_rate=1.2e-4, entropy_cost=0.0015, discounting=0.99, gae_lambda=0.95,
        reward_scaling=0.3, clipping_epsilon=0.20,
        unroll_length=20, batch_size=64, num_minibatches=32, num_updates_per_batch=4,
        normalize_observations=True, normalize_observations_std_eps=0.03, max_grad_norm=1.0,
        deterministic_eval=True, network_factory=build_networks, seed=101,
        progress_fn=progress, policy_params_fn=params_fn, restore_params=restore,
    )
    if best_path.exists() and args.run_name not in ("1b_jump_v2","1b_amp_jump_test"):
        tmp = CHECKPOINT.with_suffix(".tmp")
        shutil.copyfile(best_path, tmp)
        tmp.replace(CHECKPOINT)
        print(f"Published {CHECKPOINT}", flush=True)


if __name__ == "__main__":
    main()
