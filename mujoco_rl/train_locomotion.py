"""Train the Stage 1A command-following policy with Brax PPO and MJX Warp."""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

os.environ.pop("LD_LIBRARY_PATH", None)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

import jax
import jax.numpy as jp
from brax.training import distribution
from brax.training.acme import running_statistics
from brax.io import model as brax_model
from brax.training.agents.ppo import networks, train
from amp.amp_discriminator import AMP

from envs.locomotion_env import EPISODE_LENGTH, LocomotionEnv, NUM_ENVS, OBS_SIZE

ROOT = Path(__file__).resolve().parent
RUN = Path.home() / "mjx_runs" / "stage1a_v3"
CHECKPOINT = ROOT / "checkpoints" / "stage1a_locomotion.pkl"
NETWORK = dict(policy_hidden_layer_sizes=(256, 256, 128), value_hidden_layer_sizes=(512, 256, 128),
               distribution_type="normal", noise_std_type="log", init_noise_std=.34,
               mean_kernel_init_fn=jax.nn.initializers.uniform, mean_kernel_init_kwargs={"scale": .025})


class BoundedExploration(distribution.NormalDistribution):
    """Keep entropy-driven changes from saturating the residual PD targets."""

    def create_dist(self, parameters):
        mean, scale = parameters
        scale = .07 + .14 * jp.tanh(jp.maximum(scale - .07, 0.) / .14)
        return super().create_dist((mean, scale))


def build_networks(observation_size, action_size, **kwargs):
    base = networks.make_ppo_networks(observation_size, action_size, **NETWORK, **kwargs)
    return networks.PPONetworks(base.policy_network, base.value_network, BoundedExploration(action_size))


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def publish(path, params):
    temp = path.with_suffix(".tmp")
    brax_model.save_params(str(temp), params)
    temp.replace(path)


def fresh_start():
    base = build_networks(OBS_SIZE, 23, preprocess_observations_fn=running_statistics.normalize)
    pk, vk = jax.random.split(jax.random.key(1995))
    stats = running_statistics.init_state(jp.zeros(OBS_SIZE))
    return stats, base.policy_network.init(pk), base.value_network.init(vk)


def warm_start():
    stats, actor, value = brax_model.load_params(str(ROOT / "checkpoints" / "stage1a_v1.pkl"))
    count = jp.asarray(stats.count.lo, dtype=stats.mean.dtype)
    stats = stats.replace(mean=jp.pad(stats.mean, (0, 2)), std=jp.pad(stats.std, (0, 2), constant_values=.7071),
                          summed_variance=jp.pad(stats.summed_variance, (0, 2), constant_values=.5 * count))
    for layer in (actor["params"]["MLP_0"]["hidden_0"], value["params"]["hidden_0"]):
        layer["kernel"] = jp.pad(layer["kernel"], ((0, 2), (0, 0)))
    return stats, actor, value


def cpu_measure(checkpoint, navigate=False):
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    result = subprocess.run([sys.executable, "-Bu", str(ROOT / "eval_locomotion.py"), "--probe-nav" if navigate else "--probe-cpu",
                             "--checkpoint", str(checkpoint)], env=env, capture_output=True, text=True, timeout=100)
    if result.returncode:
        raise RuntimeError(f"CPU checkpoint evaluation failed:\n{result.stdout}\n{result.stderr}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def cpu_rank(row):
    cpu = row["cpu"]
    errors = cpu["errors"]
    complete = cpu["survival"] >= .9 and cpu["seconds"] >= 11.
    track = errors[0] <= .35 and errors[1] <= .25
    return (cpu.get("mean_dist_m", 0.) >= 3., complete and track, complete, cpu["survival"], cpu["seconds"], -sum(errors))


class EarlyPass(Exception):
    pass


def run_stage(env, phase, target, resume, initial=None, recover_legacy=False, num_envs=512):
    folder = RUN / phase
    folder.mkdir(parents=True, exist_ok=True)
    logfile = folder / "progress.jsonl"
    summary_path = folder / "summary.json"
    if resume and summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if summary["passed"] and summary["requested_steps"] == target and (folder / "best.pkl").exists():
            return folder / "best.pkl"

    offset = 0
    history = []
    restore = initial
    if resume and logfile.exists():
        history = [json.loads(line) for line in logfile.read_text().splitlines() if line]
        if history and history[-1]["step"] > 0 and (folder / history[-1]["checkpoint"]).exists():
            offset = history[-1]["step"]
            candidate = max((item for item in history if "checkpoint" in item),
                            key=(cpu_rank if phase == "full" else lambda item: -item["cpu"]["errors"][0]))
            restore = brax_model.load_params(str(folder / candidate["checkpoint"]))
            print(f"Resume {phase} budget {offset:,} from scored weights at {candidate['step']:,}", flush=True)
        else:
            history = []
    if recover_legacy:
        restore = warm_start()
        print(f"Recover {phase} at budget {offset:,} with v1 weights padded for gait observations", flush=True)
    if not history:
        logfile.write_text("")
    started = time.monotonic()
    pending = None

    def parameters(step, _, params):
        nonlocal pending
        pending = params

    def progress(step, metrics):
        if step == 0 and offset:
            return
        scalars = {key: float(value) for key, value in metrics.items() if getattr(value, "ndim", 0) == 0}
        if not all(map(math.isfinite, scalars.values())) or scalars.get("eval/episode_nonfinite", 0) > 0:
            raise RuntimeError(f"Nonfinite state or metric at {phase} step {step}: {scalars}")
        absolute = int(step) + offset
        row = dict(scalars, step=absolute, seconds=time.monotonic() - started)
        if pending is not None and absolute:
            row["checkpoint"] = f"step_{absolute:09d}.pkl"
            publish(folder / row["checkpoint"], pending)
            row["cpu"] = cpu_measure(folder / row["checkpoint"])
        elif not absolute:
            if restore is None:
                raise RuntimeError("Both stages require a replayable starting policy")
            baseline = folder / "initial.pkl"
            publish(baseline, restore)
            row["cpu"] = cpu_measure(baseline)
        cpu = row["cpu"]
        early = False
        if phase == "full" and RUN.name not in ("1a_walk_natural", "1a_amp_footwork_test") and not RUN.name.startswith("1a_residual_walk") and cpu["mean_dist_m"] >= 3. and step and (cpu["survival"] >= .95 and cpu["seconds"] >= 11.5
                                           and cpu["errors"][0] <= .30 and cpu["errors"][1] <= .20):
            row["navigation"] = cpu_measure(folder / row["checkpoint"], navigate=True)
            early = row["navigation"]["reach_rate"] >= .85
            row["early_pass"] = early
        history.append(row)
        with logfile.open("a") as out:
            out.write(json.dumps(row, allow_nan=False) + "\n")
        print(f"{phase} {absolute:,} reward={scalars['eval/episode_reward']:.2f} "
              f"length={scalars['eval/avg_episode_length']:.1f} "
              f"sps={scalars.get('training/sps', 0):.0f} "
              f"CPU complete={row['cpu']['survival']:.0%} vx={row['cpu']['errors'][0]:.3f} "
              f"vy={row['cpu']['errors'][1]:.3f} ankle={row['cpu']['torque_saturation']['ankle']:.2%}", flush=True)
        print(f"[PROGRESS] step={absolute} total={target} sps={scalars.get('training/sps', 0.0):.1f} reward={scalars['eval/episode_reward']:.2f}", flush=True)
        if early:
            raise EarlyPass

    if offset < target:
        try:
            train.train(
            environment=env, eval_env=LocomotionEnv(), num_timesteps=target - offset, num_envs=num_envs, num_eval_envs=64,
            episode_length=EPISODE_LENGTH, action_repeat=1, num_evals=5 if phase == "smoke" else (4 if RUN.name == "1a_residual_walk" else 7 if RUN.name in ("1a_residual_walk_v2", "1a_walk_natural") else 12),
            wrap_env_fn=partial(AMP, skill="walk"),
            learning_rate=1.1e-4, entropy_cost=.0015, discounting=.99, gae_lambda=.95,
            learning_rate_schedule="ADAPTIVE_KL", desired_kl=.008,
            learning_rate_schedule_min_lr=2e-5, learning_rate_schedule_max_lr=1.1e-4,
            reward_scaling=.3, clipping_epsilon=.20,
            unroll_length=20, batch_size=64, num_minibatches=32, num_updates_per_batch=4,
            normalize_observations=True, normalize_observations_std_eps=.03, max_grad_norm=1.,
            deterministic_eval=True, network_factory=build_networks,
            seed=(91 if phase == "smoke" else 241) + offset // 512,
                progress_fn=progress, policy_params_fn=parameters, restore_params=restore,
            )
        except EarlyPass:
            print("Stage 1A-v3 checkpoint passed CPU and navigation early-stop checks", flush=True)
    valid = [row for row in history if "checkpoint" in row]
    initial_cpu = history[0]["cpu"]
    if phase == "smoke":
        v2 = json.loads((ROOT / "stage1a_v2_metrics.json").read_text())["cpu"]["torque_saturation"]["ankle"]
        eligible = [row for row in valid if row["cpu"]["torque_saturation"]["ankle"] < v2]
        best = max(eligible or valid, key=cpu_rank)
        passed = bool(eligible)
    else:
        valid = [row for row in valid if row["cpu"]["mean_dist_m"] >= 3.]
        if not valid:
            write_json(summary_path, dict(passed=False, actual_steps=history[-1]["step"], reason="mean_dist_m < 3"))
            print("No eligible checkpoint. Published policy unchanged.")
            return None
        best = max(valid, key=lambda row: (row.get("early_pass", False), cpu_rank(row)))
        passed = True
    initial_reward = history[0]["eval/episode_reward"]
    shutil.copyfile(folder / best["checkpoint"], folder / "best.pkl")
    write_json(summary_path, {"requested_steps": target, "actual_steps": history[-1]["step"],
                              "initial_reward": initial_reward, "best_reward": best["eval/episode_reward"],
                              "best_steps": best["step"], "seconds": time.monotonic() - started, "passed": passed,
                              "initial_cpu": initial_cpu, "best_cpu": best["cpu"]})
    if not passed:
        raise RuntimeError("Smoke ankle saturation did not improve over v2. Full run was not started.")
    return folder / "best.pkl"


def main():
    global RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-smoke", action="store_true", help="Start a new gated smoke from the rejected checkpoint")
    parser.add_argument("--recover-legacy", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--run-name", type=str, default="stage1a_v4")
    parser.add_argument("--steps", type=int, default=45_000_000)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--alive-weight", type=float, default=1.75)
    parser.add_argument("--fall-penalty", type=float, default=30.0)
    parser.add_argument("--ankle-scale", type=float, default=1.0)
    parser.add_argument("--tracking-scale", type=float, default=1.0)
    parser.add_argument("--init-checkpoint", type=Path, default=ROOT / "checkpoints" / "stage1a_v2.pkl")
    args = parser.parse_args()
    RUN = (ROOT / "runs" if args.run_name in ("1a_walk_natural", "1a_amp_footwork_test") or args.run_name.startswith("1a_residual_walk") else Path.home() / "mjx_runs") / args.run_name
    RUN.mkdir(parents=True, exist_ok=True)
    if jax.default_backend() != "gpu":
        raise RuntimeError("Stage 1A requires CUDA")
    env = LocomotionEnv(
        training_shaping=True,
        command_curriculum=True,
        alive_weight=args.alive_weight,
        fall_penalty=args.fall_penalty,
        ankle_scale=args.ankle_scale,
        tracking_scale=args.tracking_scale,
    )
    init_params = fresh_start() if args.run_name == "1a_residual_walk" else brax_model.load_params(str(args.init_checkpoint))
    if args.skip_smoke:
        best = run_stage(env, "full", args.steps, args.resume, init_params, args.recover_legacy, num_envs=args.num_envs)
    else:
        retry_start = None
        if args.retry_smoke:
            rejected = RUN / "smoke"
            if json.loads((rejected / "summary.json").read_text())["passed"]:
                raise RuntimeError("The smoke stage has already passed")
            retry_start = brax_model.load_params(str(rejected / "best.pkl"))
            rejected.rename(RUN / f"smoke_rejected_{time.time_ns()}")
        smoke_env = LocomotionEnv(
            training_shaping=True,
            command_curriculum=True,
            alive_weight=args.alive_weight,
            fall_penalty=args.fall_penalty,
            ankle_scale=args.ankle_scale,
            tracking_scale=args.tracking_scale,
        )
        smoke = run_stage(smoke_env, "smoke", 1_000_000, args.resume,
                          retry_start if retry_start is not None else init_params, num_envs=args.num_envs)
        best = run_stage(env, "full", args.steps, args.resume, brax_model.load_params(str(smoke)), args.recover_legacy, num_envs=args.num_envs)
    # v2 publication requires a separate paired navigation evaluation.
    if best is None or RUN.name in ("1a_residual_walk_v2", "1a_amp_footwork_test"):
        return
    temp = CHECKPOINT.with_suffix(".tmp")
    shutil.copyfile(best, temp)
    temp.replace(CHECKPOINT)
    print(f"Published {CHECKPOINT}", flush=True)


if __name__ == "__main__":
    main()
