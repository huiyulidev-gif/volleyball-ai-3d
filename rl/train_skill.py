"""Train and export one five-action volleyball policy."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path

# Set before importing numerical libraries and in inherited worker environments.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

ROOT = Path(__file__).resolve().parent.parent
RUN_ROOT = Path.home() / "rl_runs"
GODOT = Path(os.environ.get("VOLLEYBALL_GODOT", "~/godot/Godot_v4.7.2-stable_linux.x86_64")).expanduser()
SKILLS = ("receive", "serve", "toss", "spike")
OBS_SIZE = 21
ACTION_SIZE = 5
N_ENVS = 4
EVAL_EPISODES = 128


class GodotDrill(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, skill: str, seed: int, log_path: Path, feeds: Path | None = None, holdout: bool = False):
        super().__init__()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (ACTION_SIZE,), np.float32)
        self.process = self.connection = self.reader = None
        self.log = log_path.open("ab", buffering=0)
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            options = [f"--skill={skill}", f"--port={port}", f"--seed={seed}"]
            if feeds is not None:
                options.extend([f"--feeds={feeds}", f"--holdout={str(holdout).lower()}"])
            self.process = subprocess.Popen(
                [str(GODOT), "--headless", "--path", str(ROOT), "-s", "rl/drill_server.gd", "--", *options],
                cwd=ROOT, stdout=self.log, stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + 15
            while True:
                if self.process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Godot drill failed to start. See {log_path}")
                try:
                    self.connection = socket.create_connection(("127.0.0.1", port), timeout=0.5)
                    break
                except OSError:
                    time.sleep(0.025)
            self.connection.settimeout(15)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.reader = self.connection.makefile("rb")
        except BaseException:
            self.close()
            raise

    def _request(self, **payload):
        self.connection.sendall(json.dumps(payload, allow_nan=False).encode() + b"\n")
        line = self.reader.readline(65537)
        if not line or not line.endswith(b"\n"):
            raise RuntimeError("Drill server closed or returned an incomplete JSON line")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def set_curriculum(self, difficulty: float) -> None:
        self._request(op="curriculum", fraction=difficulty)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        response = self._request(op="reset", seed=seed)
        return np.asarray(response["observation"], dtype=np.float32), {}

    def step(self, action):
        response = self._request(op="step", action=np.clip(action, -1, 1).tolist())
        return (np.asarray(response["observation"], dtype=np.float32), response["reward"],
                response["terminated"], response["truncated"], response["info"])

    def close(self):
        if self.connection is not None:
            try:
                self.connection.sendall(b'{"op":"close"}\n')
            except OSError:
                pass
            if self.reader is not None:
                self.reader.close()
            self.connection.close()
            self.connection = None
        if self.process is not None:
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None
        self.log.close()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def checkpoint(model: PPO, path: Path) -> None:
    temp = path.with_name(f".{path.stem}.tmp.zip")
    model.save(temp)
    temp.replace(path)


class RecoveryCallback(BaseCallback):
    def __init__(self, path: Path, curriculum_steps: int = 0, every: int = 10000):
        super().__init__()
        self.path = path
        self.curriculum_steps = curriculum_steps
        self.every = every
        self.last = 0

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        if self.curriculum_steps:
            self.training_env.env_method("set_curriculum", receive_difficulty(self.num_timesteps, self.curriculum_steps))
        # At rollout start the previous PPO update is already in the checkpoint.
        if self.num_timesteps - self.last >= self.every:
            checkpoint(self.model, self.path)
            self.last = self.num_timesteps


def receive_difficulty(timesteps: int, total: int) -> float:
    return float(np.clip((timesteps / total - 0.30) / 0.70, 0.0, 1.0))


def export_actor(model: PPO, destination: Path, samples: np.ndarray, run_dir: Path):
    layers = [layer for layer in model.policy.mlp_extractor.policy_net if isinstance(layer, torch.nn.Linear)]
    layers.append(model.policy.action_net)
    actor = {
        "activation": "tanh", "obs_mean": [0.0] * OBS_SIZE, "obs_std": [1.0] * OBS_SIZE,
        "layers": [
            {"weights": layer.weight.detach().cpu().tolist(), "bias": layer.bias.detach().cpu().tolist()}
            for layer in layers
        ],
    }
    with torch.no_grad():
        tensor = torch.as_tensor(samples, dtype=torch.float32)
        expected = model.policy.action_net(model.policy.mlp_extractor.forward_actor(tensor)).cpu().numpy()
    destination.parent.mkdir(parents=True, exist_ok=True)
    candidate = destination.with_name(f".{destination.stem}.candidate.json")
    atomic_json(candidate, actor)
    with tempfile.TemporaryDirectory(dir=run_dir, prefix="parity-") as folder:
        fixtures = Path(folder) / "fixtures.json"
        atomic_json(fixtures, [{"obs": obs.tolist(), "expected": result.tolist()}
                               for obs, result in zip(samples, expected, strict=True)])
        proc = subprocess.run(
            [str(GODOT), "--headless", "--path", str(ROOT), "-s", "rl/check_actor.gd",
             "--", str(candidate), str(fixtures)],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=40,
        )
        if proc.returncode or "ERROR:" in proc.stdout:
            raise RuntimeError(f"GDScript actor comparison failed:\n{proc.stdout}")
        metrics = json.loads(proc.stdout.strip().splitlines()[-1])
    candidate.replace(destination)
    return metrics


def train(skill: str, steps: int, seed: int, resume: bool, smoke: bool = False,
          phase_d: bool = False, feeds: Path | None = None):
    torch.set_num_threads(1)
    run_dir = RUN_ROOT / skill / ("smoke" if smoke else "phase_d" if phase_d else "production")
    run_dir.mkdir(parents=True, exist_ok=True)
    destination = run_dir / f"{skill}.json" if smoke else ROOT / "rl" / "models" / f"{skill}.json"
    metrics_path = run_dir / "metrics.json"
    if resume and metrics_path.is_file() and destination.is_file():
        metrics = json.loads(metrics_path.read_text())
        if (metrics["steps"] == steps and metrics["seed"] == seed
                and metrics["sha256"] == hashlib.sha256(destination.read_bytes()).hexdigest()):
            return metrics
    latest = run_dir / "latest.zip"
    progress = run_dir / "elapsed.json"
    started = time.monotonic()
    previous_time = json.loads(progress.read_text())["seconds"] if resume and progress.exists() else 0.0
    factories = [
        (lambda index=index: GodotDrill(skill, seed + index, run_dir / f"worker-{index}.log", feeds))
        for index in range(N_ENVS)
    ]
    env = SubprocVecEnv(factories, start_method="forkserver")
    try:
        env.seed(seed)
        if resume and latest.is_file():
            model = PPO.load(latest, env=env, device="cpu", tensorboard_log=str(run_dir / "tb"))
            if model.seed != seed:
                raise ValueError("Checkpoint seed differs from the requested seed")
        else:
            model = PPO(
                "MlpPolicy", env, seed=seed, n_steps=250 if smoke else 500, batch_size=100,
                policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=torch.nn.Tanh),
                device="cpu", tensorboard_log=str(run_dir / "tb"), verbose=1,
            )
        remaining = steps - model.num_timesteps
        rollout_size = model.n_steps * N_ENVS
        if remaining < 0 or remaining % rollout_size:
            raise ValueError(f"Remaining steps must be a nonnegative multiple of {rollout_size}: {remaining}")
        if remaining:
            curriculum = steps if phase_d and skill == "receive" else 0
            if curriculum:
                env.env_method("set_curriculum", receive_difficulty(model.num_timesteps, curriculum))
            model.learn(remaining, reset_num_timesteps=False, callback=RecoveryCallback(latest, curriculum))
            checkpoint(model, latest)
    finally:
        env.close()
        atomic_json(progress, {"seconds": previous_time + time.monotonic() - started})

    evaluation = GodotDrill(skill, seed + 100_000, run_dir / "evaluation.log", feeds, holdout=True)
    samples, returns = [], []
    successes = contacts = 0
    try:
        for episode in range(EVAL_EPISODES):
            obs, _ = evaluation.reset(seed=seed + 100_000 + episode)
            samples.append(obs)
            total = 0.0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = evaluation.step(action)
                total += reward
                if terminated or truncated:
                    successes += info["success"]
                    contacts += info["contact"]
                    returns.append(total)
                    break
    finally:
        evaluation.close()
    rng = np.random.default_rng(seed)
    fixtures = np.concatenate([np.asarray(samples), rng.normal(size=(32, OBS_SIZE)).astype(np.float32)])
    parity = export_actor(model, destination, fixtures, run_dir)
    metrics = {
        "skill": skill, "steps": model.num_timesteps, "seed": seed,
        "seconds": previous_time + time.monotonic() - started,
        "mean_reward": float(np.mean(returns)), "success_rate": successes / EVAL_EPISODES,
        "contact_rate": contacts / EVAL_EPISODES, "evaluation_episodes": EVAL_EPISODES,
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(), **parity,
    }
    atomic_json(metrics_path, metrics)
    print(json.dumps(metrics), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("skill", choices=SKILLS)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=1031)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--phase-d", action="store_true")
    args = parser.parse_args()
    train(args.skill, args.steps, args.seed, args.resume, args.smoke, args.phase_d)


if __name__ == "__main__":
    main()
