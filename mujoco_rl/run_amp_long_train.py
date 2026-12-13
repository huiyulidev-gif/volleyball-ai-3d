"""WSL: ~/mjx/bin/python run_amp_long_train.py [--resume].

Resume restores PPO weights and normalization at the last scored checkpoint.
Optimizer and AMP replay/discriminator state restart with the worker.
"""
import argparse
import importlib
import json
import math
import os
from functools import partial
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent
PYTHON = Path.home() / "mjx/bin/python"
TOTAL = 60_000_000
PHASES = (
    ("1a_amp_footwork_60m", "locomotion", "stage1a_locomotion.pkl"),
    ("1b_amp_jump_60m", "jump", "stage1b_jump.pkl"),
    ("2a_amp_receive_60m", "receive", "stage2a_receive.pkl"),
)
ENV = dict(os.environ)
ENV.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
ENV.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")
ENV.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
ENV.pop("LD_LIBRARY_PATH", None)
ENV.pop("JAX_PLATFORMS", None)


def write(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def save(path, obj):
    write(path, json.dumps(obj, allow_nan=False, indent=2))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def train(skill, folder, live, num_envs=512):
    import jax
    from brax.io import model
    from brax.training.agents.ppo import train as ppo
    from amp.amp_discriminator import AMP

    module = importlib.import_module("train_" + skill)
    if jax.default_backend() != "gpu":
        raise RuntimeError("Expected CUDA GPU")
    log = folder / "scores.json"
    scores = read(log) if log.exists() else []
    offset = scores[-1]["step"] if scores else 0
    if offset >= TOTAL:
        return
    source = folder / scores[-1]["file"] if scores else live
    restore = model.load_params(str(source))
    options = {}
    if skill == "locomotion":
        env = module.LocomotionEnv(training_shaping=True, command_curriculum=True)
        evaluation = module.LocomotionEnv()
        options.update(learning_rate_schedule="ADAPTIVE_KL", desired_kl=.008,
                       learning_rate_schedule_min_lr=2e-5, learning_rate_schedule_max_lr=1.1e-4)
    elif skill == "jump":
        env, evaluation = module.JumpEnv(), module.JumpEnv()
    else:
        env = module.ReceiveEnv(offset=offset, budget=TOTAL)
        evaluation = module.ReceiveEnv(offset=TOTAL, budget=TOTAL)

    pending = None

    def parameters(step, _, params):
        nonlocal pending
        pending = params

    def progress(step, metrics):
        absolute = offset + int(step)
        reward = float(metrics["eval/episode_reward"])
        sps = float(metrics.get("training/sps", 0.))
        if not math.isfinite(reward) or metrics.get("eval/episode_nonfinite", 0) > 0:
            raise ValueError("Nonfinite rollout")
        if step:
            path = folder / f"step_{absolute:09d}.pkl"
            tmp = path.with_suffix(".tmp")
            model.save_params(str(tmp), pending)
            tmp.replace(path)
            scores.append(dict(step=absolute, reward=reward, file=path.name))
            save(log, scores)
        print(f"[PROGRESS] step={absolute} total={TOTAL} sps={sps:.1f} reward={reward:.2f}", flush=True)

    ppo.train(environment=env, eval_env=evaluation, num_timesteps=TOTAL-offset,
              num_envs=num_envs, num_eval_envs=64, num_resets_per_eval=0,
              episode_length=module.EPISODE_LENGTH, action_repeat=1,
              num_evals=1 + math.ceil((TOTAL-offset)/5_000_000),
              wrap_env_fn=partial(AMP, skill=skill),
              learning_rate=1.1e-4 if skill == "locomotion" else 1.2e-4,
              entropy_cost=.0015, discounting=.99, gae_lambda=.95,
              reward_scaling=.3, clipping_epsilon=.20, unroll_length=20,
              batch_size=64, num_minibatches=32, num_updates_per_batch=4,
              normalize_observations=True, normalize_observations_std_eps=.03,
              max_grad_norm=1., deterministic_eval=True, network_factory=module.build_networks,
              seed={"locomotion":241, "jump":101, "receive":202}[skill] + offset//num_envs,
              progress_fn=progress, policy_params_fn=parameters, restore_params=restore, **options)


def measure(skill, path):
    evaluate = importlib.import_module("eval_" + skill).evaluate_cpu
    if skill == "locomotion":
        m = evaluate(path, 20264211, 20)
        reach = evaluate(path, 20265211, 20, navigate=True)["reach_rate"]
        vy, ankle = m["errors"][1], m["torque_saturation"]["ankle"]
        passed = m["distance_pass"] and m["survival"] >= .95 and m["seconds"] >= 11.5 and (
            m["errors"][0] <= .30 and vy <= .20 and reach >= .85 and ankle < .02)
        rank = [passed, m["distance_pass"], m["survival"], reach, -vy, -ankle]
        return rank, [m["survival"], reach, vy, ankle]
    if skill == "jump":
        m = evaluate(path, episodes=20)
        mae = m["approach_mae"]
        rank = [m["success_rate"], m["landing_survival_rate"],
                -mae if mae is not None else -1e6, m["mean_rise_cm"]]
        return rank, [m["approach_vx_mean"], m["mean_rise_cm"], m["landing_survival_rate"]]
    m = evaluate(path, episodes=20, radius=1.8)
    err = m["exit_error_mps"]
    return ([m["valid_receive_rate"], m["setter_rate"], m["contact_rate"],
             -err if err is not None else -1e6],
            [m["contact_rate"], err, m["setter_rate"]])


def compare(skill, folder, live):
    scores = read(folder / "scores.json")
    if scores[-1]["step"] < TOTAL:
        raise RuntimeError("Incomplete training budget")
    candidate = folder / max(scores, key=lambda row: row["reward"])["file"]
    old, before = measure(skill, live)
    new, after = measure(skill, candidate)
    eligible = (new[1] if skill == "locomotion" else new[0] > 0)
    publish = eligible and new > old
    result = dict(before=before, after=after, published=publish, candidate=candidate.name)
    json.dumps(result, allow_nan=False)
    if publish:
        tmp = live.with_suffix(".long.tmp")
        shutil.copyfile(candidate, tmp)
        tmp.replace(live)
    save(folder / "result.json", result)


LABELS = (
    ("완주율", "P 제어 도달률", "vy MAE (m/s)", "발목 포화율"),
    ("접근속도 (m/s)", "상승 (cm)", "착지 생존율"),
    ("접촉률", "이탈속도 오차 (m/s)", "세터존 1.5m 안착률"),
)


def report(states):
    lines = ["# Multi-AMP 장기 학습", "", "CPU 20회씩 비교. 1A P 제어는 별도 20회, 2A 반경은 1.8m.", ""]
    for i, (name, _, _) in enumerate(PHASES):
        state = states[i]
        lines += [f"## {name}", ""]
        if isinstance(state, str):
            lines += [state, ""]
            continue
        lines += [("갱신" if state["published"] else "유지") + " · " + state["candidate"], "",
                  "| 지표 | 기존 | 후보 |", "|---|---:|---:|"]
        for label, a, b in zip(LABELS[i], state["before"], state["after"]):
            fmt = ".1%" if label.endswith("율") or label.endswith("률") else ".3f"
            values = ["—" if x is None else format(x, fmt) for x in (a,b)]
            lines.append(f"| {label} | {values[0]} | {values[1]} |")
        lines.append("")
    write(ROOT / "AMP_LONG_REPORT.md", "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker", choices=("train", "compare"))
    parser.add_argument("--phase", type=int, choices=range(3))
    parser.add_argument("--num-envs", type=int, default=512)
    args = parser.parse_args()
    if args.worker:
        name, skill, filename = PHASES[args.phase]
        folder, live = ROOT / "runs" / name, ROOT / "checkpoints" / filename
        if args.worker == "train":
            train(skill, folder, live, num_envs=args.num_envs)
        else:
            compare(skill, folder, live)
        return

    states = ["대기"] * 3
    failed = False
    ran = False
    for i, (name, _, _) in enumerate(PHASES):
        folder = ROOT / "runs" / name
        result = folder / "result.json"
        try:
            if args.resume and result.exists():
                states[i] = read(result)
                print(f"Completed {name}, skipping", flush=True)
                continue
            if ran:
                time.sleep(30)
            ran = True
            print(f"[SWEEP] run={i+1}/3 name={name}", flush=True)
            if folder.exists() and not args.resume:
                folder.rename(folder.with_name(f"{name}_{time.time_ns()}"))
            folder.mkdir(parents=True, exist_ok=True)
            states[i] = "학습 중"
            report(states)
            for worker in ("train", "compare"):
                env = ENV if worker == "train" else dict(ENV, JAX_PLATFORMS="cpu")
                cmd = [PYTHON, "-Bu", str(Path(__file__).resolve()), "--worker", worker,
                       "--phase", str(i), "--num-envs", str(args.num_envs)]
                subprocess.run(cmd, env=env, cwd=ROOT, check=True)
            states[i] = read(result)
        except Exception as exc:
            failed = True
            states[i] = f"실패 — {exc}"
            print(f"[ERROR] {name} {exc}", flush=True)
        finally:
            report(states)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
