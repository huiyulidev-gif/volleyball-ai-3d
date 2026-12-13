"""CPU 20-episode evaluation and UDP streaming for Stage 1B jump & landing."""
import argparse
from itertools import count
import json
import os
import socket
import time
from pathlib import Path

os.environ.pop("LD_LIBRARY_PATH", None)
os.environ["JAX_PLATFORMS"] = "cpu"

from motions.motion_lib import jump_scale, skill_pose
import jax
import jax.numpy as jp
from foot_packet import foot_packet, StreamMetrics
import mujoco
import numpy as np
from brax.io import model as brax_model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks

from envs.jump_env import jump_signals, DT, EPISODE_LENGTH, HOME_PELVIS_Z, OBS_SIZE, SITES, SUBSTEPS, XML
from train_jump import CHECKPOINT, ROOT, build_networks


def evaluate_cpu(checkpoint: Path, episodes: int = 20, stream: bool = False, *, seed: int = 2026) -> dict:
    mj = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(mj)
    net = build_networks(OBS_SIZE, 23, running_statistics.normalize)
    actor = jax.jit(networks.make_inference_fn(net)(brax_model.load_params(str(checkpoint)), deterministic=True))
    pelvis_id = mj.body("pelvis_body").id
    torso_id = mj.body("torso_body").id
    feet_ids = [mj.body(f"{s}_foot_body").id for s in ("l", "r")]
    sole_centers = np.array([[x, y, -0.065] for x in (-0.07, 0.12) for y in (-0.025, 0.025)])

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if stream else None
    ankle = [i for i in range(mj.nu) if "ankle" in mj.actuator(i).name]
    knee = [i for i in range(mj.nu) if "knee" in mj.actuator(i).name]
    saturation = []
    attempts = 0
    approach = []
    rises, successes, land_survivals = [], [], []
    rng = np.random.default_rng(seed)

    key = jax.random.key(seed)
    for ep in (count() if stream else range(episodes)):
        mujoco.mj_resetDataKeyframe(mj, data, 0)
        mujoco.mj_forward(mj, data)
        rest = data.qpos[7:].copy()
        vx_cmd = float(rng.uniform(0.0, 2.8))
        trig = int(rng.integers(40, 80))
        if stream:
            vx_cmd, trig = 0.5368044410263085, 41  # first evaluation command (seed 2026)
        metrics = StreamMetrics()
        prev = np.zeros(23, dtype=np.float32)
        max_rise, ever_air, survived, landed_ok = 0.0, False, True, False

        if not stream or ep == 0:
            poses = np.asarray(skill_pose("jump", jp.arange(EPISODE_LENGTH), trig, DT))
            scales = np.asarray(jump_scale(jp.arange(EPISODE_LENGTH), trig))
        landing = None
        force_window = []
        takeoff = None
        for step in range(135 if stream else EPISODE_LENGTH):
            rot = data.xmat[pelvis_id].reshape(3, 3)
            local_v = rot.T @ data.qvel[:3]
            if not stream and trig - 10 <= step < trig:
                approach.append((vx_cmd, float(data.qvel[0])))
            ang_v = data.qvel[3:6]
            gravity = -rot[2]
            in_win, post = map(float, jump_signals(step, trig))
            phase = step * (2.0 * np.pi * DT)
            obs = np.concatenate((
                local_v, ang_v * 0.25, gravity, data.qpos[7:] - rest, data.qvel[6:] * 0.08,
                prev, [vx_cmd, in_win, post], [np.sin(phase), np.cos(phase)],
            )).astype(np.float32)
            assert obs.shape == (OBS_SIZE,)
            act, _ = actor(jp.asarray(obs), key if stream else jax.random.key(ep * 1000 + step))
            act_np = 0.80 * np.clip(np.asarray(act), -1.0, 1.0) + 0.20 * prev
            prev = act_np
            data.ctrl[:] = np.clip(poses[step] + scales[step] * act_np, mj.jnt_range[mj.actuator_trnid[:, 0], 0], mj.jnt_range[mj.actuator_trnid[:, 0], 1])
            for _ in range(SUBSTEPS):
                mujoco.mj_step(mj, data)
                if not stream and in_win and takeoff is None:
                    force_window.append(np.abs(data.actuator_force) >= .999 * mj.actuator_forcerange[:,1])
                    if data.qvel[2] > .5 and all(
                        np.min(data.xpos[f,2] + data.xmat[f].reshape(3,3)[2] @ sole_centers.T) > .026
                        for f in feet_ids):
                        takeoff = force_window[-20:]  # 100 ms ending at first toe-off

            rise = max(0.0, float(data.qpos[2]) - HOME_PELVIS_Z)
            cz = [float(np.min(data.xpos[fid, 2] + data.xmat[fid].reshape(3, 3)[2] @ sole_centers.T)) - 0.025 for fid in feet_ids]
            if in_win and all(h > 0.025 for h in cz):
                max_rise = max(max_rise, rise)
                ever_air = True
            if sock is not None:
                if step == 0:
                    started = time.monotonic()
                pkt = {"step": ep * 135 + step, "jump_cmd": in_win, "mode": "stage1b_jump", "metrics": metrics(data, jump_cm=max_rise * 100.0), "players": [{
                    "id": 0, "team": 0, "root_pos": data.qpos[:3].tolist(),
                    "root_quat": data.qpos[3:7].tolist(), "joints": {mj.joint(i).name: float(data.qpos[i+6]) for i in range(1, 24)},
                    "feet": foot_packet(data), "key_points": {n: data.site(n).xpos.tolist() for n in SITES},
                }]}
                sock.sendto(json.dumps(pkt).encode(), ("127.0.0.1", 4242))
                time.sleep(max(0., started + (step + 1) * DT - time.monotonic()))

            torso_up = float(data.xmat[torso_id].reshape(3, 3)[2, 2])
            if data.qpos[2] < 0.52 or torso_up < 0.45:
                survived = False
                break
            if max_rise >= .55 and landing is None and all(h <= .025 for h in cz):
                landing = step
            landed_ok = landing is not None and step - landing >= 100

        if stream:
            continue
        if takeoff:
            attempts += 1
            saturation.extend(takeoff)
        rises.append(max_rise * 100.0)
        land_survivals.append(1.0 if (survived and landed_ok) else 0.0)
        successes.append(1.0 if (ever_air and max_rise >= 0.55 and survived and landed_ok) else 0.0)

    if sock is not None:
        sock.close()

    return {
        "episodes": episodes,
        "approach_cmd_mean": float(np.mean(approach,axis=0)[0]) if approach else None,
        "approach_vx_mean": float(np.mean(approach,axis=0)[1]) if approach else None,
        "approach_mae": float(np.mean([abs(a-b) for a,b in approach])) if approach else None,
        "takeoffs": attempts,
        "ankle_saturation": float(np.mean(np.array(saturation)[:,ankle])) if saturation else None,
        "knee_saturation": float(np.mean(np.array(saturation)[:,knee])) if saturation else None,
        "success_rate": float(np.mean(successes)),
        "mean_rise_cm": float(np.mean(rises)),
        "landing_survival_rate": float(np.mean(land_survivals)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--stream-udp", action="store_true")
    args = parser.parse_args()

    if args.stream_udp:
        res = evaluate_cpu(args.checkpoint, episodes=1, stream=True)
        print(json.dumps(res), flush=True)
        return

    res = evaluate_cpu(args.checkpoint, episodes=20, stream=False)
    (ROOT / "stage1b_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = "\n".join([
        "# Stage 1B 점프·착지 평가 리포트", "",
        f"- 평가 에피소드: {res['episodes']}회 (CPU MuJoCo)",
        f"- 점프 성공률 (+55cm & 2초 착지 유지): **{res['success_rate']:.1%}**",
        f"- 평균 최대 골반 상승: **{res['mean_rise_cm']:.2f} cm**",
        f"- 착지 생존율: **{res['landing_survival_rate']:.1%}**", "",
    ])
    (ROOT / "STAGE1B_REPORT.md").write_text(md, encoding="utf-8")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
