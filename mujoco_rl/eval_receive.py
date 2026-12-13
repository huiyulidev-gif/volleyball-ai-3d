"""CPU 20-episode evaluation and UDP streaming for Stage 2A physical receive."""
import argparse
import json
import os
import socket
import time
from pathlib import Path

os.environ.pop("LD_LIBRARY_PATH", None)
os.environ["JAX_PLATFORMS"] = "cpu"

from envs.ball_contact import StrikeSurface, RECEIVE_X, RECEIVE_Y, RECEIVE_T
from motions.motion_lib import RESIDUAL_SCALE, skill_pose
import jax
import jax.numpy as jp
from foot_packet import foot_packet, StreamMetrics
import mujoco
import numpy as np
from brax.io import model as brax_model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks

from envs.receive_env import ideal_exit, DT, EPISODE_LENGTH, OBS_SIZE, SETTER_TARGET, SITES, SUBSTEPS, XML
from train_receive import CHECKPOINT, ROOT, build_networks


def evaluate_cpu(checkpoint: Path, episodes: int = 20, stream: bool = False, *, seed: int = 3031, wide: bool = False, radius=None) -> dict:
    mj = mujoco.MjModel.from_xml_path(str(XML))
    surface = StrikeSurface(mj, "receive")
    palms = StrikeSurface(mj, "palms")
    data = mujoco.MjData(mj)
    net = build_networks(OBS_SIZE, 23, running_statistics.normalize)
    actor = jax.jit(networks.make_inference_fn(net)(brax_model.load_params(str(checkpoint)), deterministic=True))
    pelvis_id = mj.body("pelvis_body").id
    torso_id = mj.body("torso_body").id
    setter_np = np.asarray(SETTER_TARGET)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if stream else None
    durations, velocities = [], []
    upward = []
    errors, arrivals = [], []
    contacts, valids, survivals = [], [], []
    rng = np.random.default_rng(seed)

    for ep in range(episodes):
        mujoco.mj_resetDataKeyframe(mj, data, 0)
        rest = data.qpos[7:30].copy()
        metrics = StreamMetrics()
        if radius is not None:
            r = radius * np.sqrt(rng.random())
            angle = rng.uniform(-np.pi/2, np.pi/2)
            land_x, land_y = r*np.cos(angle), r*np.sin(angle)
        else:
            land_x = float(rng.uniform(.2, 1.6) if wide else rng.uniform(*RECEIVE_X))
            land_y = float(rng.uniform(-.9, .9) if wide else rng.uniform(*RECEIVE_Y))
        t_flight = float(rng.uniform(.75, 1.05) if wide else rng.uniform(*RECEIVE_T))
        data.qpos[0] = -5.
        land_x -= 5.
        spawn = np.array([land_x + 2.4, land_y * 1.2, 2.3])
        land = np.array([land_x, land_y, 0.95])
        vel = np.array([
            (land[0] - spawn[0]) / t_flight,
            (land[1] - spawn[1]) / t_flight,
            (land[2] - spawn[2] + 0.5 * 9.81 * t_flight * t_flight) / t_flight,
        ])
        data.qpos[30:33] = spawn
        data.qpos[33:37] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[29:32] = vel
        data.qvel[32:35] = 0.0
        mujoco.mj_forward(mj, data)

        prev = np.zeros(23, dtype=np.float32)
        ticks, release = 0, None
        bounced = False
        grounded = False
        contacted, max_z, best_dist, survived = False, 0.0, 10.0, True

        poses = np.asarray(skill_pose("receive", jp.arange(EPISODE_LENGTH), t_flight, DT))
        for step in range(EPISODE_LENGTH):
            rot = data.xmat[pelvis_id].reshape(3, 3)
            ball_pos = data.qpos[30:33]
            obs = np.concatenate((
                rot.T @ data.qvel[:3], data.qvel[3:6] * 0.25, -rot[2],
                data.qpos[7:30] - rest, data.qvel[6:29] * 0.08, prev,
                rot.T @ (ball_pos - data.qpos[:3]),
                (rot.T @ data.qvel[29:32]) * 0.2,
                (rot.T @ (setter_np - ball_pos)) * 0.25,
            )).astype(np.float32)
            act, _ = actor(jp.asarray(obs), jax.random.key(ep * 1000 + step))
            act_np = 0.80 * np.clip(np.asarray(act), -1.0, 1.0) + 0.20 * prev
            prev = act_np
            data.ctrl[:] = np.clip(poses[step] + RESIDUAL_SCALE * act_np, mj.jnt_range[mj.actuator_trnid[:, 0], 0], mj.jnt_range[mj.actuator_trnid[:, 0], 1])
            for _ in range(SUBSTEPS):
                mujoco.mj_step(mj, data)
                grounded |= bool(data.qpos[32] <= .105)
                if not grounded and (surface.hit(data) or (contacted and palms.hit(data))):
                    if not contacted:
                        ideal = ideal_exit(data.qpos[30:33], np)
                    contacted = True
                    ticks += 1
                elif contacted and release is None:
                    release = float(data.qvel[31])
                    errors.append(float(np.linalg.norm(data.qvel[29:32]-ideal)))
                if release is not None and not grounded and data.qvel[31] < 0:
                    best_dist = min(best_dist, float(np.linalg.norm(data.qpos[30:33]-setter_np)))

            if sock is not None:
                if step == 0:
                    started = time.monotonic()
                pkt = {
                    "step": step, "mode": "stage2a_receive",
                    "metrics": metrics(data, ball_target_err_m=np.linalg.norm(data.qpos[30:33] - setter_np)),
                    "target_pos": setter_np.tolist(), "ball_pos": data.qpos[30:33].tolist(),
                    "players": [{
                        "id": 0, "team": 0, "root_pos": data.qpos[:3].tolist(),
                        "root_quat": data.qpos[3:7].tolist(), "joints": {mj.joint(i).name: float(data.qpos[i+6]) for i in range(1, 24)},
                        "feet": foot_packet(data), "key_points": {n: data.site(n).xpos.tolist() for n in SITES},
                    }],
                }
                sock.sendto(json.dumps(pkt).encode(), ("127.0.0.1", 4242))
                time.sleep(max(0., started + (step + 1) * DT - time.monotonic()))

            if contacted and not grounded:

                max_z = max(max_z, float(data.qpos[32]))


            torso_up = float(data.xmat[torso_id].reshape(3, 3)[2, 2])
            if data.qpos[2] < 0.52 or torso_up < 0.45:
                survived = False
                break

        if contacted:
            durations.append(ticks * 5.)
            velocities.append(release or 0.)
        bounced = ticks <= 6 and (release or 0.) > 1.5
        arrivals.append(best_dist <= 1.5)
        upward.append(bounced)
        contacts.append(1.0 if contacted else 0.0)
        valids.append(1.0 if (bounced and max_z >= 2.2 and best_dist <= 1.5) else 0.0)
        survivals.append(1.0 if survived else 0.0)

    if sock is not None:
        sock.close()

    return {
        "episodes": episodes,
        "exit_error_mps": float(np.mean(errors)) if errors else None,
        "releases": len(errors),
        "setter_rate": float(np.mean(arrivals)),
        "contact_ms": float(np.mean(durations or [0.])),
        "max_contact_ms": max(durations or [0.]),
        "release_vz": float(np.mean(velocities or [0.])),
        "upward_rate": float(np.mean(upward)),
        "contact_rate": float(np.mean(contacts)),
        "valid_receive_rate": float(np.mean(valids)),
        "survival_rate": float(np.mean(survivals)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--stream-udp", action="store_true")
    parser.add_argument("--wide", action="store_true", help="Test the original wide distribution")
    args = parser.parse_args()

    if args.stream_udp:
        print(json.dumps(evaluate_cpu(args.checkpoint, episodes=1, stream=True, wide=args.wide)), flush=True)
        return

    res = evaluate_cpu(args.checkpoint, episodes=20, stream=False, wide=args.wide)
    if args.wide:
        print(json.dumps(res), flush=True)
        return
    (ROOT / "stage2a_receive_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = "\n".join([
        "# Stage 2A 물리 리시브 평가 리포트", "",
        f"- 평가 에피소드: {res['episodes']}회 (CPU MuJoCo)",
        "- 정면 훈련 범위 x 0.21~0.55m, y ±0.12m",
        f"- 전완·손바닥 접촉 시간 평균 {res['contact_ms']:.2f}ms, 최대 {res['max_contact_ms']:.2f}ms",
        f"- 분리 직후 평균 수직 속도 {res['release_vz']:.2f}m/s",
        f"- 상향 반발률: **{res['upward_rate']:.1%}**",
        f"- 전완 접촉률: **{res['contact_rate']:.1%}**",
        f"- 유효 리시브율 (접촉 ≤30ms + 분리 속도 >1.5m/s + Z≥2.2m + 세터존 접근): **{res['valid_receive_rate']:.1%}**",
        f"- 생존율: **{res['survival_rate']:.1%}**", "",
    ])
    (ROOT / "STAGE2A_RECEIVE_REPORT.md").write_text(md, encoding="utf-8")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
