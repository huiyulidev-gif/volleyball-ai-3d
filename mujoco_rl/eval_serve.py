"""CPU 20-episode evaluation and UDP streaming for Stage 2B physical serve."""
import argparse
import json
import os
import socket
import time
from pathlib import Path

os.environ.pop("LD_LIBRARY_PATH", None)
os.environ["JAX_PLATFORMS"] = "cpu"

from envs.ball_contact import StrikeSurface, SERVE_X, SERVE_Y, SERVE_Z, SERVE_VZ, SERVE_VX
from motions.motion_lib import SERVE_SCALE, skill_pose
import jax
import jax.numpy as jp
from foot_packet import foot_packet
import mujoco
import numpy as np
from brax.io import model as brax_model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks

from envs.serve_env import DT, EPISODE_LENGTH, OBS_SIZE, SERVE_TARGET, SITES, SUBSTEPS, XML
from train_serve import CHECKPOINT, ROOT, build_networks


def evaluate_cpu(checkpoint: Path, episodes: int = 20, stream: bool = False, *, seed: int = 4041) -> dict:
    mj = mujoco.MjModel.from_xml_path(str(XML))
    surface = StrikeSurface(mj, "serve")
    data = mujoco.MjData(mj)
    net = build_networks(OBS_SIZE, 23, running_statistics.normalize)
    actor = jax.jit(networks.make_inference_fn(net)(brax_model.load_params(str(checkpoint)), deterministic=True))
    pelvis_id = mj.body("pelvis_body").id
    target_np = np.asarray(SERVE_TARGET)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if stream else None
    contacts, crosses, inbounds_list, speeds = [], [], [], []
    rng = np.random.default_rng(seed)

    for ep in range(episodes):
        mujoco.mj_resetDataKeyframe(mj, data, 0)
        rest = data.qpos[7:30].copy()
        data.qpos[0:3] = [-9.2, 0.0, 0.98]
        data.qpos[30:33] = [SERVE_X, float(rng.uniform(*SERVE_Y)), SERVE_Z]
        data.qpos[33:37] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[29:32] = [SERVE_VX, 0., float(rng.uniform(*SERVE_VZ))]
        data.qvel[32:35] = 0.0
        mujoco.mj_forward(mj, data)

        prev = np.zeros(23, dtype=np.float32)
        contacted, crossed, inbounds, max_spd = False, False, False, 0.0

        poses = np.asarray(skill_pose("serve", jp.arange(EPISODE_LENGTH), float(data.qvel[31]), DT))
        first_hit = None
        grounded = False
        landed = False
        for step in range(EPISODE_LENGTH):
            rot = data.xmat[pelvis_id].reshape(3, 3)
            ball_pos = data.qpos[30:33]
            obs = np.concatenate((
                rot.T @ data.qvel[:3], data.qvel[3:6] * 0.25, -rot[2],
                data.qpos[7:30] - rest, data.qvel[6:29] * 0.08, prev,
                rot.T @ (ball_pos - data.qpos[:3]),
                (rot.T @ data.qvel[29:32]) * 0.15,
                (rot.T @ (target_np - ball_pos)) * 0.1,
            )).astype(np.float32)
            act, _ = actor(jp.asarray(obs), jax.random.key(ep * 1000 + step))
            act_np = 0.80 * np.clip(np.asarray(act), -1.0, 1.0) + 0.20 * prev
            prev = act_np
            data.ctrl[:] = np.clip(poses[step] + SERVE_SCALE * act_np, mj.jnt_range[mj.actuator_trnid[:, 0], 0], mj.jnt_range[mj.actuator_trnid[:, 0], 1])
            for _ in range(SUBSTEPS):
                mujoco.mj_step(mj, data)
                if not grounded and data.qpos[32] <= .105:
                    landed = crossed and 1. <= data.qpos[30] <= 8.8 and abs(data.qpos[31]) <= 4.3
                    grounded = True
                if not grounded and not contacted and surface.hit(data):
                    contacted = True
                    first_hit = data.time
                if contacted and data.time - first_hit < .060:
                    max_spd = max(max_spd, float(np.linalg.norm(data.qvel[29:32])))

            if sock is not None:
                if step == 0:
                    started = time.monotonic()
                pkt = {
                    "step": step, "mode": "stage2b_serve",
                    "target_pos": target_np.tolist(), "ball_pos": data.qpos[30:33].tolist(),
                    "players": [{
                        "id": 0, "team": 0, "root_pos": data.qpos[:3].tolist(),
                        "root_quat": data.qpos[3:7].tolist(), "joints": {mj.joint(i).name: float(data.qpos[i+6]) for i in range(1, 24)},
                        "feet": foot_packet(data), "key_points": {n: data.site(n).xpos.tolist() for n in SITES},
                    }],
                }
                sock.sendto(json.dumps(pkt).encode(), ("127.0.0.1", 4242))
                time.sleep(max(0., started + (step + 1) * DT - time.monotonic()))

            if contacted:
                bp = data.qpos[30:33]
                if not grounded and bp[0] > 0.0 and bp[2] > 2.43 and abs(bp[1]) <= 4.75:
                    crossed = True
                inbounds = landed

        contacts.append(1.0 if contacted else 0.0)
        crosses.append(1.0 if crossed else 0.0)
        inbounds_list.append(1.0 if inbounds else 0.0)
        speeds.append(max_spd)

    if sock is not None:
        sock.close()

    return {
        "episodes": episodes,
        "contact_rate": float(np.mean(contacts)),
        "net_cross_rate": float(np.mean(crosses)),
        "inbounds_rate": float(np.mean(inbounds_list)),
        "mean_ball_speed_mps": float(np.mean(speeds)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--stream-udp", action="store_true")
    args = parser.parse_args()

    if args.stream_udp:
        print(json.dumps(evaluate_cpu(args.checkpoint, episodes=1, stream=True)), flush=True)
        return

    res = evaluate_cpu(args.checkpoint, episodes=20, stream=False)
    (ROOT / "stage2b_serve_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = "\n".join([
        "# Stage 2B 물리 서브 평가 리포트", "",
        f"- 평가 에피소드: {res['episodes']}회 (CPU MuJoCo)",
        f"- 공 접촉률: **{res['contact_rate']:.1%}**",
        f"- 네트 통과율: **{res['net_cross_rate']:.1%}**",
        f"- 인바운드 성공률: **{res['inbounds_rate']:.1%}**",
        f"- 타격 후 60ms 내 평균 최고 구속(미접촉 0 포함): **{res['mean_ball_speed_mps']:.2f} m/s**", "",
    ])
    (ROOT / "STAGE2B_SERVE_REPORT.md").write_text(md, encoding="utf-8")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
