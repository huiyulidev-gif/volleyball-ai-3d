"""Native MuJoCo replay of the Stage 1A-v2 policy under isolated command families."""
import json
import os
from collections import deque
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

from envs.stage1a_v2_legacy import DT, EPISODE_LENGTH, SUBSTEPS, LocomotionTask, OBS_SIZE
from stage1a_v2_policy import build_networks

ROOT = Path(__file__).resolve().parent
CASES = {
    "stop": [[0, 0, 0]],
    "forward": [[1.5, 0, 0], [2, 0, 0], [1.7, 0, 0], [1.25, 0, 0], [2.2, 0, 0]],
    "backward": [[-.55, 0, 0], [-.75, 0, 0], [-1, 0, 0], [-.65, 0, 0], [-.9, 0, 0]],
    "lateral": [[0, .7, 0], [0, -.7, 0], [0, 1, 0], [0, -1, 0], [0, .85, 0]],
    "turn": [[0, 0, .8], [0, 0, -.8], [0, 0, 1.45], [0, 0, -1.45], [0, 0, 1.1]],
    "switch": [[.9, 0, 0], [1.3, 0, 0], [.8, .3, 0], [.8, -.3, 0], [1.2, 0, 0]],
}


def main():
    task = LocomotionTask()
    mj, data = task.model, mujoco.MjData(task.model)
    net = build_networks(OBS_SIZE, 23, preprocess_observations_fn=running_statistics.normalize)
    policy = networks.make_inference_fn(net)(model.load_params(str(ROOT / "checkpoints/stage1a_v2.pkl")), deterministic=True)
    observe, init, transition, controls, policy = map(jax.jit, (task.observation, task.reset_info, task.transition,
                                                               task.controls, policy))
    ankles = np.array([[mj.actuator(f"pd_{side}_ankle_{axis}").id for side in ("l", "r")]
                       for axis in ("pitch", "roll")])
    limits = mj.actuator_forcerange[ankles, 1]
    floor = mj.geom("floor").id
    sole = [mj.geom(f"{side}_sole").id for side in ("l", "r")]

    def arrays():
        return tuple(np.array(item, copy=True) for item in task.arrays(data))

    all_results = {}
    for name, samples in CASES.items():
        rows = []
        for index in range(5):
            key = jax.random.key(707 + index)
            mujoco.mj_resetDataKeyframe(mj, data, 0)
            mujoco.mj_forward(mj, data)
            data.qvel[0] = .005 * np.sin(index * 2.)
            info = init(key)
            start = np.asarray(samples[index % len(samples)], dtype=np.float32)
            end = np.array([-.6, (-1)**index * .75, (-1)**index * 1.05], dtype=np.float32)
            recent = deque(maxlen=100)
            for tick in range(EPISODE_LENGTH):
                now = tick * DT
                command = start * min(1., now / .5)
                if name == "switch" and now >= 3.5:
                    mix = min(1., (now - 3.5) / .5)
                    command = start + (end - start) * mix
                info = dict(info, command=jp.asarray(command))
                state = arrays()
                action, _ = policy(observe(state, info), key)
                action = jp.clip(action, -1., 1.)
                data.ctrl[:] = controls(action)
                for _ in range(SUBSTEPS):
                    mujoco.mj_step(mj, data)
                    touching = set()
                    for contact in data.contact:
                        pair = (contact.geom1, contact.geom2)
                        if floor in pair and contact.dist <= .003:
                            touching.update(pair)
                    support = int(sole[0] in touching) + 2 * int(sole[1] in touching)
                    saturation = np.abs(data.actuator_force[ankles]) >= .99 * limits
                    rotation = data.xmat[task.torso].reshape(3, 3)
                    pitch = np.degrees(np.arcsin(np.clip(-rotation[2, 0], -1, 1)))
                    roll = np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2]))
                    recent.append((support, saturation.mean(axis=1).tolist(), abs(pitch), abs(roll)))
                info, _, done, _ = transition(state, arrays(), info, action)
                if bool(done):
                    break
            if bool(done):
                tilt = np.asarray([[pitch, roll] for _, _, pitch, roll in recent])
                rows.append({"seconds": round(data.time, 3), "samples": len(recent),
                             "support_samples": np.bincount([entry[0] for entry in recent], minlength=4).tolist(),
                             "saturation": np.mean([entry[1] for entry in recent], axis=0).tolist(),
                             "tilt_mean_deg": tilt.mean(axis=0).tolist(), "tilt_peak_deg": tilt.max(axis=0).tolist(),
                             "after_switch": name == "switch" and data.time >= 3.5})
        all_results[name] = {"trials": 5, "falls": rows}
        print(name, len(rows), "/ 5", flush=True)
    (ROOT / "stage1a_v3_diagnosis.json").write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
