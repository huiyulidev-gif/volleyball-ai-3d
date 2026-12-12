"""Zero-residual CPU calibration check for the overhead toss."""
import os
os.environ.pop("LD_LIBRARY_PATH", None)
os.environ["JAX_PLATFORMS"] = "cpu"
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from motions.motion_lib import XML, skill_pose
from envs.ball_contact import StrikeSurface, SERVE_X, SERVE_Y, SERVE_Z, SERVE_VX, SERVE_VZ


def check():
    model = mj.MjModel.from_xml_path(str(XML.with_name("humanoid_volley_ball.xml")))
    palm = StrikeSurface(model, "serve")
    data = mj.MjData(model)
    cases = []
    for vz in np.linspace(*SERVE_VZ, 3):
        targets = np.asarray(skill_pose("serve", np.arange(50), vz))
        for y in np.linspace(*SERVE_Y, 3):
            mj.mj_resetDataKeyframe(model, data, 0)
            data.qpos[:3] = [-9.2, 0., .98]
            data.qpos[30:33] = [SERVE_X, y, SERVE_Z]
            data.qvel[29:32] = [SERVE_VX, 0., vz]
            mj.mj_forward(model, data)
            peak = 0.
            first = None
            for pose in targets:
                data.ctrl[:] = pose
                for _ in range(4):
                    mj.mj_step(model, data)
                    hand = data.site("r_hand").xpos
                    peak = max(peak, float(hand[2]))
                    if first is None and palm.hit(data):
                        first = dict(seconds=data.time, hand=hand.tolist(), y=y, vz=vz)
            assert first is not None and peak - first["hand"][2] < .05, (first, peak)
            cases.append(dict(**first, peak=peak))
    print(json.dumps(cases, indent=2))
    return cases


if __name__ == "__main__":
    check()
