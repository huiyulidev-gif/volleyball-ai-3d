"""Verify the MJCF contract and a stationary 200 Hz native MuJoCo rollout."""
import json

import mujoco
import numpy as np

from envs.locomotion_env import SITES, LocomotionTask


def main():
    task = LocomotionTask()
    model, data = task.model, task.home
    assert model.nu == model.nq - 7 == model.nv - 6 == 23
    assert model.nsite == len(SITES) == 15
    assert all(model.site(name).id >= 0 for name in SITES)
    assert 71 <= mujoco.mj_getTotalmass(model) <= 73
    for side in ("l", "r"):
        np.testing.assert_allclose(model.joint(f"{side}_knee").range, [0, np.deg2rad(145)])
        np.testing.assert_allclose(model.joint(f"{side}_elbow").range, [0, np.deg2rad(150)])
    assert set(model.geom_type[1:].tolist()) <= {int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_SPHERE),
                                                 int(mujoco.mjtGeom.mjGEOM_BOX)}
    assert all(model.actuator_gainprm[:, 0] > 0)
    assert all(model.actuator_biasprm[:, 2] < 0)
    assert all(model.actuator_forcelimited)
    sole_groups = [[model.geom(f"{side}_sole_{i}").id for i in range(4)] for side in ("l", "r")]
    for group in sole_groups:
        for sole in group:
            np.testing.assert_allclose(model.geom_friction[sole], [1, .005, .0001])
        sizes = model.geom_size[group, 0, None]
        centers = data.geom_xpos[group, :2]
        np.testing.assert_allclose((centers + sizes).max(axis=0) - (centers - sizes).min(axis=0), [.24, .10])
    foot_clearances = [float((data.geom_xpos[group, 2] - model.geom_size[group, 0]).min()) for group in sole_groups]
    np.testing.assert_allclose(foot_clearances, [0, 0], atol=1e-7)
    head_top = float(data.site("head").xpos[2] + .10)
    lowest = float(data.qpos[2])
    for _ in range(300):
        mujoco.mj_step(model, data)
        assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
        lowest = min(lowest, data.qpos[2])
    assert abs(data.qpos[2] - .98) < .03 and np.linalg.norm(data.qvel) < .10
    print(json.dumps({"seconds": data.time, "mass_kg": mujoco.mj_getTotalmass(model),
                      "height_m": head_top, "joints": model.nu, "sites": model.nsite,
                      "sole_clearance_m": foot_clearances, "min_pelvis_m": lowest,
                      "final_speed_norm": float(np.linalg.norm(data.qvel))}))


if __name__ == "__main__":
    main()
