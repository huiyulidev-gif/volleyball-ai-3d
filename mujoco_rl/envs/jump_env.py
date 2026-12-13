"""Stage 1B: approach/stand + vertical jump (+55cm) + 2s stable landing."""
from pathlib import Path
from motions.motion_lib import jump_scale, imitation, skill_pose

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

XML = Path(__file__).resolve().parents[1] / "assets/humanoid_volley.xml"
DT = 0.02
SUBSTEPS = 4
EPISODE_LENGTH = 300
NUM_ENVS = 512
OBS_SIZE = 83
HOME_PELVIS_Z = 0.98
SITES = (
    "pelvis", "torso", "head", "l_shoulder", "l_elbow", "l_hand",
    "r_shoulder", "r_elbow", "r_hand", "l_hip", "l_knee", "l_foot",
    "r_hip", "r_knee", "r_foot",
)


def _norm(x, axis=None):
    return jp.sqrt(jp.sum(x * x, axis=axis) + 1e-8)


def jump_signals(step, trigger):
    """Command flags for the observation consumed at this control tick."""
    return (step >= trigger) & (step < trigger + 45), step >= trigger + 45


class JumpEnv(mjx_env.MjxEnv):
    def __init__(self, jump_weight=6.0, fall_penalty=50.0):
        super().__init__(config_dict.ConfigDict({"ctrl_dt": DT, "sim_dt": .005, "impl": "warp"}))
        self.jump_weight = float(jump_weight)
        self.fall_penalty = abs(float(fall_penalty))
        self._mj_model = mujoco.MjModel.from_xml_path(str(XML))
        self.home = mujoco.MjData(self._mj_model)
        mujoco.mj_resetDataKeyframe(self._mj_model, self.home, 0)
        mujoco.mj_forward(self._mj_model, self.home)
        self.rest = jp.asarray(self.home.qpos[7:])
        ids = self._mj_model.actuator_trnid[:, 0]
        self.ranges = jp.asarray(self._mj_model.jnt_range[ids])
        self.force_limit = jp.asarray(self._mj_model.actuator_forcerange[:, 1])
        self.pelvis = self._mj_model.body("pelvis_body").id
        self.torso = self._mj_model.body("torso_body").id
        self.feet = np.array([self._mj_model.body(f"{side}_foot_body").id for side in ("l", "r")])
        self.sole_centers = jp.asarray([[x, y, -.065] for x in (-.07, .12) for y in (-.025, .025)])
        self._mjx_model = mjx.put_model(self._mj_model, impl="warp")
        self.template = mjx.put_data(self._mj_model, self.home, impl="warp", naconmax=NUM_ENVS * 36, njmax=128)

    @property
    def mj_model(self):
        return self._mj_model

    @property
    def mjx_model(self):
        return self._mjx_model

    @property
    def action_size(self):
        return 23

    @property
    def observation_size(self):
        return OBS_SIZE

    @property
    def xml_path(self):
        return str(XML)

    def _obs(self, q, v, xmat, info):
        rot = xmat[self.pelvis]
        local_v = rot.T @ v[:3]
        ang_v = v[3:6]
        gravity = -rot[2]
        cmd = jp.stack((info["vx_cmd"], info["jump_cmd"], info["post_jump"]))
        phase = info["step"] * (2.0 * jp.pi * DT)
        return jp.concatenate((
            local_v, ang_v * .25, gravity, q[7:] - self.rest, v[6:] * .08,
            info["previous"], cmd, jp.stack((jp.sin(phase), jp.cos(phase))),
        ))

    def _sole_height(self, xpos, xmat):
        centers_z = xpos[self.feet, 2, None] + xmat[self.feet, 2] @ self.sole_centers.T
        return jp.min(centers_z, axis=-1) - .025

    def reset(self, rng):
        k1, k2 = jax.random.split(rng)
        vx_cmd = jax.random.uniform(k1, (), minval=0.0, maxval=2.8)
        trigger_step = jax.random.randint(k2, (), 40, 80)
        info = {
            "step": jp.int32(0),
            "vx_cmd": vx_cmd,
            "trigger_step": trigger_step,
            "jump_cmd": jp.array(0.0),
            "post_jump": jp.array(0.0),
            "max_rise": jp.array(0.0),
            "both_airborne": jp.array(0.0),
            "landed_ticks": jp.int32(0),
            "previous": jp.zeros(23),
        }
        data = self.template
        obs = self._obs(data.qpos, data.qvel, data.xmat.reshape((-1, 3, 3)), info)
        metrics = {
            "rise_m": jp.array(0.0),
            "airborne": jp.array(0.0),
            "fall": jp.array(0.0),
            "nonfinite": jp.array(0.0),
        }
        return mjx_env.State(data, obs, jp.array(0.0), jp.array(0.0), metrics, info)

    def step(self, state, action):
        info = state.info
        action = 0.80 * jp.clip(action, -1.0, 1.0) + 0.20 * info["previous"]
        q_ref = skill_pose("jump", info["step"], info["trigger_step"], DT)
        target = jp.clip(q_ref + jump_scale(info["step"], info["trigger_step"]) * action, self.ranges[:, 0], self.ranges[:, 1])

        def substep(frame, _):
            return mjx.step(self.mjx_model, frame.replace(ctrl=target)), None

        data = jax.lax.scan(substep, state.data, None, length=SUBSTEPS)[0]
        q, v = data.qpos, data.qvel
        xmat = data.xmat.reshape((-1, 3, 3))
        rot = xmat[self.pelvis]
        local_v = rot.T @ v[:3]
        gravity = -rot[2]
        torso_up = xmat[self.torso, 2, 2]
        upright = jp.clip(-gravity[2], 0.0, 1.0)

        clearance = self._sole_height(data.xpos, xmat)
        contact = clearance <= 0.025
        both_air = jp.all(~contact).astype(jp.float32)
        both_ground = jp.all(contact).astype(jp.float32)

        step_idx = info["step"] + 1
        in_jump_win, after_jump = jump_signals(step_idx, info["trigger_step"])
        jump_cmd = in_jump_win.astype(jp.float32)
        post_jump = after_jump.astype(jp.float32)

        rise = jp.maximum(0.0, q[2] - HOME_PELVIS_Z)
        max_rise = jp.maximum(info["max_rise"], rise * jump_cmd * both_air)
        ever_air = jp.maximum(info["both_airborne"], both_air * jump_cmd)
        landed_ticks = jp.where((info["landed_ticks"] > 0) | ((max_rise >= .55) & (both_ground > .5)),
                                info["landed_ticks"] + 1, 0)

        finite = jp.all(jp.isfinite(q)) & jp.all(jp.isfinite(v)) & jp.all(jp.isfinite(data.actuator_force))
        fallen = (q[2] < 0.52) | (torso_up < 0.45) | (upright < 0.40)
        done = (~finite | fallen).astype(jp.float32)

        # A narrow Gaussian alone gives almost no signal from rest at 2+ m/s.
        approaching = info["step"] < info["trigger_step"]
        error = v[0] - info["vx_cmd"]
        approach_rew = approaching * (7. * jp.exp(-error**2 / .35)
                        + 6. * (1. - jp.minimum(jp.abs(error), 3.) / 3.)
                        - .6 * jp.minimum(v[1]**2, 4.))
        age = step_idx - info["trigger_step"]
        # Load knees and swing arms behind the torso before triple extension.
        load_pose = jp.mean(q[jp.array([21,27])]) + jp.min(q[jp.array([12,16])])
        extension = jp.mean(v[jp.array([19,25])] - v[jp.array([20,26])] + v[jp.array([21,27])])
        jump_rew = in_jump_win.astype(jp.float32) * (
            5. * self.jump_weight * jp.clip(rise / 0.55, 0.0, 1.3) * both_air
            + 2.5 * both_air
            + ((age >= 6) & (age <= 13)) * jp.clip(load_pose, 0., 3.)
            + ((age >= 14) & (age <= 23)) * jp.clip(extension, 0., 15.) * .3
            + 9.0 * jp.clip(v[2], 0., 4.2) * (step_idx <= info["trigger_step"] + 26)
            + 300. * (max_rise - info["max_rise"])
            + 12. * (rise >= .55) * both_air
        )
        land_rew = post_jump * (
            2.2 * both_ground
            + 1.8 * jp.exp(-jp.sum(local_v[:2] ** 2) / 0.25)
            + 1.5 * jp.clip(max_rise / 0.55, 0.0, 1.0)
        )
        reward = (
            jp.where(approaching, .05, .65 - .55 * jump_cmd) * imitation(q, q_ref)
            + .60
            + approach_rew
            + 100. * ((landed_ticks == 101) & ~fallen)
            + jump_rew
            + land_rew
            - 2.0 * (1.0 - upright)
            - 1.2 * (1.0 - torso_up)
            - 0.15 * jp.mean(jp.square(action - info["previous"]))
            - 0.08 * jp.mean(jp.square(data.actuator_force / self.force_limit))
            - self.fall_penalty * done
        )

        new_info = {
            "step": step_idx,
            "vx_cmd": info["vx_cmd"],
            "trigger_step": info["trigger_step"],
            "jump_cmd": jump_cmd,
            "post_jump": post_jump,
            "max_rise": max_rise,
            "both_airborne": ever_air,
            "landed_ticks": landed_ticks,
            "previous": action,
        }
        obs = jp.nan_to_num(self._obs(q, v, xmat, new_info))
        metrics = {
            "rise_m": rise,
            "airborne": both_air,
            "fall": fallen.astype(jp.float32),
            "nonfinite": (~finite).astype(jp.float32),
        }
        return state.replace(
            data=data, obs=obs,
            reward=jp.nan_to_num(reward, nan=-5.0, posinf=-5.0, neginf=-5.0),
            done=done, metrics=dict(state.metrics, **metrics), info=dict(state.info, **new_info),
        )
