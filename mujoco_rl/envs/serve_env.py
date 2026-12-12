"""Stage 2B: physical overhead serve from behind endline (X=-9.2) over net (Z=2.43)."""
from pathlib import Path
from envs.ball_contact import StrikeSurface, SERVE_X, SERVE_Y, SERVE_Z, SERVE_VZ, SERVE_VX
from motions.motion_lib import SERVE_SCALE, imitation, skill_pose

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

XML = Path(__file__).resolve().parents[1] / "assets/humanoid_volley_ball.xml"
DT = 0.02
SUBSTEPS = 4
EPISODE_LENGTH = 200
NUM_ENVS = 512
OBS_SIZE = 87
SERVE_TARGET = jp.array([5.5, 0.0, 0.1])
SITES = (
    "pelvis", "torso", "head", "l_shoulder", "l_elbow", "l_hand",
    "r_shoulder", "r_elbow", "r_hand", "l_hip", "l_knee", "l_foot",
    "r_hip", "r_knee", "r_foot",
)


def _norm(x, axis=None):
    return jp.sqrt(jp.sum(x * x, axis=axis) + 1e-8)


class ServeEnv(mjx_env.MjxEnv):
    def __init__(self, power_weight=1.5, inbounds_weight=40.0, fall_penalty=50.0):
        super().__init__(config_dict.ConfigDict({"ctrl_dt": DT, "sim_dt": .005, "impl": "warp"}))
        self.power_weight = float(power_weight)
        self.inbounds_weight = float(inbounds_weight)
        self.fall_penalty = abs(float(fall_penalty))
        self._mj_model = mujoco.MjModel.from_xml_path(str(XML))
        self.surface = StrikeSurface(self._mj_model, "serve")
        self.home = mujoco.MjData(self._mj_model)
        mujoco.mj_resetDataKeyframe(self._mj_model, self.home, 0)
        mujoco.mj_forward(self._mj_model, self.home)
        self.rest = jp.asarray(self.home.qpos[7:30])
        ids = self._mj_model.actuator_trnid[:, 0]
        self.ranges = jp.asarray(self._mj_model.jnt_range[ids])
        self.force_limit = jp.asarray(self._mj_model.actuator_forcerange[:, 1])
        self.pelvis = self._mj_model.body("pelvis_body").id
        self.torso = self._mj_model.body("torso_body").id
        self.r_arm_sites = np.array([self._mj_model.site(n).id for n in ("r_elbow", "r_hand")])
        self._mjx_model = mjx.put_model(self._mj_model, impl="warp")
        self.template = mjx.put_data(self._mj_model, self.home, impl="warp", naconmax=NUM_ENVS * 44, njmax=128)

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
        ball_rel = rot.T @ (q[30:33] - q[:3])
        ball_v_local = rot.T @ v[29:32]
        target_rel = rot.T @ (SERVE_TARGET - q[30:33])
        return jp.concatenate((
            local_v, ang_v * .25, gravity, q[7:30] - self.rest, v[6:29] * .08,
            info["previous"], ball_rel, ball_v_local * 0.15, target_rel * 0.1,
        ))

    def reset(self, rng):
        k1, k2 = jax.random.split(rng)
        toss_vz = jax.random.uniform(k1, (), minval=SERVE_VZ[0], maxval=SERVE_VZ[1])
        toss_y = jax.random.uniform(k2, (), minval=SERVE_Y[0], maxval=SERVE_Y[1])
        qpos = (
            self.template.qpos
            .at[0:3].set(jp.array([-9.2, 0.0, 0.98]))
            .at[30:33].set(jp.array([SERVE_X, toss_y, SERVE_Z]))
            .at[33:37].set(jp.array([1.0, 0.0, 0.0, 0.0]))
        )
        qvel = self.template.qvel.at[29:32].set(jp.array([SERVE_VX, 0., toss_vz])).at[32:35].set(jp.zeros(3))
        data = self.template.replace(qpos=qpos, qvel=qvel)
        info = {
            "step": jp.int32(0),
            "grounded": jp.array(False),
            "released": jp.array(False),
            "timing": toss_vz,
            "contacted": jp.array(0.0),
            "crossed_net": jp.array(0.0),
            "landed_in": jp.array(0.0),
            "max_speed": jp.array(0.0),
            "previous": jp.zeros(23),
        }
        obs = self._obs(data.qpos, data.qvel, data.xmat.reshape((-1, 3, 3)), info)
        metrics = {
            "contacted": jp.array(0.0),
            "crossed_net": jp.array(0.0),
            "inbounds": jp.array(0.0),
            "fall": jp.array(0.0),
            "nonfinite": jp.array(0.0),
        }
        return mjx_env.State(data, obs, jp.array(0.0), jp.array(0.0), metrics, info)

    def step(self, state, action):
        info = state.info
        action = 0.80 * jp.clip(action, -1.0, 1.0) + 0.20 * info["previous"]
        q_ref = skill_pose("serve", info["step"], info["timing"], DT)
        target = jp.clip(q_ref + SERVE_SCALE * action, self.ranges[:, 0], self.ranges[:, 1])

        def substep(frame, _):
            data = mjx.step(self.mjx_model, frame.replace(ctrl=target))
            return data, (self.surface.overlaps(data), data.qpos[32] <= .105, data.qpos[30:32])

        data, (hits, floor, positions) = jax.lax.scan(substep, state.data, None, length=SUBSTEPS)
        grounded = info["grounded"] | jp.any(floor)
        hits = hits & ~info["grounded"] & (jp.cumsum(floor) == 0)
        touch_now = jp.any(hits).astype(jp.float32)
        q, v = data.qpos, data.qvel
        xmat = data.xmat.reshape((-1, 3, 3))
        rot = xmat[self.pelvis]
        gravity = -rot[2]
        torso_up = xmat[self.torso, 2, 2]
        upright = jp.clip(-gravity[2], 0.0, 1.0)

        ball_pos = q[30:33]
        ball_vel = v[29:32]
        ball_speed = _norm(ball_vel)
        hand_dist = _norm(data.site_xpos[self.r_arm_sites[1]] - ball_pos)
        new_contact = touch_now * (1.0 - info["contacted"])
        contacted = jp.maximum(info["contacted"], touch_now)

        crossed_now = (~grounded & (contacted > 0.5) & (ball_pos[0] > 0.0) & (ball_pos[2] > 2.43) & (jp.abs(ball_pos[1]) <= 4.75)).astype(jp.float32)
        new_cross = crossed_now * (1.0 - info["crossed_net"])
        crossed_net = jp.maximum(info["crossed_net"], crossed_now)

        # Score the first physical impact, even when the ball rebounds within a control tick.
        x, y = positions[jp.argmax(floor)]
        first_floor = grounded & ~info["grounded"]
        outside = first_floor & ((x > 9.) | (jp.abs(y) > 4.5))
        new_inbounds = first_floor & (crossed_net > .5) & (x >= 1.) & (x <= 8.8) & (jp.abs(y) <= 4.3)
        landed_in = jp.maximum(info["landed_in"], new_inbounds.astype(jp.float32))

        max_speed = jp.where(contacted > 0.5, jp.maximum(info["max_speed"], ball_speed), info["max_speed"])

        finite = jp.all(jp.isfinite(q)) & jp.all(jp.isfinite(v)) & jp.all(jp.isfinite(data.actuator_force))
        fallen = (q[2] < 0.52) | (torso_up < 0.45) | (upright < 0.40)
        done = (~finite | fallen).astype(jp.float32)

        reach_rew = (1. - info["contacted"]) * (((info["step"] + 1) * DT) < .9) * 4. * jp.exp(-hand_dist / .32)
        vx = ball_vel[0]
        flight = -ball_pos[0] / jp.maximum(vx, .5)
        net_z = ball_pos[2] + ball_vel[2]*flight - 4.905*flight**2
        # Shape once on separation, not per flight tick (which rewards long lobs).
        released = (contacted > .5) & ~grounded & ~hits[-1] & ~info["released"]
        land_t = (ball_vel[2] + jp.sqrt(jp.maximum(0., ball_vel[2]**2 + 19.62*(ball_pos[2]-.105))))/9.81
        landing = ball_pos[:2] + land_t * ball_vel[:2]
        offset = jp.abs(landing - jp.array([5., 0.]))
        miss = jp.maximum(offset - jp.array([3., 3.8]), 0.)
        fit = .6 * jp.exp(-jp.sum(miss**2)/12.) + .4 * jp.exp(-jp.sum(offset**2)/24.)
        clearance = jax.nn.sigmoid(4. * (net_z - 2.65)) * (vx > 0.)
        speed_fit = jp.clip(1. - jp.maximum(jp.abs(ball_speed - 12.) - 2., 0.) / .5, 0., 1.)
        strike_rew = (
            30. * new_contact + 15. * new_cross
            + released * (85. * fit * clearance + 15. * clearance
                          + self.power_weight * speed_fit - 3. * jp.maximum(ball_speed - 14.5, 0.))
            + self.inbounds_weight * new_inbounds - 20. * outside
        )
        reward = (
            .05 * imitation(q, q_ref)
            + .025
            + reach_rew
            + strike_rew
            - 2.0 * (1.0 - upright)
            - 1.2 * (1.0 - torso_up)
            - 0.12 * jp.mean(jp.square(action - info["previous"]))
            - 0.06 * jp.mean(jp.square(data.actuator_force / self.force_limit))
            - self.fall_penalty * done
        )

        new_info = {
            "step": info["step"] + 1,
            "grounded": grounded,
            "released": info["released"] | released,
            "timing": info["timing"],
            "contacted": contacted,
            "crossed_net": crossed_net,
            "landed_in": landed_in,
            "max_speed": max_speed,
            "previous": action,
        }
        obs = jp.nan_to_num(self._obs(q, v, xmat, new_info))
        metrics = {
            "contacted": contacted,
            "crossed_net": crossed_net,
            "inbounds": landed_in,
            "fall": fallen.astype(jp.float32),
            "nonfinite": (~finite).astype(jp.float32),
        }
        return state.replace(
            data=data, obs=obs,
            reward=jp.nan_to_num(reward, nan=-5.0, posinf=-5.0, neginf=-5.0),
            done=done, metrics=dict(state.metrics, **metrics), info=dict(state.info, **new_info),
        )
