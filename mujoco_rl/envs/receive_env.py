"""Stage 2A: physical forearm volleyball receive toward setter target zone."""
from pathlib import Path
from envs.ball_contact import StrikeSurface, RECEIVE_T
from motions.motion_lib import RESIDUAL_SCALE, imitation, receive_ref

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
SETTER_TARGET = jp.array([-1.0, 1.0, 2.6])
SITES = (
    "pelvis", "torso", "head", "l_shoulder", "l_elbow", "l_hand",
    "r_shoulder", "r_elbow", "r_hand", "l_hip", "l_knee", "l_foot",
    "r_hip", "r_knee", "r_foot",
)


def ideal_exit(position, xp=jp):
    # Resolve the descending branch through the setter at 2.6 m.
    vz = xp.sqrt(19.62 * xp.maximum(4.2 - position[2], 0.))
    t = (vz + xp.sqrt(19.62 * (4.2 - 2.6))) / 9.81
    return xp.stack(((-1. - position[0])/t, (1. - position[1])/t, vz))


def _norm(x, axis=None):
    return jp.sqrt(jp.sum(x * x, axis=axis) + 1e-8)


class ReceiveEnv(mjx_env.MjxEnv):
    def __init__(self, contact_weight=8.0, target_weight=12.0, fall_penalty=50.0, offset=0, budget=60_000_000, mixed=True, *, impl="warp"):
        self.mixed = mixed
        self.offset, self.budget = offset, budget
        super().__init__(config_dict.ConfigDict({"ctrl_dt": DT, "sim_dt": .005, "impl": impl}))
        self.contact_weight = float(contact_weight)
        self.target_weight = float(target_weight)
        self.fall_penalty = abs(float(fall_penalty))
        self._mj_model = mujoco.MjModel.from_xml_path(str(XML))
        self.surface = StrikeSurface(self._mj_model, "receive")
        self.palms = StrikeSurface(self._mj_model, "palms")
        self.home = mujoco.MjData(self._mj_model)
        mujoco.mj_resetDataKeyframe(self._mj_model, self.home, 0)
        mujoco.mj_forward(self._mj_model, self.home)
        self.rest = jp.asarray(self.home.qpos[7:30])
        ids = self._mj_model.actuator_trnid[:, 0]
        self.ranges = jp.asarray(self._mj_model.jnt_range[ids])
        self.force_limit = jp.asarray(self._mj_model.actuator_forcerange[:, 1])
        self.pelvis = self._mj_model.body("pelvis_body").id
        self.torso = self._mj_model.body("torso_body").id
        self.ball_body = self._mj_model.body("ball_body").id
        self.arm_sites = np.array([
            self._mj_model.site(n).id for n in ("l_elbow", "l_hand", "r_elbow", "r_hand")
        ])
        self._mjx_model = mjx.put_model(self._mj_model, impl=impl)
        self.template = mjx.put_data(self._mj_model, self.home, impl=impl, naconmax=NUM_ENVS * 44, njmax=128)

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
        target_rel = rot.T @ (SETTER_TARGET - q[30:33])
        return jp.concatenate((
            local_v, ang_v * .25, gravity, q[7:30] - self.rest, v[6:29] * .08,
            info["previous"], ball_rel, ball_v_local * 0.2, target_rel * 0.25,
        ))

    def radius(self, steps):
        if self.mixed:
            return jp.float32(1.)  # mixed draws are already at final scale
        return .8 + jp.clip((self.offset + steps) / self.budget, 0., 1.)

    def rescale_reset(self, qpos, qvel, xmat, info, done, steps):
        # Auto-reset draws at radius(0). Change only newly reset trajectories.
        scale = jp.where(done, self.radius(steps) / self.radius(0), 1.)
        x = -5. + (qpos[30] + 5. - 2.4) * scale
        y = qpos[31] * scale / 1.2
        q = qpos.at[30].set(jp.where(done, x + 2.4, qpos[30])).at[31].multiply(scale)
        v = qvel.at[30].multiply(scale)
        ideal = jp.where(done, ideal_exit(jp.array([x, y, .95])), info["ideal"])
        obs = self._obs(q, v, xmat.reshape((-1, 3, 3)), info)
        return q, v, ideal, obs

    def reset(self, rng):
        k1, k2, k3, mix = jax.random.split(rng, 4)
        # Uniform area in the forward half disk at interception height.
        radius = jp.where(jax.random.bernoulli(mix, .6), .8, 1.8) if self.mixed else self.radius(0)
        r = jp.sqrt(jax.random.uniform(k1)) * radius
        angle = jax.random.uniform(k2, (), minval=-jp.pi/2, maxval=jp.pi/2)
        land_x, land_y = -5. + r * jp.cos(angle), r * jp.sin(angle)
        t_flight = jax.random.uniform(k3, (), minval=RECEIVE_T[0], maxval=RECEIVE_T[1])
        spawn_pos = jp.array([land_x + 2.4, land_y * 1.2, 2.3])
        land_pos = jp.array([land_x, land_y, 0.95])
        vx = (land_pos[0] - spawn_pos[0]) / t_flight
        vy = (land_pos[1] - spawn_pos[1]) / t_flight
        vz = (land_pos[2] - spawn_pos[2] + 0.5 * 9.81 * t_flight * t_flight) / t_flight

        qpos = self.template.qpos.at[0].set(-5.).at[30:33].set(spawn_pos).at[33:37].set(jp.array([1.0, 0.0, 0.0, 0.0]))
        qvel = self.template.qvel.at[29:32].set(jp.array([vx, vy, vz])).at[32:35].set(jp.zeros(3))
        data = self.template.replace(qpos=qpos, qvel=qvel)
        info = {
            "step": jp.int32(0),
            "grounded": jp.array(False),
            "touch_ticks": jp.int32(0),
            "released": jp.array(False),
            "rebound": jp.array(False),
            "timing": t_flight,
            "ideal": ideal_exit(land_pos),
            "contacted": jp.array(0.0),
            "max_ball_z": jp.array(0.0),
            "best_target_dist": jp.array(10.0),
            "previous": jp.zeros(23),
        }
        obs = self._obs(data.qpos, data.qvel, data.xmat.reshape((-1, 3, 3)), info)
        metrics = {
            "contacted": jp.array(0.0),
            "valid_receive": jp.array(0.0),
            "fall": jp.array(0.0),
            "nonfinite": jp.array(0.0),
        }
        return mjx_env.State(data, obs, jp.array(0.0), jp.array(0.0), metrics, info)

    def step(self, state, action):
        info = state.info
        action = 0.80 * jp.clip(action, -1.0, 1.0) + 0.20 * info["previous"]
        q_ref = receive_ref(info["step"], info["timing"], state.data.qpos, state.data.qvel,
                            state.data.xmat.reshape((-1,3,3))[self.pelvis], info["contacted"]>.5)
        target = jp.clip(q_ref + RESIDUAL_SCALE * action, self.ranges[:, 0], self.ranges[:, 1])

        def substep(frame, _):
            data = mjx.step(self.mjx_model, frame.replace(ctrl=target))
            return data, (self.surface.overlaps(data), self.palms.overlaps(data), data.qpos[32] <= .105, data.qvel[29:32], data.qpos[30:33])

        data, (hits, palms, floor, velocities, positions) = jax.lax.scan(substep, state.data, None, length=SUBSTEPS)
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
        arm_pts = data.site_xpos[self.arm_sites]
        l_mid = 0.5 * (arm_pts[0] + arm_pts[1])
        r_mid = 0.5 * (arm_pts[2] + arm_pts[3])
        mid = (l_mid + r_mid) * .5
        # Nearest point on either forearm, including off-centre catches.
        elbows = arm_pts[::2]
        segments = arm_pts[1::2] - elbows
        u = jp.clip(jp.sum((ball_pos-elbows)*segments, axis=1) /
                    (jp.sum(segments**2, axis=1)+1e-8), 0., 1.)
        arm_dist = _norm(elbows + u[:,None]*segments - ball_pos, axis=1).min()
        new_contact_event = touch_now * (1.0 - info["contacted"])
        contacted = jp.maximum(info["contacted"], touch_now)

        # The first substep clear of the forearm determines rebound velocity.
        # Palm-only shots never score. Count continued support on either palm
        # after the forearm strike until the ball fully separates.
        active = (info["contacted"] > .5) | (jp.cumsum(hits) > 0)
        supported = hits | (palms & active & ~info["grounded"] & (jp.cumsum(floor) == 0))
        held = info["touch_ticks"] + jp.cumsum(supported)
        ticks = held[-1]
        clear = (held > 0) & ~supported & ~info["released"]
        first = jp.argmax(clear)
        released = info["released"] | jp.any(clear)
        quick = jp.any(clear) & (held[first] <= 6) & (velocities[first, 2] > 1.5)
        rebound = (info["rebound"] | quick) & (ticks <= 6)
        live = rebound & ~grounded

        # Track the incoming ball only until its first pass.
        remaining = jp.maximum(info["timing"] - ((info["step"] + 1) * DT), 0.)
        intercept = ball_pos[:2] + remaining * ball_vel[:2]
        near = jp.exp(-arm_dist / .5)
        gap = _norm(mid[:2] - intercept)
        align = jp.exp(-gap / .65)
        # Reward closing horizontal distance even beyond the narrow contact zone.
        progress = _norm(state.data.qpos[:2]-intercept) - _norm(q[:2]-intercept)
        approach_rew = (1. - info["contacted"]) * (((info["step"] + 1) * DT) < info["timing"] + .1) * (
            18. * near + 4. * align + 25. * progress)
        max_ball_z = jp.where(live, jp.maximum(info["max_ball_z"], ball_pos[2]), info["max_ball_z"])
        target_dist = _norm(ball_pos - SETTER_TARGET)
        best_target_dist = jp.where(live & (ball_vel[2] < 0.), jp.minimum(info["best_target_dist"], target_dist), info["best_target_dist"])

        ideal = jp.where(new_contact_event > 0., ideal_exit(positions[jp.argmax(hits)]), info["ideal"])
        error2 = jp.sum((velocities[first] - ideal)**2)
        exit_fit = quick * (200. * jp.exp(-error2 / 4.) + 40. * jp.exp(-error2 / 30.))
        # The impulse should be normal to both forearms.
        impulse = ideal - state.data.qvel[29:32]
        normal = jp.cross(.5 * (arm_pts[1]-arm_pts[0]+arm_pts[3]-arm_pts[2]), l_mid-r_mid)
        alignment = jp.square(jp.dot(normal,impulse) / (_norm(normal)*_norm(impulse)))
        straight = jp.exp(-jp.sum(q[jp.array([13,17])]**2)/.18)
        platform = (1.-info["contacted"]) * near * (3.*alignment + 2.*straight)
        descending = live & (ball_vel[2] < 0.)
        arrival = descending * jp.exp(-target_dist**2 / 2.25) * self.target_weight

        finite = jp.all(jp.isfinite(q)) & jp.all(jp.isfinite(v)) & jp.all(jp.isfinite(data.actuator_force))
        fallen = (q[2] < 0.52) | (torso_up < 0.45) | (upright < 0.40)
        done = (~finite | fallen).astype(jp.float32)

        reward = (
            .09 * imitation(q, q_ref)
            + .05
            + approach_rew + self.contact_weight * 5. * new_contact_event
            + platform + exit_fit + arrival
            + 8. * quick
            - 6. * jp.sum(supported & (held > 6))
            - 2.0 * (1.0 - upright)
            - 1.2 * (1.0 - torso_up)
            - 0.12 * jp.mean(jp.square(action - info["previous"]))
            - 0.06 * jp.mean(jp.square(data.actuator_force / self.force_limit))
            - self.fall_penalty * done
        )

        valid_receive = (rebound & (max_ball_z >= 2.2) & (best_target_dist <= 1.5)).astype(jp.float32)
        new_info = {
            "step": info["step"] + 1,
            "grounded": grounded,
            "touch_ticks": ticks,
            "released": released,
            "rebound": rebound,
            "timing": info["timing"],
            "ideal": ideal,
            "contacted": contacted,
            "max_ball_z": max_ball_z,
            "best_target_dist": best_target_dist,
            "previous": action,
        }
        obs = jp.nan_to_num(self._obs(q, v, xmat, new_info))
        metrics = {
            "contacted": contacted,
            "valid_receive": valid_receive,
            "fall": fallen.astype(jp.float32),
            "nonfinite": (~finite).astype(jp.float32),
        }
        return state.replace(
            data=data, obs=obs,
            reward=jp.nan_to_num(reward, nan=-5.0, posinf=-5.0, neginf=-5.0),
            done=done, metrics=dict(state.metrics, **metrics), info=dict(state.info, **new_info),
        )
