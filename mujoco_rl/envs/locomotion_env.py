"""Stage 1A: command-conditioned humanoid walking with shared CPU/MJX task math."""
from pathlib import Path

import jax
from motions.motion_lib import walk_omni

import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

XML = Path(__file__).resolve().parents[1] / "assets/humanoid_volley.xml"
DT = 0.02
SUBSTEPS = 4
EPISODE_LENGTH = 600
COMMAND_LENGTH = 150
RAMP_LENGTH = 12
NUM_ENVS = 512
OBS_SIZE = 83
COMMAND_MIN = (-1.2, -1.8, -2.)
COMMAND_MAX = (2.5, 1.8, 2.)
SITES = (
    "pelvis", "torso", "head", "l_shoulder", "l_elbow", "l_hand",
    "r_shoulder", "r_elbow", "r_hand", "l_hip", "l_knee", "l_foot",
    "r_hip", "r_knee", "r_foot",
)


def norm(x, axis=None):
    return jp.sqrt(jp.sum(x * x, axis=axis) + 1e-8)


class LocomotionTask:
    def __init__(self, command_curriculum=False, alive_weight=1.75, fall_penalty=50.0, ankle_scale=1., tracking_scale=1.0):
        self.command_curriculum = command_curriculum
        self.alive_weight = float(alive_weight)
        self.fall_penalty = abs(float(fall_penalty))
        self.ankle_scale = float(ankle_scale)
        self.tracking_scale = float(tracking_scale)
        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.home = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.home, 0)
        mujoco.mj_forward(self.model, self.home)
        self.action_scale = jp.array([.15]*11 + [.35]*12)
        self.rest = jp.asarray(self.home.qpos[7:])
        ids = self.model.actuator_trnid[:, 0]
        if not np.array_equal(self.model.jnt_qposadr[ids], np.arange(7, 30)):
            raise ValueError("Actuator order must match hinge positions")
        self.ranges = jp.asarray(self.model.jnt_range[ids])
        self.force_limit = jp.asarray(self.model.actuator_forcerange[:, 1])
        self.pelvis = self.model.body("pelvis_body").id
        self.torso = self.model.body("torso_body").id
        self.feet = np.array([self.model.body(f"{side}_foot_body").id for side in ("l", "r")])
        self.sites = np.array([self.model.site(f"{side}_foot").id for side in ("l", "r")])
        self.sole_centers = jp.asarray([[x, y, -.065] for x in (-.07, .12) for y in (-.025, .025)])
        self.ankles = np.array([self.model.actuator(f"pd_{side}_ankle_{axis}").id
                                for side in ("l", "r") for axis in ("pitch", "roll")])
        if self.ankle_scale != 1.0:
            self.model.actuator_biasprm[self.ankles, 2] *= self.ankle_scale
        # Reduce explicit velocity feedback at 200 Hz, not the physical torque limits.

        self.ankle_kp = jp.asarray(self.model.actuator_gainprm[self.ankles, 0])
        self.ankle_kv = jp.asarray(-self.model.actuator_biasprm[self.ankles, 2])

    @staticmethod
    def arrays(data):
        return (data.qpos, data.qvel, data.xpos, data.xmat.reshape((-1, 3, 3)),
                data.site_xpos, data.actuator_force)

    def sample_command(self, rng):
        rng, mode_key, cmd_key, drill_key = jax.random.split(rng, 4)
        mode = jax.random.uniform(mode_key)
        cmd = jax.random.uniform(cmd_key, (3,), minval=jp.asarray(COMMAND_MIN), maxval=jp.asarray(COMMAND_MAX))
        side = jp.where(jax.random.bernoulli(drill_key), 1., -1.)
        shuffle = jp.array([0., side*(.7 + .6*jp.abs(cmd[1])), 0.])
        pivot = jp.array([.4, 0., side*2.])
        cmd = jp.where(mode < .35, shuffle, jp.where(mode < .55, pivot, cmd))
        cmd = jp.where(mode < .10, jp.zeros(3), cmd)
        return rng, cmd

    def reset_info(self, rng):
        rng, cmd = self.sample_command(rng)
        return {"rng": rng, "command": jp.zeros(3), "start": jp.zeros(3), "target": cmd,
                "step": jp.int32(0), "previous": jp.zeros(23),
                "air": jp.zeros(2), "contact": jp.ones(2, dtype=bool), "last_foot": jp.int32(-1)}

    def frame(self, state):
        _, v, _, matrices, _, _ = state
        rotation = matrices[self.pelvis]
        return rotation.T @ v[:3], v[3:6], -rotation[2]

    def observation(self, state, info):
        q, v, *_ = state
        local, angular, gravity = self.frame(state)
        return jp.concatenate((local, angular * .25, gravity, q[7:] - self.rest, v[6:] * .08,
                               info["previous"], info["command"],
                               state[3][self.pelvis, :2, 0]))

    @staticmethod
    def smooth_action(action, previous):
        return .80 * jp.clip(action, -1., 1.) + .20 * previous

    def controls(self, action, info):
        ref = walk_omni(info["step"]*.033, *info["command"][:2])
        return jp.clip(ref + self.action_scale * jp.clip(action,-1.,1.), self.ranges[:, 0], self.ranges[:, 1])

    def sole_height(self, state):
        _, _, positions, axes, _, _ = state
        centers_z = positions[self.feet, 2, None] + axes[self.feet, 2] @ self.sole_centers.T
        return jp.min(centers_z, axis=-1) - .025

    def transition(self, before, state, info, action):
        q, v, _, axes, sites, force = state
        local, angular, gravity = self.frame(state)
        command = info["command"]
        moving = norm(command) > .15
        error = local[:2] - command[:2]
        yaw_error = angular[2] - command[2]
        tracking = jp.exp(-jp.sum(error**2) / .25)
        turning = jp.exp(-(yaw_error**2) / .32)
        clearance = self.sole_height(state)
        contact = clearance <= .022
        touchdown = contact & ~info["contact"]
        airtime = info["air"] + DT
        alternates = jp.arange(2) != info["last_foot"]
        swing_credit = jp.sum(touchdown * alternates * jp.clip(airtime - .12, 0., .23))
        air = jp.where(contact, 0., airtime)
        last = jp.where(touchdown[0] ^ touchdown[1], jp.argmax(touchdown).astype(jp.int32), info["last_foot"])
        foot_velocity = (sites[self.sites, :2] - before[4][self.sites, :2]) / DT
        foot_speed = norm(foot_velocity, axis=1)
        slip = jp.sum(contact * jp.square(jp.minimum(foot_speed, 4.)))
        drag = jp.sum(~contact * (clearance < .055) * jp.minimum(foot_speed, 4.))
        steady = jp.all(contact) * jp.exp(-2.5 * jp.sum(local[:2]**2) - angular[2]**2)
        separation = (sites[self.sites[0]] - sites[self.sites[1]]) @ axes[self.pelvis, :, 1]
        crossing = jp.maximum(.09 - separation, 0.)
        torso_up = axes[self.torso, 2, 2]
        upright = jp.clip(-gravity[2], 0., 1.)
        height = jp.exp(-((q[2] - .965) / .075)**2)
        width_cost = jp.square(jp.clip((separation - .18) / .15, -2., 2.))
        lean_cost = 1. - jp.exp(-10. * (1. - torso_up))
        heel_strike = jp.sum(touchdown * jp.clip(axes[self.feet, 2, 0] / .13, 0., 1.))
        finite = jp.all(jp.isfinite(q)) & jp.all(jp.isfinite(v)) & jp.all(jp.isfinite(force))
        fallen = (q[2] < .55) | (torso_up < .48) | (upright < .44)
        done = (~finite | fallen).astype(jp.float32)
        # Broad tracking keeps a gradient when the motion is still far from the narrow target.
        broad = jp.exp(-jp.sum(error**2) / 1.2)
        stalled = (norm(command[:2]) >= .3) & (norm(local[:2]) < .25)
        shuffle = (jp.abs(command[1]) > .3) & (jp.abs(command[2]) < .01)
        facing = shuffle * jp.exp(-4. * (1.-axes[self.pelvis,0,0]))
        usage = jp.abs(force[self.ankles] / self.force_limit[self.ankles])
        ankle_cost = jp.mean(.6 * usage**2 + 3. * jp.maximum((usage - .75) / .25, 0.)**2)
        alive = jp.where(stalled, 0., self.alive_weight)
        reward = (
            7. * self.tracking_scale * tracking + 2. * facing + 3.2 * turning - .45 * jp.minimum(yaw_error**2, 4.) - ankle_cost + .55 * broad + alive
            + jp.where(moving, 3.0 * swing_credit, .85 * steady)
            - 3. * (1. - upright) - 2.5 * lean_cost - 1.5 * (1. - height)
            - 1.25 * width_cost + .65 * moving * heel_strike
            - .13 * slip - .08 * drag - 30. * crossing**2
            - .18 * jp.mean(jp.square(action - info["previous"]))
            - .10 * jp.mean(jp.square(force / self.force_limit))
            - .14 * jp.mean(jp.square((q[7:] - self.rest)[:11]))
            - .03 * jp.sum(angular[:2]**2)
            - self.fall_penalty * done
        )
        step = info["step"] + 1
        changed = step % COMMAND_LENGTH == 0
        rng, target = jax.lax.cond(changed, lambda: self.sample_command(info["rng"]),
                                   lambda: (info["rng"], info["target"]))
        start = jp.where(changed, command, info["start"])
        blend = jp.minimum(1., (step % COMMAND_LENGTH) / RAMP_LENGTH)
        next_command = start + blend * (target - start)
        info = dict(info, rng=rng, command=next_command, start=start, target=target,
                    step=step, previous=action, air=air, contact=contact, last_foot=last)
        metrics = {"vx_error": jp.abs(error[0]), "vy_error": jp.abs(error[1]), "yaw_error": jp.abs(yaw_error),
                   "nonfinite": (~finite).astype(jp.float32), "fall": fallen.astype(jp.float32),
                   "slip": slip, "airtime": swing_credit}
        return info, jp.nan_to_num(reward, nan=-5., posinf=-5., neginf=-5.), done, jax.tree.map(jp.nan_to_num, metrics)


class LocomotionEnv(mjx_env.MjxEnv):
    def __init__(self, training_shaping=False, command_curriculum=False, alive_weight=1.75, fall_penalty=50.0, ankle_scale=1., tracking_scale=1.0):
        super().__init__(config_dict.ConfigDict({"ctrl_dt": DT, "sim_dt": .005, "impl": "warp"}))
        self.task = LocomotionTask(
            command_curriculum=command_curriculum,
            alive_weight=alive_weight,
            fall_penalty=fall_penalty,
            ankle_scale=ankle_scale,
            tracking_scale=tracking_scale,
        )
        self.training_shaping = training_shaping
        self._mj_model = self.task.model
        self._mjx_model = mjx.put_model(self._mj_model, impl="warp")
        self.template = mjx.put_data(self._mj_model, self.task.home, impl="warp", naconmax=NUM_ENVS * 36, njmax=128)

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

    def reset(self, rng):
        task = self.task
        info = task.reset_info(rng)
        data = self.template
        metrics = dict.fromkeys(("vx_error", "vy_error", "yaw_error", "nonfinite", "fall", "slip", "airtime"), jp.array(0.))
        obs = task.observation(task.arrays(data), info)
        key = jax.random.fold_in(rng, 3)
        next_push = jax.random.randint(key, (), 150, 201)
        return mjx_env.State(data, obs, jp.array(0.), jp.array(0.), metrics,
                             {"task": info, "push_key": key, "next_push": next_push})

    def step(self, state, action):
        task = self.task
        action = task.smooth_action(action, state.info["task"]["previous"])
        data = state.data
        push_key = state.info["push_key"]
        next_push = state.info["next_push"]
        before = task.arrays(data)

        def substep(frame, _):
            ctrl = task.controls(action, state.info["task"])
            return mjx.step(self.mjx_model, frame.replace(ctrl=ctrl)), None

        data = jax.lax.scan(substep, data, None, length=SUBSTEPS)[0]
        after = task.arrays(data)
        info, reward, done, metrics = task.transition(before, after, state.info["task"], action)
        if self.training_shaping:
            planar_error = metrics["vx_error"]**2 + metrics["vy_error"]**2
            broad_tracking = .35 * jp.exp(-planar_error / 1.40)
            command = state.info["task"]["command"]
            planar, angular, _ = task.frame(after)
            pace = jp.sum(planar[:2] * command[:2]) / jp.maximum(norm(command[:2]), .30)
            yaw_progress = angular[2] * jp.clip(command[2], -1., 1.)
            directed = .65 * jp.clip(pace, -1.5, 1.5) + .30 * jp.clip(yaw_progress, -1.5, 1.5)
            reward = reward + broad_tracking + directed - 25.0 * done
        obs = jp.nan_to_num(task.observation(after, info))
        return state.replace(data=data, obs=obs, reward=reward, done=done,
                             metrics=dict(state.metrics, **metrics),
                             info=dict(state.info, task=info, push_key=push_key, next_push=next_push))
