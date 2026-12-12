"""Stage 1A: command-conditioned humanoid walking with shared CPU/MJX task math."""
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

XML = Path(__file__).resolve().parents[1] / "assets/humanoid_volley_stage1a_v2.xml"
DT = 0.02
SUBSTEPS = 4
EPISODE_LENGTH = 600
COMMAND_LENGTH = 175
RAMP_LENGTH = 25
GAIT_HZ = 1.8
NUM_ENVS = 512
OBS_SIZE = 83
COMMAND_MIN = (-1.0, -1.0, -1.5)
COMMAND_MAX = (2.2, 1.0, 1.5)
SITES = (
    "pelvis", "torso", "head", "l_shoulder", "l_elbow", "l_hand",
    "r_shoulder", "r_elbow", "r_hand", "l_hip", "l_knee", "l_foot",
    "r_hip", "r_knee", "r_foot",
)


def norm(x, axis=None):
    return jp.sqrt(jp.sum(x * x, axis=axis) + 1e-8)


class LocomotionTask:
    def __init__(self, command_curriculum=False):
        self.command_curriculum = command_curriculum
        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.home = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.home, 0)
        mujoco.mj_forward(self.model, self.home)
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
        self.sole_corners = jp.asarray([[x, y, -.09] for x in (-.10, .15) for y in (-.05, .05)])

    @staticmethod
    def arrays(data):
        return (data.qpos, data.qvel, data.xpos, data.xmat.reshape((-1, 3, 3)),
                data.site_xpos, data.actuator_force)

    def sample_command(self, rng):
        rng, mode_key, cmd_key, drill_key = jax.random.split(rng, 4)
        mode = jax.random.uniform(mode_key)
        cmd = jax.random.uniform(cmd_key, (3,), minval=jp.asarray(COMMAND_MIN), maxval=jp.asarray(COMMAND_MAX))
        if self.command_curriculum:
            cmd *= jp.where(jax.random.uniform(drill_key) < .70, .62, 1.)
        # Include stops, turns in place, and straight runs as well as full 3-axis changes.
        cmd = jp.where(mode < .15, jp.zeros(3), cmd)
        cmd = cmd.at[:2].set(jp.where((mode >= .15) & (mode < .25), 0., cmd[:2]))
        cmd = cmd.at[1:].set(jp.where((mode >= .25) & (mode < .50), 0., cmd[1:]))
        return rng, cmd

    def reset_info(self, rng):
        rng, cmd = self.sample_command(rng)
        return {"rng": rng, "command": jp.zeros(3), "start": jp.zeros(3), "target": cmd,
                "phase": jp.array(0.), "step": jp.int32(0), "previous": jp.zeros(23),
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
                               jp.stack((jp.sin(info["phase"]), jp.cos(info["phase"])))))

    def controls(self, action):
        target = self.rest + .50 * jp.clip(action, -1., 1.)
        return jp.clip(target, self.ranges[:, 0], self.ranges[:, 1])

    def sole_height(self, state):
        _, _, positions, axes, _, _ = state
        corners_z = positions[self.feet, 2, None] + axes[self.feet, 2] @ self.sole_corners.T
        return jp.min(corners_z, axis=-1)

    def transition(self, before, state, info, action):
        q, v, _, axes, sites, force = state
        local, angular, gravity = self.frame(state)
        command = info["command"]
        moving = norm(command) > .15
        error = local[:2] - command[:2]
        yaw_error = angular[2] - command[2]
        tracking = jp.exp(-jp.sum(error**2) / .25)
        turning = jp.exp(-(yaw_error**2) / .25)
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
        wave = jp.sin(info["phase"])
        swing = jp.stack((wave, -wave))
        expected_clearance = .085 * jp.maximum(swing, 0.)**1.4
        phase_fit = jp.mean(jp.exp(-((clearance - expected_clearance) / .04)**2))
        support_fit = jp.mean((swing < 0.) == contact)
        separation = (sites[self.sites[0]] - sites[self.sites[1]]) @ axes[self.pelvis, :, 1]
        crossing = jp.maximum(.09 - separation, 0.)
        torso_up = axes[self.torso, 2, 2]
        upright = jp.clip(-gravity[2], 0., 1.)
        height = jp.exp(-((q[2] - .93) / .19)**2)
        finite = jp.all(jp.isfinite(q)) & jp.all(jp.isfinite(v)) & jp.all(jp.isfinite(force))
        fallen = (q[2] < .55) | (torso_up < .48) | (upright < .44)
        done = (~finite | fallen).astype(jp.float32)
        # Broad tracking keeps a gradient when the motion is still far from the narrow target.
        broad = jp.exp(-jp.sum(error**2) / 1.2)
        reward = (
            5.2 * tracking + 1.9 * turning + 2.0 * broad + .02
            + jp.where(moving, .70 * phase_fit + .35 * support_fit + 3.0 * swing_credit, .85 * steady)
            - 1.0 * (1. - upright) - .45 * (1. - torso_up) - .40 * (1. - height)
            - .13 * slip - .08 * drag - 14.0 * crossing**2
            - .18 * jp.mean(jp.square(action - info["previous"]))
            - .10 * jp.mean(jp.square(force / self.force_limit))
            - .14 * jp.mean(jp.square((q[7:] - self.rest)[:11]))
            - .03 * jp.sum(angular[:2]**2)
            - 8.0 * done
        )
        step = info["step"] + 1
        changed = step % COMMAND_LENGTH == 0
        rng, target = jax.lax.cond(changed, lambda: self.sample_command(info["rng"]),
                                   lambda: (info["rng"], info["target"]))
        start = jp.where(changed, command, info["start"])
        blend = jp.minimum(1., (step % COMMAND_LENGTH) / RAMP_LENGTH)
        next_command = start + blend * (target - start)
        phase = jp.mod(info["phase"] + (2. * jp.pi * GAIT_HZ * DT) * moving, 2. * jp.pi)
        info = dict(info, rng=rng, command=next_command, start=start, target=target, phase=phase,
                    step=step, previous=action, air=air, contact=contact, last_foot=last)
        metrics = {"vx_error": jp.abs(error[0]), "vy_error": jp.abs(error[1]), "yaw_error": jp.abs(yaw_error),
                   "nonfinite": (~finite).astype(jp.float32), "fall": fallen.astype(jp.float32),
                   "slip": slip, "airtime": swing_credit}
        return info, jp.nan_to_num(reward, nan=-5., posinf=-5., neginf=-5.), done, jax.tree.map(jp.nan_to_num, metrics)


class LocomotionEnv(mjx_env.MjxEnv):
    def __init__(self, training_shaping=False, command_curriculum=False):
        super().__init__(config_dict.ConfigDict({"ctrl_dt": DT, "sim_dt": .005, "impl": "warp"}))
        self.task = LocomotionTask(command_curriculum=command_curriculum)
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
        return mjx_env.State(data, obs, jp.array(0.), jp.array(0.), metrics, {"task": info})

    def step(self, state, action):
        task = self.task
        action = jp.clip(action, -1., 1.)
        before = task.arrays(state.data)
        data = mjx_env.step(self.mjx_model, state.data, task.controls(action), SUBSTEPS)
        after = task.arrays(data)
        info, reward, done, metrics = task.transition(before, after, state.info["task"], action)
        if self.training_shaping:
            planar_error = metrics["vx_error"]**2 + metrics["vy_error"]**2
            broad_tracking = 1.35 * jp.exp(-planar_error / 1.40)
            command = state.info["task"]["command"]
            planar, angular, _ = task.frame(after)
            pace = jp.sum(planar[:2] * command[:2]) / jp.maximum(norm(command[:2]), .30)
            yaw_progress = angular[2] * jp.clip(command[2], -1., 1.)
            directed = .65 * jp.clip(pace, -1.5, 1.5) + .30 * jp.clip(yaw_progress, -1.5, 1.5)
            reward = reward + broad_tracking + directed - 70.0 * done
        obs = jp.nan_to_num(task.observation(after, info))
        return state.replace(data=data, obs=obs, reward=reward, done=done,
                             metrics=dict(state.metrics, **metrics), info=dict(state.info, task=info))
