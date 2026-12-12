"""Volleyball locomotion task with shared MJX training and native MuJoCo scoring."""
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

XML = Path(__file__).resolve().parents[1] / "assets" / "humanoid_volley_stage1.xml"
DT = 0.02
SUBSTEPS = 4
EPISODE_LENGTH = 600
SITES = (
    "pelvis", "torso", "head", "l_shoulder", "l_elbow", "l_hand",
    "r_shoulder", "r_elbow", "r_hand", "l_hip", "l_knee", "l_foot",
    "r_hip", "r_knee", "r_foot",
)


def safe_norm(vector):
    return jp.sqrt(jp.sum(jp.square(vector)) + 1e-8)


def local_xy(vector, yaw):
    c, s = jp.cos(yaw), jp.sin(yaw)
    return jp.stack((c * vector[0] + s * vector[1], -s * vector[0] + c * vector[1]))


class LocomotionTask:
    def __init__(self, refinement=False):
        self.refinement = refinement
        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.home = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.home, 0)
        mujoco.mj_forward(self.model, self.home)
        self.torso = self.model.body("torso_body").id
        self.feet = np.array([self.model.site(f"{side}_foot").id for side in ("l", "r")])
        ids = self.model.actuator_trnid[:, 0]
        self.ranges = jp.array(self.model.jnt_range[ids])
        self.indices = {self.model.joint(int(index)).name: i for i, index in enumerate(ids)}
        self.force_limit = jp.array(self.model.actuator_forcerange[:, 1])
        self.scale = jp.array([
            0.30 if "waist" in name else 0.65 if "shoulder" in name
            else 0.55 if "elbow" in name else (0.37 if refinement else 0.46)
            for name in self.indices
        ])

    def command(self, key, root):
        key, rng = jax.random.split(key)
        samples = jax.random.uniform(rng, (7,))
        jump = samples[0] < 0.32
        stand = samples[1] < 0.18
        theta = 2 * jp.pi * samples[2]
        radius = 0.9 + 4.1 * samples[3]
        shift = radius * jp.stack((jp.cos(theta), jp.sin(theta)))
        target = jp.clip(root[:2] + shift, jp.array([-8.5, -4.2]), jp.array([8.5, 4.2]))
        return {
            "rng": key, "target": jp.where(jump | stand, root[:2], target),
            "facing": (samples[4] * 2 - 1) * jp.pi,
            "jump": jump, "age": jp.int32(0), "duration": 150 + jp.int32(51 * samples[5]),
            "phase": 2 * jp.pi * samples[6], "previous": jp.zeros(self.model.nu),
            "peak": root[2], "launch_height": root[2], "airborne": jp.array(False),
        }

    def heading(self, state):
        return jp.arctan2(state[2][self.torso, 3], state[2][self.torso, 0])

    def desired(self, state, info):
        offset = info["target"] - state[0][:2]
        distance = safe_norm(offset)
        speed = jp.minimum(2.75, 1.65 * distance)
        velocity = offset * (speed / distance)
        travel_heading = jp.arctan2(offset[1], offset[0])
        return offset, velocity, jp.where(distance > 0.65, travel_heading, info["facing"])

    def observation(self, state, info):
        q, v, matrices, sites, _ = state
        yaw = self.heading(state)
        offset, velocity, heading = self.desired(state, info)
        direction = heading - yaw
        feet = sites[self.feet, 2]
        return jp.concatenate((
            q[2:3], matrices[self.torso, (2, 5, 8)],
            local_xy(v[:2], yaw), v[2:6] * 0.25,
            jp.clip(q[7:], -3, 3), jp.clip(v[6:] * 0.10, -5, 5),
            local_xy(offset, yaw) * 0.20, local_xy(velocity, yaw) * 0.35,
            jp.stack((jp.sin(direction), jp.cos(direction), info["jump"], info["age"] / 200.0,
                      jp.sin(info["phase"]), jp.cos(info["phase"]))),
            feet, info["previous"],
        ))

    def controls(self, state, info, action):
        # A bounded gait reference gives PPO repeatable phases. Every position
        # target, including the legs and waist, has an independent policy residual.
        yaw = self.heading(state)
        _, velocity, heading = self.desired(state, info)
        forward, lateral = local_xy(velocity, yaw)
        speed = jp.minimum(safe_norm(velocity) / 2.75, 1.0)
        age = info["age"]
        crouch = info["jump"] * (age >= (12 if self.refinement else 14)) * (age < 26)
        extend = info["jump"] * (age >= 26) * (age < (37 if self.refinement else 35))
        _, joint_velocity, rotations, _, _ = state
        lean = local_xy(rotations[self.torso, (2, 5)], yaw)
        angular = local_xy(joint_velocity[3:5], yaw)
        pitch_balance = jp.clip(0.62 * lean[0] + 0.13 * angular[1], -.25, .25)
        roll_balance = jp.clip(-0.72 * lean[1] + 0.14 * angular[0], -.25, .25)
        bias = jp.zeros(self.model.nu)
        bias = bias.at[self.indices["waist_pitch"]].set(0.05 * forward + 0.12 * crouch)
        bias = bias.at[self.indices["waist_yaw"]].set(0.11 * jp.sin(heading - yaw))
        if not self.refinement:
            pitch_balance = roll_balance = 0.0
        for index, side in enumerate(("l", "r")):
            phase = info["phase"] + index * jp.pi
            stride = jp.sin(phase)
            swing = jp.maximum(jp.cos(phase), 0.0)
            bend = (0.065 + 0.48 * speed * swing + (1.02 if self.refinement else 0.65) * crouch) * (1.0 - extend)
            pitch = -0.50 * bend - 0.16 * stride * forward + 0.25 * pitch_balance
            bias = bias.at[self.indices[f"{side}_hip_pitch"]].set(pitch)
            bias = bias.at[self.indices[f"{side}_hip_roll"]].set(-0.087 * lateral * stride + 0.18 * roll_balance)
            bias = bias.at[self.indices[f"{side}_knee"]].set(bend)
            bias = bias.at[self.indices[f"{side}_ankle_pitch"]].set(-0.50 * bend - (0.19 if self.refinement else 0.12) * extend + pitch_balance)
            bias = bias.at[self.indices[f"{side}_ankle_roll"]].set(roll_balance)
            bias = bias.at[self.indices[f"{side}_shoulder_pitch"]].set(0.22 * stride * forward - 0.35 * extend)
            bias = bias.at[self.indices[f"{side}_shoulder_roll"]].set(0.08 * (1 - 2 * index))
            bias = bias.at[self.indices[f"{side}_elbow"]].set(0.19)
        return jp.clip(bias + self.scale * jp.clip(action, -1, 1), self.ranges[:, 0], self.ranges[:, 1])

    def transition(self, before, after, info, action):
        q, v, matrices, sites, force = after
        offset, velocity, heading = self.desired(before, info)
        distance = safe_norm(offset)
        closing = (distance - safe_norm(info["target"] - q[:2])) / DT
        upright = jp.clip(matrices[self.torso, 8], 0, 1)
        heading_alignment = jp.cos(heading - self.heading(after))
        velocity_match = jp.exp(-0.6 * jp.sum(jp.square(v[:2] - velocity)))
        still = jp.exp(-2.2 * jp.sum(jp.square(v[:2])) - 0.15 * jp.sum(jp.square(v[3:6])))
        near = jp.exp(-2.5 * distance)
        airborne_now = jp.min(sites[self.feet, 2]) > 0.09
        both_grounded = jp.max(sites[self.feet, 2]) < 0.09
        jump_window = info["jump"] & (info["age"] >= 24) & (info["age"] <= 80)
        launch_height = jp.where(info["age"] == 23, q[2], info["launch_height"])
        height = jp.maximum(q[2] - launch_height, 0.0)
        peak_delta = jp.maximum(q[2] - jp.maximum(info["peak"], launch_height + 0.055), 0)
        landing = jump_window & info["airborne"] & both_grounded
        jump_reward = jump_window * airborne_now * (0.6 + 12.0 * peak_delta + 2.0 * height)
        jump_reward += landing * upright * jp.minimum(info["peak"] - launch_height, 0.40) * 4.0
        finite = jp.all(jp.isfinite(q)) & jp.all(jp.isfinite(v)) & jp.all(jp.isfinite(force))
        fallen = (q[2] < 0.55) | (matrices[self.torso, 8] < 0.23) | (jp.abs(q[0]) > 10.0) | (jp.abs(q[1]) > 5.2)
        done = (~finite | fallen).astype(jp.float32)
        reward = (
            (1.20 * upright**4 if self.refinement else 0.65 * upright**3)
            + (0.55 if self.refinement else 0.65) * velocity_match
            + (0.35 if self.refinement else 0.47) * jp.clip(closing, -2.5, 3.0)
            + near * (0.52 * still + 0.35 * heading_alignment)
            + (1.0 - near) * 0.20 * heading_alignment + jump_reward
            - 0.08 * jp.mean(jp.square(force / self.force_limit))
            - 0.22 * jp.mean(jp.square(action - info["previous"]))
            - 0.055 * jp.mean(jp.square(q[7:]))
            - (0.03 if self.refinement else 0.0) * jp.sum(jp.square(v[3:6]))
            - (9.0 if self.refinement else 3.0) * done
        )
        next_info = dict(info, age=info["age"] + 1, previous=action,
                         phase=jp.mod(info["phase"] + DT * 2 * jp.pi * (1.3 + 0.26 * safe_norm(velocity)), 2 * jp.pi),
                         launch_height=launch_height, peak=jp.maximum(info["peak"], q[2]),
                         airborne=(info["airborne"] | airborne_now) & ~landing)
        next_info = jax.lax.cond(next_info["age"] >= info["duration"],
                                 lambda: (dict(self.command(info["rng"], q), phase=next_info["phase"], previous=action)
                                          if self.refinement else self.command(info["rng"], q)),
                                 lambda: next_info)
        metrics = {"distance": distance, "upright": upright, "jump": jump_reward,
                   "fall": fallen.astype(jp.float32), "nonfinite": (~finite).astype(jp.float32)}
        return next_info, jp.nan_to_num(reward, nan=-4.0, posinf=-4.0, neginf=-4.0), done, jax.tree.map(jp.nan_to_num, metrics)


class LocomotionEnv(mjx_env.MjxEnv):
    def __init__(self, refinement=False):
        super().__init__(config_dict.ConfigDict({"ctrl_dt": DT, "sim_dt": 0.005, "impl": "warp"}))
        self.task = LocomotionTask(refinement=refinement)
        self._mj_model = self.task.model
        self._mjx_model = mjx.put_model(self._mj_model, impl="warp")
        self._template = mjx.put_data(self._mj_model, self.task.home, impl="warp", naconmax=512 * 36, njmax=128)

    @property
    def mj_model(self):
        return self._mj_model

    @property
    def mjx_model(self):
        return self._mjx_model

    @property
    def xml_path(self):
        return str(XML)

    @property
    def action_size(self):
        return self.mj_model.nu

    @property
    def observation_size(self):
        return 91

    @staticmethod
    def arrays(data):
        return data.qpos, data.qvel, data.xmat.reshape((-1, 9)), data.site_xpos, data.actuator_force

    def reset(self, rng):
        data = self._template
        arrays = self.arrays(data)
        info = {"command": self.task.command(rng, data.qpos)}
        metrics = {name: jp.array(0.0) for name in ("distance", "upright", "jump", "fall", "nonfinite")}
        return mjx_env.State(data, self.task.observation(arrays, info["command"]), jp.array(0.0), jp.array(0.0), metrics, info)

    def step(self, state, action):
        command = state.info["command"]
        previous = self.arrays(state.data)
        ctrl = self.task.controls(previous, command, action)
        data = mjx_env.step(self.mjx_model, state.data, ctrl, SUBSTEPS)
        current = self.arrays(data)
        command, reward, done, metrics = self.task.transition(previous, current, command, action)
        obs = jp.nan_to_num(self.task.observation(current, command))
        return state.replace(data=data, obs=obs, reward=reward, done=done,
                             metrics=dict(state.metrics, **metrics), info=dict(state.info, command=command))
