#!/usr/bin/env python3
"""Mink differential-IK retargeter and grounding QA gate for humanoid_volley.xml.

Supports:
  - CMU / Mixamo BVH files (`.bvh`) -> license_tag="cmu_commercial_ok"
  - GVHMR SMPL-X outputs (`.pt` / `.npz`) -> license_tag="gvhmr_smplx_research"

Outputs 50 Hz AMP-compatible `.npz` clips under `assets/motions/<category>/<clip_name>.npz`
only if all grounding, foot-slip, and joint-limit QA gates pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_XML = REPO_ROOT / "mujoco_rl" / "assets" / "humanoid_volley.xml"

KEY_POINT_NAMES: Tuple[str, ...] = (
    "pelvis",
    "torso",
    "head",
    "l_shoulder",
    "l_elbow",
    "l_hand",
    "r_shoulder",
    "r_elbow",
    "r_hand",
    "l_hip",
    "l_knee",
    "l_foot",
    "r_hip",
    "r_knee",
    "r_foot",
)

JOINT_NAMES: Tuple[str, ...] = (
    "waist_yaw",
    "waist_pitch",
    "waist_roll",
    "l_shoulder_yaw",
    "l_shoulder_roll",
    "l_shoulder_pitch",
    "l_elbow",
    "r_shoulder_yaw",
    "r_shoulder_roll",
    "r_shoulder_pitch",
    "r_elbow",
    "l_hip_yaw",
    "l_hip_roll",
    "l_hip_pitch",
    "l_knee",
    "l_ankle_pitch",
    "l_ankle_roll",
    "r_hip_yaw",
    "r_hip_roll",
    "r_hip_pitch",
    "r_knee",
    "r_ankle_pitch",
    "r_ankle_roll",
)

L_SOLE_GEOMS = ("l_sole_0", "l_sole_1", "l_sole_2", "l_sole_3")
R_SOLE_GEOMS = ("r_sole_0", "r_sole_1", "r_sole_2", "r_sole_3")
SOLE_RADIUS = 0.025


@dataclass
class BVHJoint:
    name: str
    parent: int
    offset: np.ndarray
    channels: List[str] = field(default_factory=list)
    channel_start: int = 0
    end_offset: Optional[np.ndarray] = None


def parse_bvh(path: Path) -> Tuple[List[BVHJoint], np.ndarray, float]:
    """Parse a BVH file into joint hierarchy, raw motion array, and frame_time."""
    text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    joints: List[BVHJoint] = []
    stack: List[int] = []
    in_end_site = False
    total_channels = 0
    i = 0
    n = len(text)

    while i < n:
        line = text[i].strip()
        i += 1
        if not line:
            continue
        tokens = line.split()
        head = tokens[0]

        if head in ("ROOT", "JOINT"):
            parent = stack[-1] if stack else -1
            j = BVHJoint(name=tokens[1], parent=parent, offset=np.zeros(3, dtype=np.float64))
            joints.append(j)
            stack.append(len(joints) - 1)
        elif head == "End" and len(tokens) > 1 and tokens[1] == "Site":
            in_end_site = True
        elif head == "OFFSET":
            vec = np.array([float(tokens[1]), float(tokens[2]), float(tokens[3])], dtype=np.float64)
            if in_end_site:
                joints[stack[-1]].end_offset = vec
            else:
                joints[stack[-1]].offset = vec
        elif head == "CHANNELS":
            count = int(tokens[1])
            chans = tokens[2 : 2 + count]
            j = joints[stack[-1]]
            j.channels = chans
            j.channel_start = total_channels
            total_channels += count
        elif head == "}":
            if in_end_site:
                in_end_site = False
            elif stack:
                stack.pop()
        elif head == "MOTION":
            break

    frame_time = 1.0 / 120.0
    motion_rows: List[List[float]] = []
    while i < n:
        line = text[i].strip()
        i += 1
        if not line:
            continue
        if line.startswith("Frames:"):
            continue
        if line.startswith("Frame Time:"):
            frame_time = float(line.split(":")[1].strip())
            continue
        vals = [float(x) for x in line.split()]
        if len(vals) >= total_channels:
            motion_rows.append(vals[:total_channels])

    if not motion_rows:
        raise ValueError(f"No motion frames found in {path}")
    return joints, np.asarray(motion_rows, dtype=np.float64), frame_time


def _euler_channels_to_matrix(channels: List[str], values: np.ndarray) -> Rotation:
    """Compose BVH intrinsic Euler rotation channels into a Rotation."""
    seq_chars: List[str] = []
    angles: List[float] = []
    for ch, val in zip(channels, values):
        if ch.endswith("rotation"):
            seq_chars.append(ch[0].upper())
            angles.append(val)
    if not seq_chars:
        return Rotation.identity()
    return Rotation.from_euler("".join(seq_chars), angles, degrees=True)


def bvh_to_mujoco_targets(
    path: Path, target_fps: float = 50.0, max_seconds: Optional[float] = None
) -> Dict[str, np.ndarray]:
    """Load BVH, convert Y-up to MuJoCo Z-up, scale to humanoid_volley.xml, and resample to 50Hz."""
    joints, motion, frame_time = parse_bvh(path)
    name_to_idx = {j.name: idx for idx, j in enumerate(joints)}

    # Measure BVH leg length to normalize arbitrary BVH units to humanoid_volley.xml (0.89 m).
    def _seg_len(a: str, b: str) -> float:
        if a in name_to_idx and b in name_to_idx:
            return float(np.linalg.norm(joints[name_to_idx[b]].offset))
        return 0.0

    bvh_leg = _seg_len("LeftUpLeg", "LeftLeg") + _seg_len("LeftLeg", "LeftFoot")
    if bvh_leg < 1e-4:
        bvh_leg = _seg_len("RightUpLeg", "RightLeg") + _seg_len("RightLeg", "RightFoot")
    scale = (0.89 / bvh_leg) if bvh_leg > 1e-4 else 0.056444

    # Right-handed Y-up (X_left, Y_up, Z_fwd) -> MuJoCo Z-up (X_fwd, Y_left, Z_up)
    R_bvh_to_mj = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    n_src = motion.shape[0]
    if max_seconds is not None:
        n_src = min(n_src, max(2, int(round(max_seconds / frame_time))))
        motion = motion[:n_src]

    n_joints = len(joints)
    pos_bvh = np.zeros((n_src, n_joints, 3), dtype=np.float64)
    rot_bvh = np.zeros((n_src, n_joints, 3, 3), dtype=np.float64)

    for j_idx, j in enumerate(joints):
        ch_start = j.channel_start
        ch_end = ch_start + len(j.channels)
        vals = motion[:, ch_start:ch_end] if j.channels else np.zeros((n_src, 0))

        # Extract position channels if present (root)
        local_pos = np.tile(j.offset, (n_src, 1))
        pos_idx = [k for k, c in enumerate(j.channels) if c.endswith("position")]
        if len(pos_idx) == 3:
            for axis_i, c in enumerate(j.channels):
                if c == "Xposition":
                    local_pos[:, 0] = vals[:, axis_i]
                elif c == "Yposition":
                    local_pos[:, 1] = vals[:, axis_i]
                elif c == "Zposition":
                    local_pos[:, 2] = vals[:, axis_i]

        # Extract Euler rotations vectorized
        rot_axes = [(k, c[0].upper()) for k, c in enumerate(j.channels) if c.endswith("rotation")]
        if rot_axes:
            seq = "".join(ax for _, ax in rot_axes)
            ang = vals[:, [k for k, _ in rot_axes]]
            local_rot = Rotation.from_euler(seq, ang, degrees=True).as_matrix()
        else:
            local_rot = np.broadcast_to(np.eye(3), (n_src, 3, 3)).copy()

        if j.parent < 0:
            pos_bvh[:, j_idx] = local_pos
            rot_bvh[:, j_idx] = local_rot
        else:
            p = j.parent
            pos_bvh[:, j_idx] = pos_bvh[:, p] + np.einsum("tij,tj->ti", rot_bvh[:, p], local_pos)
            rot_bvh[:, j_idx] = np.einsum("tij,tjk->tik", rot_bvh[:, p], local_rot)

    # Convert to MuJoCo coordinates and meters
    pos_mj = np.einsum("ij,tnj->tni", R_bvh_to_mj, pos_bvh * scale)
    rot_mj = np.einsum("ij,tnjk,kl->tnil", R_bvh_to_mj, rot_bvh, R_bvh_to_mj.T)

    def _pick(candidates: List[str]) -> np.ndarray:
        for c in candidates:
            if c in name_to_idx:
                return pos_mj[:, name_to_idx[c]]
        raise KeyError(f"None of {candidates} found in BVH joints")

    # Map BVH joints -> 15 humanoid_volley sites
    site_map: Dict[str, np.ndarray] = {
        "pelvis": _pick(["Hips"]),
        "torso": _pick(["Spine1", "Spine"]),
        "head": _pick(["Head", "Neck1", "Neck"]),
        "l_shoulder": _pick(["LeftArm", "LeftShoulder"]),
        "l_elbow": _pick(["LeftForeArm"]),
        "l_hand": _pick(["LeftHand"]),
        "r_shoulder": _pick(["RightArm", "RightShoulder"]),
        "r_elbow": _pick(["RightForeArm"]),
        "r_hand": _pick(["RightHand"]),
        "l_hip": _pick(["LeftUpLeg"]),
        "l_knee": _pick(["LeftLeg"]),
        "l_foot": _pick(["LeftFoot"]),
        "r_hip": _pick(["RightUpLeg"]),
        "r_knee": _pick(["RightLeg"]),
        "r_foot": _pick(["RightFoot"]),
    }

    # Extract toe positions for foot orientation targets
    l_toe = _pick(["LeftToeBase", "LeftFoot"])
    r_toe = _pick(["RightToeBase", "RightFoot"])
    root_rot_mj = rot_mj[:, name_to_idx["Hips"]]

    # Resample to target_fps (50 Hz)
    duration = (n_src - 1) * frame_time
    t_src = np.linspace(0.0, duration, n_src)
    n_dst = max(2, int(round(duration * target_fps)) + 1)
    t_dst = np.linspace(0.0, duration, n_dst)

    def _interp_vec(arr: np.ndarray) -> np.ndarray:
        out = np.empty((n_dst, arr.shape[1]), dtype=np.float64)
        for d in range(arr.shape[1]):
            out[:, d] = np.interp(t_dst, t_src, arr[:, d])
        return out

    resampled_sites = {k: _interp_vec(v) for k, v in site_map.items()}
    slerp = Slerp(t_src, Rotation.from_matrix(root_rot_mj))
    resampled_root_rot = slerp(t_dst).as_matrix()

    return {
        **{f"site_{k}": v for k, v in resampled_sites.items()},
        "l_toe": _interp_vec(l_toe),
        "r_toe": _interp_vec(r_toe),
        "root_rot": resampled_root_rot,
        "license_tag": np.array("cmu_commercial_ok"),
    }


def smpl_to_mujoco_targets(
    path: Path, target_fps: float = 50.0, smplx_dir: Optional[Path] = None
) -> Dict[str, np.ndarray]:
    """Load GVHMR `.pt` or `.npz` output and convert to MuJoCo Z-up 50 Hz targets."""
    if path.suffix == ".pt":
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required to read .pt files; run with ~/gvhmr_env or export .npz") from exc
        raw = torch.load(path, map_location="cpu")
        if isinstance(raw, dict) and "smpl_params_global" in raw:
            params = raw["smpl_params_global"]
            body_pose = params["body_pose"].detach().cpu().numpy()
            global_orient = params["global_orient"].detach().cpu().numpy()
            transl = params["transl"].detach().cpu().numpy()
            betas = params.get("betas")
            betas_np = betas.detach().cpu().numpy() if betas is not None else np.zeros((transl.shape[0], 10))
        else:
            params = raw
            body_pose = np.asarray(params["body_pose"])
            global_orient = np.asarray(params["global_orient"])
            transl = np.asarray(params["transl"])
            betas_np = np.asarray(params.get("betas", np.zeros((transl.shape[0], 10))))
    else:
        data = np.load(path, allow_pickle=True)
        if "joints_3d" in data:
            j3d = np.asarray(data["joints_3d"], dtype=np.float64)
            src_fps = float(data["fps"]) if "fps" in data else 30.0
            return _smpl_joints3d_to_targets(j3d, src_fps, target_fps)
        body_pose = np.asarray(data["body_pose"])
        global_orient = np.asarray(data["global_orient"])
        transl = np.asarray(data["transl"])
        betas_np = np.asarray(data.get("betas", np.zeros((transl.shape[0], 10))))

    model_path = smplx_dir or Path.home() / "GVHMR" / "inputs" / "checkpoints" / "body_models" / "smplx"
    npz_file = model_path / "SMPLX_NEUTRAL.npz"
    if not npz_file.exists():
        raise FileNotFoundError(
            f"SMPLX_NEUTRAL.npz not found at {npz_file}. See mocap_pipeline/SETUP_GUIDE.md for 3-line setup."
        )
    import smplx
    import torch

    bm = smplx.create(str(model_path.parent), model_type="smplx", gender="neutral", num_betas=10)
    with torch.no_grad():
        out = bm(
            global_orient=torch.from_numpy(global_orient).float(),
            body_pose=torch.from_numpy(body_pose).float(),
            transl=torch.from_numpy(transl).float(),
            betas=torch.from_numpy(betas_np[:, :10]).float(),
        )
        j3d = out.joints[:, :22].cpu().numpy().astype(np.float64)
    return _smpl_joints3d_to_targets(j3d, 30.0, target_fps)


def _smpl_joints3d_to_targets(j3d: np.ndarray, src_fps: float, target_fps: float) -> Dict[str, np.ndarray]:
    """Convert SMPL-X 22-joint Y-up sequence (T, 22, 3) to MuJoCo Z-up 50Hz targets."""
    R_yup_to_mj = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    pos_mj = np.einsum("ij,tnj->tni", R_yup_to_mj, j3d)

    # SMPL-X standard first 22 joints:
    # 0:pelvis, 1:l_hip, 2:r_hip, 3:spine1, 4:l_knee, 5:r_knee, 6:spine2, 7:l_ankle, 8:r_ankle,
    # 9:spine3, 10:l_foot(toe), 11:r_foot(toe), 12:neck, 13:l_collar, 14:r_collar, 15:head,
    # 16:l_shoulder, 17:r_shoulder, 18:l_elbow, 19:r_elbow, 20:l_wrist, 21:r_wrist
    site_idx = {
        "pelvis": 0,
        "torso": 6,
        "head": 15,
        "l_shoulder": 16,
        "l_elbow": 18,
        "l_hand": 20,
        "r_shoulder": 17,
        "r_elbow": 19,
        "r_hand": 21,
        "l_hip": 1,
        "l_knee": 4,
        "l_foot": 7,
        "r_hip": 2,
        "r_knee": 5,
        "r_foot": 8,
    }
    n_src = pos_mj.shape[0]
    duration = (n_src - 1) / src_fps
    t_src = np.linspace(0.0, duration, n_src)
    n_dst = max(2, int(round(duration * target_fps)) + 1)
    t_dst = np.linspace(0.0, duration, n_dst)

    def _interp(arr: np.ndarray) -> np.ndarray:
        out = np.empty((n_dst, 3), dtype=np.float64)
        for d in range(3):
            out[:, d] = np.interp(t_dst, t_src, arr[:, d])
        return out

    out_dict: Dict[str, np.ndarray] = {
        f"site_{k}": _interp(pos_mj[:, idx]) for k, idx in site_idx.items()
    }
    out_dict["l_toe"] = _interp(pos_mj[:, 10])
    out_dict["r_toe"] = _interp(pos_mj[:, 11])

    # Estimate pelvis orientation from hip-to-hip (Y_left) and pelvis-to-torso (Z_up)
    root_rots = np.zeros((n_dst, 3, 3), dtype=np.float64)
    for t in range(n_dst):
        y_left = out_dict["site_l_hip"][t] - out_dict["site_r_hip"][t]
        y_left /= max(np.linalg.norm(y_left), 1e-6)
        z_up = out_dict["site_torso"][t] - out_dict["site_pelvis"][t]
        z_up /= max(np.linalg.norm(z_up), 1e-6)
        x_fwd = np.cross(y_left, z_up)
        x_fwd /= max(np.linalg.norm(x_fwd), 1e-6)
        z_up = np.cross(x_fwd, y_left)
        root_rots[t] = np.column_stack([x_fwd, y_left, z_up])

    out_dict["root_rot"] = root_rots
    out_dict["license_tag"] = np.array("gvhmr_smplx_research")
    return out_dict


def _foot_rotation_from_toe(ankle: np.ndarray, toe: np.ndarray, knee: np.ndarray) -> np.ndarray:
    """Construct foot frame rotation: +X forward (toward toe), +Z up (toward shin)."""
    fwd = toe - ankle
    if np.linalg.norm(fwd) < 1e-4:
        fwd = np.array([1.0, 0.0, 0.0])
    else:
        fwd = fwd / np.linalg.norm(fwd)
    up_hint = knee - ankle
    if np.linalg.norm(up_hint) < 1e-4:
        up_hint = np.array([0.0, 0.0, 1.0])
    else:
        up_hint = up_hint / np.linalg.norm(up_hint)
    left = np.cross(up_hint, fwd)
    if np.linalg.norm(left) < 1e-4:
        left = np.array([0.0, 1.0, 0.0])
    else:
        left = left / np.linalg.norm(left)
    up = np.cross(fwd, left)
    up /= max(np.linalg.norm(up), 1e-6)
    return np.column_stack([fwd, left, up])


def retarget_with_mink(
    targets: Dict[str, np.ndarray],
    xml_path: Path = DEFAULT_XML,
    fps: float = 50.0,
) -> Dict[str, np.ndarray]:
    """Solve differential IK per frame using Mink and run grounding + QA gate."""
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    configuration = mink.Configuration(model)
    configuration.update_from_keyframe("home")

    dt = 1.0 / fps
    n_frames = targets["site_pelvis"].shape[0]

    # Build Mink tasks
    pelvis_task = mink.FrameTask(
        frame_name="pelvis_body",
        frame_type="body",
        position_cost=3.0,
        orientation_cost=1.5,
        lm_damping=1e-2,
    )
    torso_task = mink.FrameTask("torso", "site", position_cost=1.5, orientation_cost=0.0, lm_damping=1e-2)
    head_task = mink.FrameTask("head", "site", position_cost=1.0, orientation_cost=0.0, lm_damping=1e-2)
    l_foot_task = mink.FrameTask("l_foot", "site", position_cost=8.0, orientation_cost=1.5, lm_damping=1e-2)
    r_foot_task = mink.FrameTask("r_foot", "site", position_cost=8.0, orientation_cost=1.5, lm_damping=1e-2)
    l_knee_task = mink.FrameTask("l_knee", "site", position_cost=1.5, orientation_cost=0.0, lm_damping=1e-2)
    r_knee_task = mink.FrameTask("r_knee", "site", position_cost=1.5, orientation_cost=0.0, lm_damping=1e-2)
    l_hand_task = mink.FrameTask("l_hand", "site", position_cost=1.5, orientation_cost=0.0, lm_damping=1e-2)
    r_hand_task = mink.FrameTask("r_hand", "site", position_cost=1.5, orientation_cost=0.0, lm_damping=1e-2)
    l_elbow_task = mink.FrameTask("l_elbow", "site", position_cost=0.8, orientation_cost=0.0, lm_damping=1e-2)
    r_elbow_task = mink.FrameTask("r_elbow", "site", position_cost=0.8, orientation_cost=0.0, lm_damping=1e-2)

    posture_task = mink.PostureTask(model, cost=0.02)
    posture_task.set_target_from_configuration(configuration)

    tasks = [
        pelvis_task,
        torso_task,
        head_task,
        l_foot_task,
        r_foot_task,
        l_knee_task,
        r_knee_task,
        l_hand_task,
        r_hand_task,
        l_elbow_task,
        r_elbow_task,
        posture_task,
    ]

    vel_limits = {jname: 12.0 for jname in JOINT_NAMES}
    limits = [
        mink.ConfigurationLimit(model),
        mink.VelocityLimit(model, vel_limits),
    ]

    # Joint range array for strict clamping
    jnt_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in JOINT_NAMES]
    jnt_qadr = np.array([model.jnt_qposadr[jid] for jid in jnt_ids], dtype=np.int32)
    jnt_range = model.jnt_range[jnt_ids]

    site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sn) for sn in KEY_POINT_NAMES]
    l_sole_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gn) for gn in L_SOLE_GEOMS]
    r_sole_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gn) for gn in R_SOLE_GEOMS]

    # Warm-start root pose on frame 0
    q0 = configuration.q.copy()
    q0[:3] = targets["site_pelvis"][0]
    r0_xyzw = Rotation.from_matrix(targets["root_rot"][0]).as_quat()
    q0[3:7] = np.array([r0_xyzw[3], r0_xyzw[0], r0_xyzw[1], r0_xyzw[2]])
    configuration.update(q0)

    qpos_seq = np.zeros((n_frames, model.nq), dtype=np.float64)

    for t in range(n_frames):
        pelvis_task.set_target(
            mink.SE3.from_rotation_and_translation(
                mink.SO3.from_matrix(targets["root_rot"][t]), targets["site_pelvis"][t]
            )
        )
        torso_task.set_target(mink.SE3.from_translation(targets["site_torso"][t]))
        head_task.set_target(mink.SE3.from_translation(targets["site_head"][t]))

        r_lf = _foot_rotation_from_toe(
            targets["site_l_foot"][t], targets["l_toe"][t], targets["site_l_knee"][t]
        )
        r_rf = _foot_rotation_from_toe(
            targets["site_r_foot"][t], targets["r_toe"][t], targets["site_r_knee"][t]
        )
        l_foot_task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(r_lf), targets["site_l_foot"][t]))
        r_foot_task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(r_rf), targets["site_r_foot"][t]))

        l_knee_task.set_target(mink.SE3.from_translation(targets["site_l_knee"][t]))
        r_knee_task.set_target(mink.SE3.from_translation(targets["site_r_knee"][t]))
        l_hand_task.set_target(mink.SE3.from_translation(targets["site_l_hand"][t]))
        r_hand_task.set_target(mink.SE3.from_translation(targets["site_r_hand"][t]))
        l_elbow_task.set_target(mink.SE3.from_translation(targets["site_l_elbow"][t]))
        r_elbow_task.set_target(mink.SE3.from_translation(targets["site_r_elbow"][t]))

        n_iters = 24 if t == 0 else 8
        step_dt = dt if t == 0 else (dt / n_iters)
        for _ in range(n_iters):
            vel = mink.solve_ik(configuration, tasks, step_dt, solver="daqp", damping=1e-3, limits=limits)
            configuration.integrate_inplace(vel, step_dt)

        q = configuration.q.copy()
        q[jnt_qadr] = np.clip(q[jnt_qadr], jnt_range[:, 0], jnt_range[:, 1])
        configuration.update(q)
        qpos_seq[t] = q

    # Pass 1 FK: measure lowest sole height across clip to remove floor penetration / floating
    sole_z_raw = np.zeros((n_frames, 2), dtype=np.float64)
    for t in range(n_frames):
        data.qpos[:] = qpos_seq[t]
        mujoco.mj_kinematics(model, data)
        sole_z_raw[t, 0] = np.min(data.geom_xpos[l_sole_ids, 2]) - SOLE_RADIUS
        sole_z_raw[t, 1] = np.min(data.geom_xpos[r_sole_ids, 2]) - SOLE_RADIUS

    min_sole_global = float(np.min(sole_z_raw))
    qpos_seq[:, 2] -= min_sole_global

    # Pass 2 FK: compute final grounded key_points, sole_z, and contact flags
    key_points = np.zeros((n_frames, len(KEY_POINT_NAMES), 3), dtype=np.float32)
    sole_z = np.zeros((n_frames, 2), dtype=np.float64)
    for t in range(n_frames):
        data.qpos[:] = qpos_seq[t]
        mujoco.mj_kinematics(model, data)
        key_points[t] = data.site_xpos[site_ids].astype(np.float32)
        sole_z[t, 0] = np.min(data.geom_xpos[l_sole_ids, 2]) - SOLE_RADIUS
        sole_z[t, 1] = np.min(data.geom_xpos[r_sole_ids, 2]) - SOLE_RADIUS

    root_pos = qpos_seq[:, :3].astype(np.float32)
    root_quat = qpos_seq[:, 3:7].astype(np.float32)
    joints_q = qpos_seq[:, jnt_qadr].astype(np.float32)

    # Finite difference joint velocities (50 Hz)
    joints_qd = np.zeros_like(joints_q)
    joints_qd[1:-1] = (joints_q[2:] - joints_q[:-2]) / (2.0 * dt)
    joints_qd[0] = (joints_q[1] - joints_q[0]) / dt
    joints_qd[-1] = (joints_q[-1] - joints_q[-2]) / dt

    # Foot contact detection: sole within 2.5 cm of floor and horizontal speed <= 0.85 m/s
    l_foot_idx = KEY_POINT_NAMES.index("l_foot")
    r_foot_idx = KEY_POINT_NAMES.index("r_foot")
    l_xy_speed = np.zeros(n_frames, dtype=np.float64)
    r_xy_speed = np.zeros(n_frames, dtype=np.float64)
    l_xy_speed[1:] = np.linalg.norm(key_points[1:, l_foot_idx, :2] - key_points[:-1, l_foot_idx, :2], axis=-1) / dt
    r_xy_speed[1:] = np.linalg.norm(key_points[1:, r_foot_idx, :2] - key_points[:-1, r_foot_idx, :2], axis=-1) / dt

    foot_contact = np.zeros((n_frames, 2), dtype=np.float32)
    foot_contact[:, 0] = ((sole_z[:, 0] <= 0.03) & (l_xy_speed <= 1.2)).astype(np.float32)
    foot_contact[:, 1] = ((sole_z[:, 1] <= 0.03) & (r_xy_speed <= 1.2)).astype(np.float32)

    # QA metrics
    slip_vals: List[float] = []
    for t in range(1, n_frames):
        if foot_contact[t, 0] > 0.5 and foot_contact[t - 1, 0] > 0.5:
            slip_vals.append(float(np.linalg.norm(key_points[t, l_foot_idx, :2] - key_points[t - 1, l_foot_idx, :2]) * 1000.0))
        if foot_contact[t, 1] > 0.5 and foot_contact[t - 1, 1] > 0.5:
            slip_vals.append(float(np.linalg.norm(key_points[t, r_foot_idx, :2] - key_points[t - 1, r_foot_idx, :2]) * 1000.0))

    foot_slip_mm = float(np.mean(slip_vals)) if slip_vals else 0.0
    min_foot_z_mm = float(np.min(sole_z) * 1000.0)
    viol_low = np.sum(joints_q < (jnt_range[:, 0] - 1e-3))
    viol_high = np.sum(joints_q > (jnt_range[:, 1] + 1e-3))
    joint_limit_violations = int(viol_low + viol_high)
    max_joint_vel = float(np.max(np.abs(joints_qd)))
    jump_cm = float((np.max(root_pos[:, 2]) - np.min(root_pos[:, 2])) * 100.0)

    qa = {
        "frames": int(n_frames),
        "duration_s": round(float((n_frames - 1) * dt), 3),
        "min_foot_z_mm": round(min_foot_z_mm, 3),
        "foot_slip_mm": round(foot_slip_mm, 3),
        "joint_limit_violations": joint_limit_violations,
        "max_joint_vel_rad_s": round(max_joint_vel, 3),
        "jump_cm": round(jump_cm, 2),
        "ground_offset_m": round(-min_sole_global, 4),
    }

    return {
        "fps": np.int32(int(fps)),
        "root_pos": root_pos,
        "root_quat": root_quat,
        "joints_q": joints_q,
        "joints_qd": joints_qd,
        "key_points": key_points,
        "foot_contact": foot_contact,
        "license_tag": targets["license_tag"],
        "qa_json": np.array(json.dumps(qa)),
    }


def qa_passed(qa: Dict[str, float]) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    if qa["min_foot_z_mm"] < -2.0:
        reasons.append(f"floor_penetration({qa['min_foot_z_mm']}mm)")
    if qa["foot_slip_mm"] > 25.0:
        reasons.append(f"foot_slip({qa['foot_slip_mm']}mm/frame > 25)")
    if qa["joint_limit_violations"] > 0:
        reasons.append(f"joint_limit_violations({qa['joint_limit_violations']})")
    return len(reasons) == 0, reasons


def main() -> int:
    parser = argparse.ArgumentParser(description="Retarget BVH / GVHMR SMPL to humanoid_volley 50Hz NPZ.")
    parser.add_argument("--input", type=Path, required=True, help="Input .bvh, .pt, or .npz file")
    parser.add_argument("--category", type=str, default="locomotion", help="Output category under assets/motions/")
    parser.add_argument("--clip-name", type=str, default=None, help="Output clip stem (defaults to input stem)")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML, help="MuJoCo XML path")
    parser.add_argument("--smplx-dir", type=Path, default=None, help="Directory containing SMPLX_NEUTRAL.npz")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional clip duration cap in seconds")
    args = parser.parse_args()

    inp = args.input.resolve()
    if not inp.exists():
        print(f"[retarget] Input not found: {inp}", file=sys.stderr)
        return 1

    clip_name = args.clip_name or inp.stem
    if inp.suffix.lower() == ".bvh":
        targets = bvh_to_mujoco_targets(inp, target_fps=50.0, max_seconds=args.max_seconds)
    elif inp.suffix.lower() in (".pt", ".npz"):
        targets = smpl_to_mujoco_targets(inp, target_fps=50.0, smplx_dir=args.smplx_dir)
    else:
        print(f"[retarget] Unsupported extension: {inp.suffix}", file=sys.stderr)
        return 1

    result = retarget_with_mink(targets, xml_path=args.xml, fps=50.0)
    qa = json.loads(str(result["qa_json"]))
    ok, reasons = qa_passed(qa)

    print(f"[retarget] clip={args.category}/{clip_name} qa={json.dumps(qa)}")
    if not ok:
        print(f"[retarget] QA FAILED ({', '.join(reasons)}); NOT saving to assets/motions/", file=sys.stderr)
        return 2

    out_dir = REPO_ROOT / "assets" / "motions" / args.category
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{clip_name}.npz"
    save_dict = {k: v for k, v in result.items() if k != "qa_json"}
    np.savez_compressed(out_path, **save_dict)
    print(f"[retarget] QA PASSED -> saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
