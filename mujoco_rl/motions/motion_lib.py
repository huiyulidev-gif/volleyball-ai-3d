"""Joint references in radians. Phase is normalized, +X forward, +Y left."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import jax.numpy as j

XML = Path(__file__).resolve().parents[1] / "assets/humanoid_volley.xml"
tree = ET.parse(XML)
joints = tree.findall(".//worldbody//joint")
NAMES = tuple(x.get("name") for x in joints)
assert len(joints) == 23 and NAMES == tuple(x.get("joint") for x in tree.findall("./actuator/position"))
LIMITS = np.deg2rad(np.array([x.get("range").split() for x in joints], np.float32))
HOME = np.fromstring(tree.find(".//key[@name='home']").get("qpos"), sep=" ", dtype=np.float32)[7:]
for x in joints:
    name = x.get("name")
    axis = "0 -1 0" if "elbow" in name else "1 0 0" if "roll" in name else "0 0 1" if "yaw" in name else "0 1 0"
    assert x.get("axis") == axis, name


def walk(phase, speed_scale=1.):
    a = 2*j.pi*j.asarray(phase)
    s, c = j.sin(a), j.cos(a)
    speed = j.clip(j.asarray(speed_scale), 0., 1.6)
    # Left leg swings during the positive half-wave. A flexed knee
    # shortens the swing limb; partial compensation leaves room for balance.
    pose = [-.055*c, .025, -.018*s]
    for side in (1., -1.):
        pose.extend([0., side*.055, -.24*side*c, .27-.08*side*c])
    for side in (1., -1.):
        swing = j.maximum(side*s, 0.)
        # Peak flexion before mid-swing, then extend into a toe-up heel strike.
        stride = side*c
        knee = .09 + .53*swing**2*(1. + .72*stride) + .065*j.maximum(-side*s, 0.)**2
        hip = .175*stride - .49*knee
        heel = j.maximum(-stride, 0.)**4
        ankle = -.59*(hip+knee) - .055*heel - .026*swing**2
        pose.extend([0., -.022*s-side*.015, hip, knee, ankle, .015*s])
    q = j.stack(j.broadcast_arrays(*pose), axis=-1)
    return j.clip(HOME + speed[..., None]*q, LIMITS[:, 0], LIMITS[:, 1])


def pose(hip, knee, lean, pitch, elbow, spread=6, yaw=0, twist=0, right=None):
    arm = [yaw, spread, pitch, elbow]
    leg = [0, 4, hip, knee, -hip-knee, -4]
    return [twist, lean, 0] + arm + (right or [-yaw,-spread,pitch,elbow]) + leg + [0,-4,*leg[2:5],4]


def launch_pose():
    q = pose(4, 0, 0, -147, 7)
    q[15] = q[21] = 25  # plantar flexion on toe-off
    return q


def jump_scale(step, trigger):
    age = j.asarray(step) - trigger
    mask = j.asarray([name.endswith(("hip_pitch", "knee", "ankle_pitch", "ankle_roll")) for name in NAMES])
    return j.where(((age >= 8) & (age < 24))[..., None] & mask, .85, .35)


ready = pose(-14,24,7,-12,20)
low = pose(-44,68,18,-53,5,1,-17)
KEYS = {
    "jump": ([0,.265,.395,.56,.73,.85,1], [
        ready, pose(-76,114,34,43,10), launch_pose(),
        pose(-10,26,0,-158,6), pose(-15,28,5,-91,12),
        pose(-57,87,25,-36,19), ready]),
    "receive": ([0,.33,.55,.74,1], [
        ready, low, pose(-39,63,15,-74,3,0,-16),
        pose(-22,38,9,-95,3,0,-15), ready]),
    "serve": ([0,.20,.39,.60449,.68434,.84,1], [
        ready, pose(-16,27,2,-103,9,7,0,-10,[10,-70,22,85]),
        pose(-10,17,-8,-132,9,6,0,-15,[0,-50,-148,94.21]),
        pose(-19.37,9.93,-20.35,-65,16,8,0,-8,[0,-5.98,-162.78,147.10]),
        pose(5,0,43.75,-23,27,7,0,9,[0,-6,47.15,0]),
        pose(-17,29,14,12,28,7,0,22,[10,9,-35,14]), ready])
}


def reference(motion, phase, speed_scale=1.):
    if motion == "walk":
        return walk(phase, speed_scale)
    times, poses = KEYS[motion]
    t = j.asarray(times)
    q = j.deg2rad(j.asarray(poses, dtype=j.float32))
    p = j.clip(j.asarray(phase), 0., 1.)
    i = j.clip(j.searchsorted(t,p,side="right")-1,0,len(times)-2)
    u = ((p-t[i])/(t[i+1]-t[i]))[...,None]
    return j.clip(q[i]+(q[i+1]-q[i])*u*u*(3-2*u), LIMITS[:,0], LIMITS[:,1])


def jump(phase):
    return reference("jump", phase)


def receive(phase):
    return reference("receive", phase)


def serve(phase):
    return reference("serve", phase)


RESIDUAL_SCALE = .35
# Preserve the calibrated palm trajectory during the toss.
SERVE_SCALE = .15


def skill_pose(skill, step, timing, dt=.02):
    """Timing is jump trigger tick, receive flight seconds or serve toss vz."""
    t = j.asarray(step) * dt
    if skill == "jump":
        phase = (j.asarray(step) - timing) / 45.
    elif skill == "receive":
        phase = .70 * t / timing
    elif skill == "serve":
        # Measured PD lag puts the right palm apex at 0.71 s.
        phase = t
    else:
        raise ValueError(skill)
    # Ease in from the straight XML home pose instead of a one-tick crouch.
    u = j.clip(t/.22, 0., 1.)[..., None]
    return HOME + u*u*(3-2*u)*(reference(skill, phase) - HOME)


def imitation(q, target):
    return j.exp(-j.sum(j.square(q[..., 7:30] - target), axis=-1) / .85)
