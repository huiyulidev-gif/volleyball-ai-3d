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
    if motion == "walk_omni":
        return walk_omni(phase, speed_scale, 0.)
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


def walk_omni(phase, cmd_vx, cmd_vy):
    phase, x, y = j.broadcast_arrays(j.asarray(phase), j.asarray(cmd_vx)/1.6, j.asarray(cmd_vy)/1.8)
    # Match walk's cadence and heel-to-toe timing. Keep the stance knee
    # nearly straight so the floating pelvis stays near its .98 m home height.
    speed = j.minimum(1., j.hypot(x, y))
    x, y = j.clip(x, -1., 1.), j.clip(y, -1., 1.)
    s, c = j.sin(2*j.pi*phase), j.cos(2*j.pi*phase)
    angles = [-.055*x*c, .025*speed, -.018*s*speed]
    swing = j.where(x < 0., -1., 1.) * j.hypot(x, .45*y)
    for side in (1, -1):
        angles.extend([0.*x, side*.055*speed + .04*y*c,
                       -.24*side*c*swing, (.27-.08*side*c)*speed])
    for side in (1, -1):
        lift = j.maximum(side*s, 0.)**2
        stance = j.maximum(-side*s, 0.)**2
        stride = side*c
        knee = speed*(.09+.065*stance)+lift*(.36*speed+.12*j.abs(x))*(1.+.65*stride)
        hip = .16*stride*x - .49*knee
        roll = (-.022*s-side*.015)*speed - .095*stride*y
        ankle = -.59*(hip+knee)-.055*j.maximum(-stride,0.)**4*j.abs(x)-.026*lift*speed
        angles.extend([0.*x,roll,hip,knee,ankle,.015*s*speed+.075*stride*y])
    return j.clip(j.stack(angles, -1), LIMITS[:, 0], LIMITS[:, 1])


load = pose(-68,105,30,39,12)
wall = pose(-4,8,3,-165,10,-3)
land = pose(-46,76,21,-44,17)
cock = pose(-8,16,-9,-138,12,7,0,-23,[0,-34,-154,107])
strike = pose(-8,14,6,-54,24,8,0,9,[0,-3,-158,9])
finish = pose(-18,33,19,-21,27,7,0,26,[16,-9,-56,10])
stride = pose(-26,42,9,-55,20)
stride[17:] = [0,-4,12,20,-30,4]
lunge = pose(-86,115,40,-112,6)
lunge[17:] = [0,-18,21,17,-28,4]
reach = pose(-81,106,44,-85,18,6,0,-12,[0,-8,-106,2])
reach[17:] = [0,-14,23,10,-22,3]
KEYS.update({
    "toss": ([0,.33,.52,.67,.8,1], [ready, pose(-33,54,8,-85,72,0,-20),
        pose(-36,60,7,-85,83,0,-20), pose(-7,13,1,-144,13,5,-15),
        pose(-12,20,4,-123,22), ready]),
    "spike": ([0,.15,.30,.43,.54,.63,.73,.86,1],
              [ready,stride,load,launch_pose(),cock,strike,finish,land,ready]),
    "jump_serve": ([0,.12,.22,.31,.43,.54,.63,.74,.87,1],
        [ready,pose(-12,21,2,-131,6,5,0,-8,[0,-15,18,40]),stride,load,
         launch_pose(),cock,strike,finish,land,ready]),
    "tip_feint": ([0,.30,.43,.54,.64,.73,.86,1], [ready,load,launch_pose(),cock,
        pose(-6,14,0,-77,21,6,0,3,[0,-4,-159,9]),
        pose(-9,16,5,-67,24,6,0,5,[0,-3,-142,8]),land,ready]),
    "block": ([0,.29,.43,.69,.86,1], [ready,pose(-64,99,22,-65,52),
        wall,wall,land,ready]),
    "dig": ([0,.32,.56,.69,.81,1], [ready,low,lunge,reach,
        pose(-76,103,36,-136,4),low]),
    "get_up": ([0,.16,.32,.50,.68,.86,1], [pose(0,8,0,23,104,22),
        pose(-5,12,-16,-23,77,14),pose(-37,53,-19,-87,9,11),
        pose(-100,132,14,-81,10),pose(-99,134,37,-57,15),land,pose(-3,6,1,-4,9)]),
    "celebrate": ([0,.25,.4,.54,.68,.82,1], [ready,wall,pose(-15,28,0,-131,46),
        wall,pose(-15,28,0,-131,46),wall,ready]),
    "disappoint": ([0,.4,.8,1], [ready,pose(-43,66,40,-36,13),pose(-47,71,44,-38,12),ready]),
    "ball_bounce": ([0,.19,.52,.82,1], [ready,pose(-15,27,10,-19,15,right=[0,-6,-28,7]),
        pose(-22,36,18,-16,16,right=[0,-6,-21,5]),
        pose(-15,27,8,-20,17,right=[0,-6,-43,35]),ready])
})


def toss(phase): return reference("toss", phase)
def spike(phase): return reference("spike", phase)
def block(phase): return reference("block", phase)
def dig(phase): return reference("dig", phase)
def get_up(phase): return reference("get_up", phase)
def jump_serve(phase): return reference("jump_serve", phase)
def tip_feint(phase): return reference("tip_feint", phase)
def celebrate(phase): return reference("celebrate", phase)
def disappoint(phase): return reference("disappoint", phase)
def ball_bounce(phase): return reference("ball_bounce", phase)


def approach(step, delta, remaining, motion):
    dist = j.linalg.norm(delta)
    u = j.clip((.70-dist)/.31, 0., 1.)
    cmd = j.clip(delta/j.maximum(.16, remaining-.22), -2.5, 2.5)
    gait = walk_omni(step*.033, *cmd)
    return gait + u*u*(3-2*u)*(motion-gait)


def receive_ref(step, timing, q, v, rot, contacted=False):
    remaining = j.maximum(timing-step*.02, 0.)
    point = q[30:32] + remaining*v[29:31]
    motion = skill_pose("receive", step, timing)
    return j.where(contacted, motion, approach(step, rot[:2,:2].T @ (point-q[:2]), remaining, motion))

