"""Kinematic reference inspection, independent of training and policy weights."""
import os
os.environ.pop("LD_LIBRARY_PATH", None)
os.environ["JAX_PLATFORMS"] = "cpu"
import argparse
import json
import socket
import time
from foot_packet import foot_packet
import mujoco as mj
import numpy as np
from motions.motion_lib import XML, NAMES, reference, KEYS, walk_omni


def packets(motion, speed, vy=0.):
    model = mj.MjModel.from_xml_path(str(XML))
    d = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, d, 0)
    soles = [model.geom(f"{s}_sole_{i}").id for s in "lr" for i in range(4)]
    frames = dict(walk=33, jump=96, receive=108, serve=120,walk_omni=36,get_up=150).get(motion, 90)
    angles = np.asarray(reference(motion, np.arange(frames)/frames, speed))
    if motion == "walk_omni":
        angles = np.asarray(walk_omni(np.arange(frames)/frames,speed,vy))
    for i, q in enumerate(angles):
        d.qpos[7:] = q
        p = i/frames
        if motion == "get_up":
            a = np.interp(p,[0,.28,.6,.85,1],[np.pi/4,.68,.29,0,0])
            d.qpos[3:7] = [np.cos(a),0,np.sin(a),0]
        d.qpos[2] = .98
        mj.mj_forward(model, d)
        d.qpos[2] -= np.min(d.geom_xpos[soles, 2] - model.geom_size[soles, 0])
        if motion == "get_up":
            # Ground the lowest capsule endpoint or sole as support shifts.
            caps = model.geom_type == mj.mjtGeom.mjGEOM_CAPSULE
            bottom = d.geom_xpos[caps,2] - model.geom_size[caps,0] - abs(d.geom_xmat[caps,8])*model.geom_size[caps,1]
            d.qpos[2] = max(d.qpos[2], .98-bottom.min())
        if motion in ("spike","jump_serve","tip_feint"):
            d.qpos[0] = min(p/.78,1.)*.85
        if motion in ("jump","spike","block","jump_serve","tip_feint"):
            u = np.clip((i/frames-.41)/.39, 0., 1.)
            d.qpos[2] += (.35 if motion=="jump" else .57)*4*u*(1-u)  # preview arc only
        mj.mj_forward(model, d)
        extra = {}
        if motion == "ball_bounce":
            hand = d.site("r_hand").xpos
            extra["ball_pos"] = [hand[0],hand[1],.105+(hand[2]-.205)*(1-(1-abs(2*p-1))**2)]
        yield dict(**extra, mode="stage1_locomotion", target_pos=[0,0,0], players=[dict(
            id=0, team=0, root_pos=d.qpos[:3].tolist(), root_quat=d.qpos[3:7].tolist(),
            feet=foot_packet(d), joints=dict(zip(NAMES, q.tolist())), key_points={
                model.site(k).name:d.site_xpos[k].tolist() for k in range(model.nsite)})])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", required=True, choices=["walk","walk_omni",*KEYS])
    parser.add_argument("--speed-scale", type=float, default=1.)
    parser.add_argument("--vy",type=float,default=0.)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    cycle = list(packets(args.motion, args.speed_scale,args.vy))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        start = time.monotonic()
        step = 0
        try:
            while True:
                packet = cycle[step % len(cycle)]
                packet["step"] = step
                time.sleep(max(0., start + step/60 - time.monotonic()))
                sock.sendto(json.dumps(packet, allow_nan=False).encode(), ("127.0.0.1",4242))
                step += 1
                if args.once and step == len(cycle):
                    break
        except KeyboardInterrupt:
            pass
