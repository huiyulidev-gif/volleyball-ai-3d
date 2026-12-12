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
from motions.motion_lib import XML, NAMES, reference


def packets(motion, speed):
    model = mj.MjModel.from_xml_path(str(XML))
    d = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, d, 0)
    soles = [model.geom(f"{s}_sole_{i}").id for s in "lr" for i in range(4)]
    frames = dict(walk=33, jump=96, receive=108, serve=120)[motion]
    angles = np.asarray(reference(motion, np.arange(frames)/frames, speed))
    for i, q in enumerate(angles):
        d.qpos[7:] = q
        d.qpos[2] = .98
        mj.mj_forward(model, d)
        d.qpos[2] -= np.min(d.geom_xpos[soles, 2] - model.geom_size[soles, 0])
        if motion == "jump":
            u = np.clip((i/frames-.43)/.30, 0., 1.)
            d.qpos[2] += .35*4*u*(1-u)  # preview arc only
        mj.mj_forward(model, d)
        yield dict(mode="stage1_locomotion", target_pos=[0,0,0], players=[dict(
            id=0, team=0, root_pos=d.qpos[:3].tolist(), root_quat=d.qpos[3:7].tolist(),
            feet=foot_packet(d), joints=dict(zip(NAMES, q.tolist())), key_points={
                model.site(k).name:d.site_xpos[k].tolist() for k in range(model.nsite)})])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", required=True, choices=["walk","jump","receive","serve"])
    parser.add_argument("--speed-scale", type=float, default=1.)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    cycle = list(packets(args.motion, args.speed_scale))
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
