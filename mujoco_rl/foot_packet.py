"""Extra foot transforms, separate from the standard 15 key points."""
import numpy as np


def foot_packet(data):
    feet = {}
    for side in ("l","r"):
        body = data.body(side+"_foot_body")
        basis = body.xmat.reshape(3,3)
        samples = np.array([data.geom(f"{side}_sole_{i}").xpos for i in range(4)])
        feet[side] = dict(ankle=body.xpos.tolist(), forward=basis[:,0].tolist(),
                          up=basis[:,2].tolist(), bottom=float(samples[:,2].min()-.025))
    return feet
