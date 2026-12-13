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


class StreamMetrics:
    """Mean horizontal displacement of sole samples grounded in both frames."""
    def __init__(self):
        self.last = None

    def __call__(self, data, jump_cm=0., ball_target_err_m=0.):
        points = np.array([data.geom(f"{side}_sole_{i}").xpos
                           for side in "lr" for i in range(4)])
        slip = 0.
        if self.last is not None:
            grounded = (points[:, 2] <= .03) & (self.last[:, 2] <= .03)
            if grounded.any():
                delta = (points - self.last)[grounded, :2]
                slip = float(np.linalg.norm(delta, axis=1).mean() * 1000.)
        self.last = points
        return dict(jump_cm=float(jump_cm), foot_slip_mm=slip,
                    ball_target_err_m=float(ball_target_err_m))
