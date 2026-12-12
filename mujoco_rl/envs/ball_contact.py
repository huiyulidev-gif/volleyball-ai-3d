"""Evaluate the same sphere/capsule contacts on every 5 ms substep."""
import jax.numpy as jp
import numpy as np


class StrikeSurface:
    def __init__(self, model, skill):
        names = (["l_forearm_capsule", "r_forearm_capsule"] if skill == "receive"
                 else ["r_palm_capsule"])
        if skill == "palms":
            names = ["l_palm_capsule", "r_palm_capsule"]
        self.ids = np.array([model.geom(name).id for name in names])
        self.ball = model.geom("ball_geom").id
        self.length = model.geom_size[self.ids, 1]
        self.radius = model.geom_size[self.ids, 0] + model.geom_size[self.ball, 0]

    def overlaps(self, data):
        # Warp contact lists are packed across environments. Use the MJCF
        # capsule segment and sphere at the collision detection configuration.
        delta = data.geom_xpos[self.ball] - data.geom_xpos[self.ids]
        axis = data.geom_xmat[self.ids].reshape((-1, 3, 3))[:, :, 2]
        t = jp.clip(jp.sum(delta * axis, axis=1), -self.length, self.length)
        return jp.any(jp.sum((delta - t[:, None] * axis)**2, axis=1) <= self.radius**2)

    def hit(self, data):
        # Native evaluation demands a solver contact, not a nearby hand site.
        for c in data.contact:
            a, b = c.geom
            if c.dist <= 0 and ((a == self.ball and b in self.ids) or
                                (b == self.ball and a in self.ids)):
                return True
        return False


RECEIVE_X = (.21, .55)
RECEIVE_Y = (-.12, .12)
RECEIVE_T = (.78, .94)

# Aligned with the rising right palm at 0.705 s under the 200 Hz PD model.
SERVE_X = -8.9072
SERVE_VX = -.43835
SERVE_Y = (-.107, -.091)
SERVE_Z = 1.9212
SERVE_VZ = (3.414, 3.431)
