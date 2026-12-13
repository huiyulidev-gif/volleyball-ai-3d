import jax.numpy as j
from envs.residual_env import ResidualEnv, EPISODE_LENGTH


class GetUpEnv(ResidualEnv):
    skill = "getup"

    def recovery(self,q,up,info,new):
        # Running maxima prevent repeated crouch/stand cycles earning progress.
        height = j.clip((q[2]-.25)/.70,0.,1.)
        upright = j.clip(up,0.,1.)
        h = j.maximum(info["height"],height)
        u = j.maximum(info["upright"],upright)
        reached = q[2]>=.85
        new.update(height=h,upright=u,raised=info["raised"]|reached)
        return (45.*(h-info["height"]) + 25.*(u-info["upright"])
                + 80.*(reached & ~info["raised"]))



GetupEnv = GetUpEnv
