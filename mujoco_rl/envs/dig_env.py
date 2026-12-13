import jax.numpy as j
from envs.residual_env import ResidualEnv, EPISODE_LENGTH


class DigEnv(ResidualEnv):
    skill = "dig"

    def dig_reward(self,q,ball,velocity,contact,first,gap,info,new):
        # No height or upright gate: the rally remains live throughout a dive.
        delta = info["point"][:2]-q[:2]
        distance = j.linalg.norm(delta)
        reach = j.exp(-gap/.5)
        approach = 2.*j.exp(-distance/1.2)+25.*(info["distance"]-distance)
        lift = contact & (velocity[2]>4.)
        peak = j.where(contact,j.maximum(info["peak"],ball[2]),0.)
        new.update(distance=distance,peak=peak,lifted=info["lifted"]|lift)
        reward = (~info["contact"])*(approach+7.*reach)+50.*first
        reward += 45.*(lift & ~info["lifted"])+20.*(peak-info["peak"])
        return reward,contact & (peak>=2.)

