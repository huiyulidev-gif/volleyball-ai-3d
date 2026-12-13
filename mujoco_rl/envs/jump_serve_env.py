import jax.numpy as j
from envs.residual_env import ResidualEnv, EPISODE_LENGTH


class JumpServeEnv(ResidualEnv):
    skill = "jump_serve"

    def serve_reward(self,gap,first,crossed,landed,info):
        near = 2.5*j.exp(-gap/.42)*(~info["contact"])
        return near + 50.*first + 40.*(crossed & ~info["crossed"]) + 60.*landed

