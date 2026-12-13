import jax.numpy as j
from envs.residual_env import ResidualEnv, EPISODE_LENGTH


class BlockEnv(ResidualEnv):
    skill = "block"

    def block_reward(self,q,velocity,contact,first,info,new):
        remaining = info["timing"]-new["tick"]*.02
        align = j.exp(-j.abs(q[1]-info["point"][1])/.48)
        timing = j.exp(-(remaining/.17)**2)
        jump = j.clip((q[2]-.98)/.42,0.,1.)
        incoming = j.where(info["contact"],info["incoming"],info["previous_speed"])
        # Only a slowdown at the impact can count, never a later floor bounce.
        impact_tick = j.where(first,new["tick"],info["impact_tick"])
        slow = (new["tick"]-impact_tick<=2) & (j.linalg.norm(velocity)<.55*incoming)
        stopped = contact & ((velocity[0]>0.)|slow)
        new.update(incoming=incoming,impact_tick=impact_tick,previous_speed=j.linalg.norm(velocity))
        tracking = (~info["contact"]) & (remaining>=-.06)
        reward = tracking*align*(1.6+5.*timing*jump)+50.*stopped
        return reward,stopped

