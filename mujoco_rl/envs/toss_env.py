import jax.numpy as j
from envs.residual_env import ResidualEnv, EPISODE_LENGTH


class TossEnv(ResidualEnv):
    skill = "toss"

    def set_reward(self,ball,velocity,contact,crossed,info,new):
        error = j.linalg.norm(ball-info["goal"])
        peak = j.where(contact,j.maximum(info["peak"],ball[2]),0.)
        falling = contact & (velocity[2]<0.)
        apex = falling & ~info["apex"]
        in_band = (peak>=2.8)&(peak<=4.2)
        new.update(peak=peak,apex=info["apex"]|falling)
        # Compare horizontal aim at the descending z=3 plane.
        disc = velocity[2]**2+19.62*(ball[2]-3.)
        t = (velocity[2]+j.sqrt(j.maximum(0.,disc)))/9.81
        miss = j.linalg.norm(ball[:2]+velocity[:2]*t-info["goal"][:2])
        aimed = (disc>=0.) & (t>=0.)
        reward = (contact & ~crossed)*(4.*j.exp(-error/.65)+2.*aimed*j.exp(-miss/.8))
        reward += 45.*(apex & in_band & ~crossed) - 20.*(crossed & ~info["crossed"])
        return reward, falling & (error<.55) & in_band & ~crossed

