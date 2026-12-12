import jax
import jax.numpy as jp
from brax.training import distribution
from brax.training.agents.ppo import networks

NETWORK = dict(policy_hidden_layer_sizes=(256, 256, 128), value_hidden_layer_sizes=(512, 256, 128),
               distribution_type="normal", noise_std_type="log", init_noise_std=.34,
               mean_kernel_init_fn=jax.nn.initializers.uniform, mean_kernel_init_kwargs={"scale": .025})


class BoundedExploration(distribution.NormalDistribution):
    """Keep entropy-driven changes from saturating the residual PD targets."""

    def create_dist(self, parameters):
        mean, scale = parameters
        scale = .07 + .14 * jp.tanh(jp.maximum(scale - .07, 0.) / .14)
        return super().create_dist((mean, scale))


def gait_prior(observation):
    cmd = observation[..., 78:81]
    sin_phase, cos_phase = observation[..., 81], observation[..., 82]
    vx, vy, yaw = cmd[..., 0], cmd[..., 1], cmd[..., 2]
    speed = jp.sqrt(vx * vx + vy * vy + .13 * yaw * yaw + 1e-8)
    moving = jp.clip((speed - .15) / .45, 0., 1.)
    pitch_balance = jp.clip(.26 * observation[..., 6] + .22 * observation[..., 4], -.12, .12)
    roll_balance = jp.clip(-.26 * observation[..., 7] + .22 * observation[..., 3], -.10, .10)
    templates = []
    for side in (1., -1.):
        swing = jp.maximum(side * sin_phase, 0.)
        oscillation = side * cos_phase
        bend = (.23 * swing + .025) * moving
        pitch = .105 * vx * oscillation - .45 * bend
        support = 1. - .75 * swing * moving
        templates.extend((-.042 * yaw * oscillation * moving, -.065 * vy * oscillation * moving,
                          pitch * moving, bend * moving,
                          (-pitch - bend) * moving + pitch_balance * support,
                          .025 * vy * oscillation * moving + roll_balance * support))
    prefix = jp.zeros((*observation.shape[:-1], 11))
    return 2. * jp.concatenate((prefix, jp.stack(templates, axis=-1)), axis=-1)


def build_networks(observation_size, action_size, **kwargs):
    base = networks.make_ppo_networks(observation_size, action_size, **NETWORK, **kwargs)

    def policy_apply(normalizer, params, observation):
        mean, scale = base.policy_network.apply(normalizer, params, observation)
        return mean + gait_prior(observation), scale

    policy = type(base.policy_network)(init=base.policy_network.init, apply=policy_apply)
    return networks.PPONetworks(policy, base.value_network, BoundedExploration(action_size))


