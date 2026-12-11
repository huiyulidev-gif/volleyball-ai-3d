import os, sys, time, functools
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
import jax
from brax.training.agents.ppo import train as ppo
from brax.training.agents.ppo import networks as ppo_networks
from mujoco_playground import registry, wrapper
from mujoco_playground.config import dm_control_suite_params, locomotion_params

env_name = sys.argv[1] if len(sys.argv) > 1 else "HumanoidStand"
num_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
steps    = int(float(sys.argv[3])) if len(sys.argv) > 3 else 1_000_000

env = registry.load(env_name)
cfg = dm_control_suite_params if env_name.startswith("Humanoid") else locomotion_params
p = cfg.brax_ppo_config(env_name).to_dict()
p.update(num_timesteps=steps, num_envs=num_envs, num_evals=2, num_eval_envs=64)
p["batch_size"] = min(p["batch_size"], num_envs)
net = p.pop("network_factory", None)
nf = (functools.partial(ppo_networks.make_ppo_networks, **net)
      if net else ppo_networks.make_ppo_networks)

m = env.mj_model
print("backend:", jax.default_backend(), "| env:", env_name, "| nu:", m.nu,
      "| biastype(1=PD position):", set(m.actuator_biastype.tolist()), flush=True)

t0 = time.time()
def progress(step, metrics):
    print(f"[{time.time()-t0:6.1f}s] step={step:,} "
          f"reward={metrics['eval/episode_reward']:.2f}", flush=True)

ppo.train(environment=env, eval_env=registry.load(env_name),
          wrap_env_fn=wrapper.wrap_for_brax_training,
          network_factory=nf, progress_fn=progress, **p)
print(f"done in {time.time()-t0:.1f}s", flush=True)
