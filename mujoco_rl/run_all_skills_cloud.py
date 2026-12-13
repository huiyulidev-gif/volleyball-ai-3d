"""Run one isolated PPO worker and one native CPU evaluation worker per skill."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = {
    "1a": ("locomotion",35), "1b": ("jump",35), "2a": ("receive",45),
    "2b": ("serve",35), "2c": ("toss",35), "2d": ("spike",45),
    "2e": ("block",30), "2f": ("dig",30), "2g": ("getup",25),
    "2h": ("jump_serve",35), "2i": ("tip",25),
}
LEGACY = ("locomotion","jump","receive","serve")


def environment(skill, **kwargs):
    mod = importlib.import_module("envs."+skill+"_env")
    cls = {"getup":"GetUp","jump_serve":"JumpServe"}.get(skill,skill.title())
    return getattr(mod,cls+"Env")(**kwargs)


class Curriculum:
    """Count completed transitions outside vmap and expand only fresh resets."""
    def __init__(self,env,**kwargs):
        from mujoco_playground import wrapper
        self.base = env
        self.wrapped = wrapper.wrap_for_brax_training(env,full_reset=True,**kwargs)

    def __getattr__(self,key):
        return getattr(self.wrapped,key)

    def reset(self,rng):
        import jax.numpy as j
        state = self.wrapped.reset(rng)
        state.info["transitions"] = j.int32(0)
        return state

    def step(self,state,action):
        import jax
        import jax.numpy as j
        info = dict(state.info)
        count = info.pop("transitions")+action.shape[0]
        nxt = self.wrapped.step(state.replace(info=info),action)
        q,v,ideal,obs = jax.vmap(self.base.rescale_reset,in_axes=(0,0,0,0,0,None))(
            nxt.data.qpos,nxt.data.qvel,nxt.data.xmat,
            {k:nxt.info[k] for k in ("previous","ideal")},nxt.done>0,count)
        nxt.info.update(transitions=count,ideal=ideal)
        return nxt.replace(data=nxt.data.replace(qpos=q,qvel=v),obs=j.where(nxt.done[:,None]>0,obs,nxt.obs))


def train(skill,total,n,candidate,live):
    from functools import partial
    import jax
    from brax.io import model
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground import wrapper
    if jax.default_backend()!="gpu":
        raise RuntimeError("RunPod CUDA required")
    mod = importlib.import_module("envs."+skill+"_env")
    factory = importlib.import_module("train_"+(skill if skill in LEGACY else "receive")).build_networks
    wrap = partial(wrapper.wrap_for_brax_training,full_reset=True)
    if skill in LEGACY:
        mod.NUM_ENVS = n
        if skill=="receive":
            env = environment(skill,budget=total)
            evaluation = environment(skill,budget=total,offset=total)
            wrap = Curriculum
        else:
            env = environment(skill)
            evaluation = environment(skill)
    else:
        env = environment(skill,num_envs=n)
        evaluation = environment(skill,num_envs=64)
    minibatches = 32
    unit = n//math.gcd(n,minibatches)
    batch = math.ceil(64/unit)*unit
    assert batch*minibatches%n==0
    restore = model.load_params(str(live)) if skill in ("jump","serve") and live.exists() else None

    def progress(step,metrics):
        reward = float(metrics["eval/episode_reward"])
        if not math.isfinite(reward) or metrics.get("eval/episode_nonfinite",0)>0:
            raise FloatingPointError(skill)
        print(f"[PROGRESS] step={step} total={total} reward={reward:.3f}",flush=True)

    _,params,_ = ppo.train(
        environment=env,eval_env=evaluation,num_timesteps=total,num_envs=n,
        num_eval_envs=64,episode_length=mod.EPISODE_LENGTH,action_repeat=1,
        num_evals=1+math.ceil(total/5_000_000),wrap_env_fn=wrap,
        learning_rate=.00012,entropy_cost=.0015,discounting=.99,gae_lambda=.95,
        reward_scaling=.3,clipping_epsilon=.2,unroll_length=20,
        batch_size=batch,num_minibatches=minibatches,num_updates_per_batch=4,
        normalize_observations=True,normalize_observations_std_eps=.03,
        max_grad_norm=1.,deterministic_eval=True,network_factory=factory,
        progress_fn=progress,restore_params=restore,seed=741)
    model.save_params(str(candidate),params)


def measure(skill,path):
    evaluate = importlib.import_module("eval_"+skill).evaluate_cpu
    if skill=="locomotion":
        m = evaluate(path,20264211,20)
        return dict(survival=m["survival"],distance_m=m["mean_dist_m"],mae=m["errors"])
    m = evaluate(path,episodes=20,**({"radius":1.8} if skill=="receive" else {}))
    fields = {"jump":("success_rate","landing_survival_rate","mean_rise_cm"),
              "serve":("inbounds_rate","net_cross_rate","contact_rate"),
              "receive":("valid_receive_rate","setter_rate","contact_rate")}.get(skill)
    return {k:m[k] for k in fields} if fields else m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs",type=int,choices=(512,1024,2048,4096),default=4096)
    parser.add_argument("--include-1b-2b",action="store_true")
    parser.add_argument("--skills")
    parser.add_argument("--worker",choices=("train","evaluate"))
    args = parser.parse_args()
    selected = ([k.strip().lower() for k in args.skills.split(",")] if args.skills else
                [k for k in STAGES if args.include_1b_2b or k not in ("1b","2b")])
    if any(k not in STAGES for k in selected) or (args.worker and len(selected)!=1):
        parser.error("Choose comma-separated stages from "+",".join(STAGES))
    report = ROOT/"ALL_SKILLS_REPORT.md"
    lines = ["# Residual RL · CPU 20회 평가","","| 단계 | 목표 | 평가 지표 | 체크포인트 |",
             "|---|---:|---|---|"]
    failures = []
    for stage in dict.fromkeys(selected):
        skill,millions = STAGES[stage]
        folder = ROOT/"runs"/"all_skills"/stage
        folder.mkdir(parents=True,exist_ok=True)
        live = ROOT/"checkpoints"/f"stage{stage}_{skill}.pkl"
        live.parent.mkdir(exist_ok=True)
        candidate = folder/live.name
        result = folder/"metrics.json"
        if args.worker=="train":
            train(skill,millions*1_000_000,args.num_envs,candidate,live)
            return
        if args.worker=="evaluate":
            metrics = measure(skill,candidate)
            publish = True
            if skill in ("jump","serve") and live.exists():
                baseline = measure(skill,live)
                publish = tuple(metrics.values())>tuple(baseline.values())
                metrics["baseline"] = baseline
            result.write_text(json.dumps(dict(metrics=metrics,publish=publish),allow_nan=False),encoding="utf8")
            return
        try:
            for worker in ("train","evaluate"):
                env = os.environ.copy()
                env.pop("JAX_PLATFORMS",None)
                if worker=="evaluate":
                    env.update(JAX_PLATFORMS="cpu",CUDA_VISIBLE_DEVICES="")
                subprocess.run([sys.executable,str(Path(__file__).resolve()),"--worker",worker,
                                "--skills",stage,"--num-envs",str(args.num_envs)],env=env,check=True)
            row = json.loads(result.read_text(encoding="utf8"))
            if row["publish"]:
                tmp = live.with_suffix(".tmp")
                shutil.copyfile(candidate,tmp)
                tmp.replace(live)
            status = live.name if row["publish"] else "기존 유지"
            metrics = json.dumps(row["metrics"])
        except (subprocess.CalledProcessError,OSError,ValueError) as exc:
            failures.append(stage)
            metrics,status = str(exc),"실패"
        lines.append(f"| {stage} {skill} | {millions}M | {metrics} | {status} |")
        report.write_text("\n".join(lines)+"\n",encoding="utf8")
    if failures:
        raise SystemExit("Failed stages: "+",".join(failures))


if __name__=="__main__":
    main()
