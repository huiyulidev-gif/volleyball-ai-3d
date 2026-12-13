"""Native, deterministic policy evaluation with solver contacts and UDP playback."""
import argparse
import json
import os
from pathlib import Path
import socket
import time

os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import numpy as np
from foot_packet import foot_packet
from motions.motion_lib import NAMES
from run_all_skills_cloud import STAGES, environment
from envs.residual_env import EPISODE_LENGTH, DT


def send(sock, env, state):
    d = state.data
    player = dict(id=0, team=0, root_pos=d.qpos[:3].tolist(), root_quat=d.qpos[3:7].tolist(),
                  joints=dict(zip(NAMES,d.qpos[7:30].tolist())), feet=foot_packet(d),
                  key_points={env.mj_model.site(i).name:p.tolist() for i,p in enumerate(d.site_xpos)})
    packet = dict(mode="stage2_"+env.skill, step=int(state.info["tick"]),
                  players=[player],target_pos=state.info["goal"].tolist())
    if env.ball:
        packet["ball_pos"] = d.qpos[30:33].tolist()
    sock.sendto(json.dumps(packet,allow_nan=False).encode(),("127.0.0.1",4242))


def evaluator(skill):
    def evaluate_cpu(checkpoint, episodes=20, stream=False, *, seed=713):
        env = environment(skill,cpu=True)
        actor = None
        if checkpoint is not None:
            from brax.io import model
            from brax.training.acme import running_statistics
            from brax.training.agents.ppo import networks
            from train_receive import build_networks
            net = build_networks(env.observation_size,23,running_statistics.normalize)
            actor = jax.jit(networks.make_inference_fn(net)(model.load_params(str(checkpoint)),deterministic=True))
        scores = []
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
            for ep in range(episodes):
                key = jax.random.key(seed+ep)
                state = env.reset(key)
                total = 0.
                for i in range(EPISODE_LENGTH):
                    action = actor(state.obs,key)[0] if actor else np.zeros(23,np.float32)
                    state = env.step(state,action)
                    if state.metrics["nonfinite"]:
                        raise FloatingPointError(skill)
                    total += float(state.reward)
                    if stream:
                        send(sock,env,state)
                        time.sleep(DT)
                    if state.done:
                        break
                scores.append([float(state.info[k]) for k in ("success","contact","crossed","speed")]+[total])
        return dict(zip(("success_rate","contact_rate","net_cross_rate","mean_speed","mean_reward"),
                        np.mean(scores,axis=0).tolist()))
    return evaluate_cpu


def main(skill,evaluate):
    stage = next(k for k,(name,_) in STAGES.items() if name==skill)
    path = Path(__file__).parent/"checkpoints"/f"stage{stage}_{skill}.pkl"
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream-udp",action="store_true")
    parser.add_argument("--episodes",type=int)
    parser.add_argument("--checkpoint",type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint or path
    if args.stream_udp and not args.checkpoint and not path.exists():
        print("No checkpoint yet. Streaming zero residuals.",flush=True)
        checkpoint = None
    print(json.dumps(evaluate(checkpoint,args.episodes or (1 if args.stream_udp else 20),args.stream_udp)))
