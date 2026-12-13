"""Paired 20-rollout Stage 1A evaluation and Godot target-navigation stream."""
import argparse
import hashlib
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

os.environ.pop("LD_LIBRARY_PATH", None)
os.environ.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.75",
                  JAX_DEFAULT_MATMUL_PRECISION="highest")

if "--compare-v2" in sys.argv or "--residual-eval" in sys.argv or "--stream-udp" in sys.argv or "--probe-cpu" in sys.argv or "--probe-nav" in sys.argv or "--select" in sys.argv:
    os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jp
from foot_packet import foot_packet, StreamMetrics
import mujoco
import numpy as np
from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks

from envs.locomotion_env import (
    COMMAND_MAX, COMMAND_MIN, DT, EPISODE_LENGTH, OBS_SIZE, RAMP_LENGTH, SITES, SUBSTEPS, LocomotionEnv, LocomotionTask,
)
from train_locomotion import CHECKPOINT, ROOT, RUN, build_networks, cpu_rank

TEST_SEED = 20261211


def inference(checkpoint):
    net = build_networks(OBS_SIZE, 23, preprocess_observations_fn=running_statistics.normalize)
    return networks.make_inference_fn(net)(model.load_params(str(checkpoint)), deterministic=True)


def error_vector(metrics):
    return jp.stack((metrics["vx_error"], metrics["vy_error"], metrics["yaw_error"]))


def evaluate_mjx(checkpoint, seed, episodes):
    env = LocomotionEnv()
    actor = inference(checkpoint)
    keys = jax.vmap(jax.random.key)(jp.arange(seed, seed + episodes))

    @jax.jit
    def rollout(keys):
        state = jax.vmap(env.reset)(keys)

        def step(carry, _):
            state, alive, count, errors, reward, nonfinite, distance = carry
            action, _ = jax.vmap(actor)(state.obs, keys)
            data = jax.vmap(env.step)(state, action)
            delta = jp.linalg.norm(data.data.qpos[:, :2] - state.data.qpos[:, :2], axis=1)
            values = error_vector(data.metrics).T
            return (data, alive & ~data.done.astype(bool), count + alive,
                    errors + jp.where(alive[:, None], values, 0.),
                    reward + jp.where(alive, data.reward, 0.),
                    nonfinite + jp.where(alive, data.metrics["nonfinite"], 0.),
                    distance + jp.where(alive, delta, 0.)), None

        init = (state, jp.ones(episodes, bool), jp.zeros(episodes, int), jp.zeros((episodes, 3)),
                jp.zeros(episodes), jp.zeros(episodes), jp.zeros(episodes))
        return jax.lax.scan(step, init, None, length=EPISODE_LENGTH)[0][1:]

    alive, ticks, errors, reward, bad, distance = map(np.asarray, rollout(keys))
    if np.any(bad):
        raise RuntimeError("Nonfinite state in held-out MJX evaluation")
    return dict(summarize(alive, ticks, errors, reward), mean_dist_m=float(distance.mean()),
                distance_pass=bool(distance.mean() >= 3.))


class Stream:
    def __init__(self):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.started = time.monotonic()
        self.metrics = StreamMetrics()
        self.frame = 0

    def send_until(self, mj, data, target):
        while self.frame / 60 <= data.time + 1e-8:
            wait = self.started + self.frame / 60 - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            packet = {"metrics": self.metrics(data), "step": self.frame, "mode": "stage1_locomotion",
                      "target_pos": [*map(float, target), 0.0],
                      "players": [{"id": 0, "team": 0, "root_pos": data.qpos[:3].tolist(),
                                   "root_quat": data.qpos[3:7].tolist(),
                                   "joints": {mj.joint(i).name: float(data.qpos[mj.jnt_qposadr[i]])
                                              for i in range(1, mj.njnt)},
                                   "feet": foot_packet(data), "key_points": {name: data.site(name).xpos.tolist() for name in SITES}}]}
            self.socket.sendto(json.dumps(packet, allow_nan=False, separators=(",", ":")).encode(), ("127.0.0.1", 4242))
            self.frame += 1


def navigation_command(data, target):
    delta = np.asarray(target) - data.qpos[:2]
    yaw = np.arctan2(data.xmat[1, 3], data.xmat[1, 0])
    s, c = np.sin(yaw), np.cos(yaw)
    local = np.array([[c, s], [-s, c]]) @ (1.5 * delta)
    requested = np.arctan2(local[1], local[0])
    limit = 1.55
    local *= min(1.0, limit / max(float(np.linalg.norm(local)), 1e-8))
    turn = float(np.clip(1.5 * requested, -1.2, 1.2)) if np.linalg.norm(delta) > .45 else 0.
    return np.clip([local[0], local[1], turn], (0., -.3, -.8), COMMAND_MAX).astype(np.float32)


def summarize(alive, ticks, errors, reward):
    return {"episodes": len(ticks), "survival": float(np.mean(alive)),
            "seconds": float(np.mean(ticks) * DT), "errors": (np.sum(errors, axis=0) / np.sum(ticks)).tolist(),
            "reward": float(np.mean(reward)), "trial_seconds": (np.asarray(ticks) * DT).tolist()}


def evaluate_cpu(checkpoint, seed, episodes, navigate=False, stream=False):
    with jax.default_device(jax.devices("cpu")[0]):
        task = LocomotionTask()
        mj = task.model
        data = mujoco.MjData(mj)
        init, observe, controls, transition, actor = map(
            jax.jit, (task.reset_info, task.observation, task.controls, task.transition, inference(checkpoint)))
        targets = np.random.default_rng(seed).uniform([-8.2, -4.0], [8.2, 4.0], (episodes, 2))
        distances, displacements = [], []
        trials, navigation, telemetry = [], [], []
        groups = {joint: [index for index in range(mj.nu) if f"_{joint}" in mj.actuator(index).name]
                  for joint in ("hip", "knee", "ankle")}
        limits = mj.actuator_forcerange[:, 1]
        ankles = task.ankles
        ankle_kp = mj.actuator_gainprm[ankles, 0]
        ankle_kv = -mj.actuator_biasprm[ankles, 2]
        rest = np.asarray(task.rest)
        ranges = np.asarray(task.ranges)
        limiter_count = 0
        limiter_samples = 0

        def arrays():
            return tuple(np.array(value, copy=True) for value in task.arrays(data))

        for episode in range(episodes):
            key = jax.random.key(seed + episode)
            mujoco.mj_resetDataKeyframe(mj, data, 0)
            mujoco.mj_forward(mj, data)
            info = init(key)
            target = targets[episode]
            before = arrays()
            channel = None
            if stream and episode == 0:
                dummy, _ = actor(observe(before, info), key)
                controls(dummy, info).block_until_ready()
                jax.block_until_ready(transition(before, before, info, dummy))
                channel = Stream()
                channel.send_until(mj, data, target)
            reward_total, errors, path = 0., np.zeros(3), []
            local_vx, commanded_vx, torque = [], [], []
            distance = 0.
            nearest = float(np.linalg.norm(target - data.qpos[:2]))
            try:
                for tick in range(EPISODE_LENGTH):
                    if navigate:
                        # Each P-control episode starts from rest, as in the training task.
                        blend = min(1., tick / RAMP_LENGTH)
                        info = dict(info, command=navigation_command(data, target) * blend)
                    action, _ = actor(observe(before, info), key)
                    action = task.smooth_action(action, info["previous"])
                    target_ref = np.asarray(controls(action, info))
                    request = ankle_kp * (target_ref[ankles] - data.qpos[7:][ankles]) - ankle_kv * data.qvel[6:][ankles]
                    limiter_count += int(np.count_nonzero(np.abs(request) > .90 * limits[ankles]))
                    limiter_samples += len(ankles)
                    for _ in range(SUBSTEPS):
                        data.ctrl[:] = target_ref
                        mujoco.mj_step(mj, data)
                        if channel:
                            channel.send_until(mj, data, target)
                    distance += float(np.linalg.norm(data.qpos[:2] - before[0][:2]))
                    after = arrays()
                    commanded_vx.append(float(info["command"][0]))
                    local_vx.append(float((after[3][task.pelvis].reshape(3, 3).T @ after[1][:3])[0]))
                    torque.append(np.abs(after[5]) >= .99 * limits)
                    info, reward, done, metrics = transition(before, after, info, action)
                    if bool(metrics["nonfinite"]):
                        raise RuntimeError("Nonfinite state in native MuJoCo")
                    reward_total += float(reward)
                    errors += np.asarray(error_vector(metrics))
                    nearest = min(nearest, float(np.linalg.norm(target - data.qpos[:2])))
                    if navigate and tick % 10 == 0:
                        path.append([round(data.time, 3), *data.qpos[:3].tolist()])
                    before = after
                    if bool(done):
                        break
            finally:
                if channel:
                    channel.socket.close()
            distances.append(distance)
            displacements.append(float(np.linalg.norm(data.qpos[:2])))
            trials.append((not bool(done), tick + 1, errors, reward_total))
            telemetry.append((np.asarray(local_vx), np.asarray(commanded_vx), np.asarray(torque)))
            navigation.append({"target": target.tolist(), "closest": nearest,
                               "final": float(np.linalg.norm(target - data.qpos[:2])), "path": path})
        summary = summarize(*zip(*trials, strict=True))
        vx, cmd, saturated = (np.concatenate(samples) for samples in zip(*telemetry, strict=True))
        forward = cmd >= 1.50
        summary.update(mean_displacement_m=float(np.mean(displacements)),
                       mean_dist_m=float(np.mean(distances)), distance_pass=bool(np.mean(distances) >= 3.), fast_forward_samples=int(forward.sum()),
                       fast_forward_mean_vx=float(vx[forward].mean()) if np.any(forward) else None,
                       mean_abs_vx=float(np.abs(vx).mean()),
                       ankle_limiter_active=limiter_count / max(1, limiter_samples),
                       torque_saturation={name: float(saturated[:, indices].mean()) for name, indices in groups.items()})
        if navigate:
            summary.update(closest_m=float(np.mean([x["closest"] for x in navigation])),
                           final_m=float(np.mean([x["final"] for x in navigation])),
                           reach_rate=float(np.mean([x["closest"] <= .5 for x in navigation])),
                           paths=navigation)
        return summary


def report(cpu, gpu, nav):
    diagnosis = json.loads((ROOT / "stage1a_v3_diagnosis.json").read_text())
    ankle = cpu["torque_saturation"]["ankle"]
    strict = (cpu["distance_pass"] and cpu["survival"] >= .95 and cpu["seconds"] >= 11.5 and cpu["errors"][0] <= .30
              and cpu["errors"][1] <= .20 and nav["reach_rate"] >= .85 and ankle < .02)
    jump_gate = cpu["distance_pass"] and cpu["survival"] >= .85 and cpu["errors"][0] <= .35 and nav["reach_rate"] >= .70
    result = {"v2_diagnostic": diagnosis, "cpu": cpu, "mjx": gpu, "navigation": nav,
              "stage1a_passed": strict, "stage1b_gate": jump_gate}
    (ROOT / "stage1a_v3_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["# Stage 1A-v3 낙상 복구와 발목 구동", "",
             f"Stage 1A-v3 — **{'통과' if strict else '미달'}**. "
             f"Stage 1B 연계 — **{'충족' if jump_gate else '미달 · 학습 생략'}**.", "",
             "## Part 1 — v2 명령 유형별 CPU 진단", "",
             "명령 유형당 5회, 총 30회입니다. 낙상 직전 최대 0.5초를 200Hz로 계측했습니다. "
             "접지는 실제 바닥 접촉으로 판정했고 토크 포화는 관절 한도의 99% 이상입니다. "
             "기울기는 상체의 절대 pitch/roll 평균입니다.", "",
             "| 유형 | 낙상/시행 | 지지 없음 | 왼발만 | 오른발만 | 양발 | 발목 pitch/roll 포화 | 상체 pitch/roll ° |",
             "|---|---:|---:|---:|---:|---:|---|---|"]
    labels = {"stop": "정지", "forward": "전진", "backward": "후진", "lateral": "횡이동", "turn": "선회", "switch": "명령 전환"}
    for name, entry in diagnosis.items():
        falls = entry["falls"]
        if not falls:
            lines.append(f"| {labels[name]} | 0/{entry['trials']} | — | — | — | — | — | — |")
            continue
        weights = np.asarray([row["samples"] for row in falls])
        supports = np.sum([row["support_samples"] for row in falls], axis=0) / weights.sum()
        saturation = np.average([row["saturation"] for row in falls], weights=weights, axis=0)
        tilt = np.average([row["tilt_mean_deg"] for row in falls], weights=weights, axis=0)
        lines.append(f"| {labels[name]} | {len(falls)}/{entry['trials']} | "
                     + " | ".join(f"{value:.1%}" for value in supports)
                     + f" | {saturation[0]:.1%} / {saturation[1]:.1%} | {tilt[0]:.1f} / {tilt[1]:.1f} |")
    switched = sum(row["after_switch"] for row in diagnosis["switch"]["falls"])
    lines.extend(["", f"전환 시험 낙상 {len(diagnosis['switch']['falls'])}회 중 실제 전환 이후는 {switched}회였습니다.", "",
                  "## 물리·학습 설정", "",
                  "발바닥은 0.24m × 0.10m 외곽의 네 모서리 구체를 사용했습니다. 동일 Newton 솔버에서 "
                  "1.5초 홈 자세 검증을 통과했습니다. v2의 기계 토크 상한이 요청 예시보다 이미 높았으므로 "
                  "pitch ±195Nm, roll ±145Nm로 소폭 늘렸습니다. 매 물리 스텝마다 PD 목표를 조정해 "
                  "모터 토크 요청을 실제 하드웨어 한도의 90% 이내에 두었습니다.",
                  "할인율 0.99, 생존 보상 1.45, 낙상 페널티 -40을 적용했습니다. "
                  "훈련에만 3~4초 간격으로 0.20~0.40m/s 속도 충격과 추가 낙상 페널티를 적용했습니다.", ""])
    static_log = RUN / "static_parity.log"
    if static_log.exists():
        checks = [json.loads(line) for line in static_log.read_text().splitlines() if line.startswith('{"samples"')]
        if checks:
            last = checks[-1]
            lines.extend([f"홈 자세 300틱 CPU–MJX 최대 편차 — 루트 {last['root_max_abs_m']:.2e}m, "
                          f"관절 {last['joint_max_abs_rad']:.2e}rad.", ""])
    for phase in ("smoke", "full"):
        path = RUN / phase / "summary.json"
        if path.exists():
            row = json.loads(path.read_text())
            lines.append(f"- {phase} — {row['actual_steps']:,} 스텝. 선별된 CPU 검증 체크포인트 "
                         f"{row['best_steps']:,} 스텝, 완주 {row['best_cpu']['survival']:.0%}, "
                         f"발목 포화 {row['best_cpu']['torque_saturation']['ankle']:.2%}.")
    if (RUN / "selection.json").exists():
        chosen = json.loads((RUN / "selection.json").read_text())["selected"]
        lines.append(f"- 보행 검증 상위 후보를 별도의 P 제어 시드로 비교해 {chosen:,} 스텝 가중치를 저장했습니다.")
    lines.extend(["", "## 보류 시드 20개", "",
                  "| 백엔드 | 생존 초 | 완주율 | vx MAE m/s | vy MAE m/s | yaw MAE rad/s |",
                  "|---|---:|---:|---:|---:|---:|"])
    for backend, row in (("CPU MuJoCo", cpu), ("MJX Warp", gpu)):
        lines.append(f"| {backend} | {row['seconds']:.3f} | {row['survival']:.0%} | "
                     + " | ".join(f"{value:.3f}" for value in row["errors"]) + " |")
    lines.extend(["", f"CPU 발목 포화 **{ankle:.2%}**. 50Hz 표본의 PD 원요청 중 "
                  f"토크 제한이 개입한 비율은 **{cpu['ankle_limiter_active']:.2%}**였습니다. "
                  "속도 MAE는 낙상 이전 구간의 표본을 사용했습니다.", "",
                  f"P 제어 목표점 20개에서 0.5m 이내 **{nav['reach_rate']:.0%}**, "
                  f"평균 최단 거리 **{nav['closest_m']:.3f}m**, 종료 거리 {nav['final_m']:.3f}m.", "",
                  "[평가·궤적 JSON](stage1a_v3_metrics.json) · [Part 1 원시 진단](stage1a_v3_diagnosis.json)", ""])
    if not jump_gate:
        lines.extend(["## 다음 조치", "", "후진과 횡이동을 별도 성공률로 관리하고, "
                      "한 발 지지에서 다음 발이 닿기까지의 몸통 기울기와 토크 요청을 추적합니다. "
                      "저속 복구 스텝에서 통과한 뒤 속도와 방향전환을 늘리는 커리큘럼을 검증합니다.", ""])
    (ROOT / "STAGE1A_V3_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return jump_gate


def select_checkpoint():
    full = ROOT / "runs" / "1a_residual_walk" / "full"
    rows = [json.loads(line) for line in (full / "progress.jsonl").read_text().splitlines()]
    ranked = sorted((row for row in rows if "checkpoint" in row and row["cpu"].get("mean_dist_m", 0.) >= 3.), key=cpu_rank, reverse=True)
    candidates = ranked[:4]
    record = []
    for row in candidates:
        path = full / row["checkpoint"]
        nav = evaluate_cpu(path, TEST_SEED + 4000, 20, navigate=True)
        record.append({"path": str(path), "step": row["step"], "cpu": row["cpu"],
                       "nav": {k: v for k, v in nav.items() if k != "paths"}})

    def rank(entry):
        cpu, nav = entry["cpu"], entry["nav"]
        strict_cpu = cpu["survival"] >= .90 and cpu["seconds"] >= 11. and cpu["errors"][0] <= .35 and cpu["errors"][1] <= .25
        soft_cpu = cpu["survival"] >= .85 and cpu["errors"][0] <= .35
        return (strict_cpu and nav["reach_rate"] >= .80 and nav["closest_m"] <= .50,
                soft_cpu and nav["reach_rate"] >= .70, strict_cpu, soft_cpu, cpu["survival"],
                nav["reach_rate"], -nav["closest_m"], cpu["seconds"])

    if not record:
        raise ValueError("No candidate walked 3 m")
    best = max(record, key=rank)
    tmp = CHECKPOINT.with_suffix(".tmp")
    shutil.copyfile(best["path"], tmp)
    tmp.replace(CHECKPOINT)
    outcome = {"selected": best["step"], "validation_target_seed": TEST_SEED + 4000, "candidates": record}
    (full.parent / "selection.json").write_text(json.dumps(outcome, indent=2))
    print(json.dumps(outcome), flush=True)


def navigation_v2(path):
    # Cache only paired navigation trials with the same policy and controller.
    digest = hashlib.sha256()
    for source in [path, Path(__file__), ROOT / "envs/locomotion_env.py", ROOT / "motions/motion_lib.py",
                   ROOT / "assets/humanoid_volley.xml", ROOT / "train_locomotion.py"]:
        digest.update(source.read_bytes())
    cache = path.with_suffix(".nav.json")
    if cache.is_file():
        prior = json.loads(cache.read_text())
        if prior["sha256"] == digest.hexdigest():
            return prior["navigation"]
    result = evaluate_cpu(path, TEST_SEED + 4000, 20, navigate=True)
    result.pop("paths")
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps({"sha256":digest.hexdigest(), "navigation":result}, allow_nan=False))
    tmp.replace(cache)
    return result


def compare_v2():
    """Compare like-for-like seed sets. Keep v1 unless both stability gates hold."""
    v1 = ROOT / "runs" / "1a_residual_walk"
    v2 = ROOT / "runs" / "1a_residual_walk_v2"
    base = json.loads((v1 / "evaluation.json").read_text())
    reference = (v1 / "full" / "best.pkl").read_bytes()
    folder = v2 / "full"
    summary = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
    assert rows[-1]["step"] == summary["actual_steps"] >= 45_000_000
    records = []
    for row in rows:
        if "checkpoint" not in row:
            continue
        cpu = row["cpu"]
        path = folder / row["checkpoint"]
        nav = navigation_v2(path)
        eligible = (cpu["mean_dist_m"] >= 3. and cpu["survival"] >= base["cpu"]["survival"]
                    and cpu["torque_saturation"]["ankle"] < base["cpu"]["torque_saturation"]["ankle"]
                    and nav["reach_rate"] >= base["navigation"]["reach_rate"])
        records.append(dict(step=row["step"], checkpoint=path.name, eligible=eligible,
                            cpu=cpu, navigation={k:v for k,v in nav.items() if k != "paths"}))
        print(row["step"], cpu["survival"], cpu["mean_dist_m"], cpu["torque_saturation"]["ankle"],
              nav["reach_rate"], eligible, flush=True)

    def rank(item):
        cpu = item["cpu"]
        return (item["eligible"], cpu["mean_dist_m"] >= 3.,
                cpu["survival"] + item["navigation"]["reach_rate"], cpu["survival"],
                cpu["seconds"], -cpu["errors"][2])

    winner = max(records, key=rank)
    if winner["eligible"]:
        weights = (folder / winner["checkpoint"]).read_bytes()
        if CHECKPOINT.read_bytes() not in (reference, weights):
            raise RuntimeError("Published policy changed during the experiment")
        tmp = CHECKPOINT.with_suffix(".v2.tmp")
        tmp.write_bytes(weights)
        tmp.replace(CHECKPOINT)
        assert CHECKPOINT.read_bytes() == weights
    result = dict(winner, promoted=winner["eligible"], candidates=records,
                  cpu_seed=TEST_SEED+3000, navigation_seed=TEST_SEED+4000)
    (v2 / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("selected", winner["step"], "promoted", winner["eligible"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--stream-udp", action="store_true")
    parser.add_argument("--probe-cpu", action="store_true")
    parser.add_argument("--probe-nav", action="store_true")
    parser.add_argument("--compare-v2", action="store_true")
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--residual-eval", action="store_true",
                        help="Evaluate the eligible winner, or diagnose the last rejected snapshot")
    args = parser.parse_args()
    if args.compare_v2:
        compare_v2()
        return
    if args.residual_eval:
        folder = ROOT / "runs" / "1a_residual_walk" / "full"
        summary = json.loads((folder / "summary.json").read_text())
        rows = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
        chosen = summary.get("best_steps", summary["actual_steps"])
        row = next(r for r in rows if r["step"] == chosen)
        path = folder / row["checkpoint"]
        nav = evaluate_cpu(path, TEST_SEED + 4000, 20, navigate=True)
        result = dict(step=chosen, checkpoint=path.name, eligible=row["cpu"]["distance_pass"],
                      cpu=row["cpu"], navigation={k:v for k,v in nav.items() if k != "paths"})
        (folder.parent / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(json.dumps(result), flush=True)
        return
    if args.select:
        select_checkpoint()
        return
    if args.stream_udp:
        # Use a forward target for the walking demo. Keep scoring seeds unchanged.
        outcome = evaluate_cpu(args.checkpoint, TEST_SEED + 17, 1, navigate=True, stream=True)
        print(json.dumps({k: v for k, v in outcome.items() if k != "paths"}))
        return
    if args.probe_nav:
        row = evaluate_cpu(args.checkpoint, TEST_SEED + 4000, 20, navigate=True)
        print(json.dumps({key: value for key, value in row.items() if key != "paths"}), flush=True)
        return
    if args.probe_cpu:
        print(json.dumps(evaluate_cpu(args.checkpoint, TEST_SEED + 3000, 20)), flush=True)
        return
    gpu = evaluate_mjx(args.checkpoint, TEST_SEED, 20)
    cpu = evaluate_cpu(args.checkpoint, TEST_SEED, 20)
    nav = evaluate_cpu(args.checkpoint, TEST_SEED + 1000, 20, navigate=True)
    (ROOT / "residual_eval.json").write_text(json.dumps(dict(cpu=cpu, mjx=gpu, navigation=nav), indent=2, allow_nan=False))
    print(json.dumps({"cpu": cpu, "mjx": gpu, "navigation": {k: v for k, v in nav.items() if k != "paths"}}), flush=True)


if __name__ == "__main__":
    main()
