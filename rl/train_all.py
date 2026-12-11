"""Run the verified baseline, smoke test, sequential PPO training and promotion arena."""
from __future__ import annotations

import argparse
import json
import subprocess

from train_skill import GODOT, ROOT, RUN_ROOT, SKILLS, train

REPORT = ROOT / "rl" / "AFK_REPORT.md"
MODELS = ROOT / "rl" / "models"
SEED = 1031
STEPS = 200_000
RESUME = r'cd /mnt/c/Users/MSI/.gemini/antigravity/scratch/volleyball-ai-3d && ~/rl/bin/python -Bu rl/train_all.py --resume'


def run_godot(script, log, *arguments):
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run(
            [str(GODOT), "--headless", "--path", str(ROOT), "-s", script, "--", *arguments],
            cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, timeout=1800,
        )
    content = log.read_text(encoding="utf-8")
    if result.returncode != 0 or "ERROR:" in content:
        raise RuntimeError(f"{script} failed with exit {result.returncode}. See {log}")
    return content


def write_report(baseline="", smoke=None, training=None, arena=None, manifest=None, status="진행 중"):
    training = training or {}
    sections = [
        "# 배구 AI 자동 학습 및 승격 결과", "", f"상태 — {status}", "",
        "## Phase A — 100세트 기준선", "",
    ]
    if baseline:
        summary = baseline[baseline.index("Unit checks:") :].strip()
        sections.extend(["```text", summary, "```", ""])
    else:
        sections.extend(["기준선 결과 대기 중.", ""])
    sections.extend(["## Phase B — 스모크 테스트 및 PPO 학습", ""])
    if smoke:
        sections.extend([
            f"리시브 4,000스텝 스모크 테스트 통과 ({smoke['seconds']:.2f}초). Godot–PyTorch 최대 절대 오차 "
            f"{smoke['max_abs_error']:.2e}, Godot 추론 {smoke['ms_per_inference']:.4f}ms.",
            "",
        ])
    sections.extend([
        "각 모델은 Godot 훈련장 4개에서 학습했습니다. 최종 성능은 동작별 신규 시드 128개를 "
        "사용한 결정론적 정책 평가입니다. 보상은 에피소드 누적 평균입니다. "
        "성공은 리시브의 세터존 안착, 서브의 상대 코트 인, 토스의 타점 근접, 스파이크의 고점 인코트 타격입니다.", "",
        "| 스킬 | 학습 스텝 | 경과 초 | 평균 보상 | 성공률 | 접촉률 | 최대 오차 | 추론 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for skill in SKILLS:
        if skill in training:
            row = training[skill]
            sections.append(
                f"| {skill} | {row['steps']:,} | {row['seconds']:.2f} | {row['mean_reward']:.3f} "
                f"| {row['success_rate']:.2%} | {row['contact_rate']:.2%} "
                f"| {row['max_abs_error']:.2e} | {row['ms_per_inference']:.4f} |"
            )
        else:
            sections.append(f"| {skill} | 대기 | — | — | — | — | — | — |")
    sections.extend(["", "## Phase C — 100세트 승격전", "",
                     "각 매치는 시드 50개를 두 팀 진영을 바꿔 다시 실행했습니다. 개별 승격은 승률 55% 이상, "
                     "100세트 완주와 오류 0건이 조건입니다. 개별 승률 55% 이상 또는 훈련장 성공률 "
                     "85% 이상을 통합 후보 기준으로 사용했습니다. 데드볼 횟수는 별도 집계했습니다. 통합 승격 조건은 개별과 동일합니다.", "",
                     "| 교체 스킬 | 완주 | RL 승/패 | 승률 | 터치/포인트 | 3단 공격 | 스파이크 득점 | 크래시·오류 | 데드볼 | 통과 |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
    for name in (*SKILLS, "integrated"):
        data = (arena or {}).get("matchups", {}).get(name)
        if data:
            label = name if name != "integrated" else "통합 (" + (", ".join(data["skills"]) or "교체 없음") + ")"
            sections.append(
                f"| {label} | {data['completed']:.0f}/100 | {data['rl_wins']:.0f}/{data['rule_wins']:.0f} "
                f"| {data['win_rate']:.2%} | {data['mean_touches']:.3f} "
                f"| {data['three_hit_attacks']:.0f} | {data['spike_kills']:.0f} | {data['errors']:.0f} "
                f"| {data['deadball_resets']:.0f} | {'통과' if data['passed'] else '미통과'} |"
            )
        else:
            sections.append(f"| {name} | 대기 | — | — | — | — | — | — | — | — |")
    if manifest:
        names = ", ".join(manifest["promoted_skills"]) or "없음"
        sections.extend(["", f"최종 승격 모델 — **{names}**. [승격 목록](models/promoted_manifest.json)"])
    if status != "완료":
        sections.extend(["", "## 재개", "", "```bash", RESUME, "```"])
    temp = REPORT.with_suffix(".md.tmp")
    temp.write_text("\n".join(sections) + "\n", encoding="utf-8")
    temp.replace(REPORT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    baseline = ""
    smoke = None
    training = {}
    arena = manifest = None
    baseline_log = ROOT / "rl" / "phase_a.log"
    arena_log = ROOT / "rl" / "arena.log"
    try:
        if args.resume and baseline_log.exists():
            baseline = baseline_log.read_text(encoding="utf-8")
        if "Acceptance targets: PASS" not in baseline or "ERROR:" in baseline:
            baseline = run_godot("core/test_rules.gd", baseline_log)
        write_report(baseline, status="Phase B 스모크 테스트 진행 중")
        smoke = train("receive", 4000, SEED, args.resume, smoke=True)
        if smoke["max_abs_error"] >= 1e-4 or smoke["ms_per_inference"] > 0.1:
            raise RuntimeError(f"Smoke parity/latency thresholds failed: {smoke}")
        for skill in SKILLS:
            write_report(baseline, smoke, training, status=f"Phase B {skill} 학습 중")
            training[skill] = train(skill, STEPS, SEED, args.resume)
        write_report(baseline, smoke, training, status="Phase C 100세트 승격전 진행 중")
        options = [f"--training-success={json.dumps({s: m['success_rate'] for s, m in training.items()})}"]
        if args.resume:
            options.append("--resume")
        run_godot("rl/eval_arena.gd", arena_log, *options)
        arena = json.loads((MODELS / "arena_results.json").read_text())
        manifest = json.loads((MODELS / "promoted_manifest.json").read_text())
        write_report(baseline, smoke, training, arena, manifest, "완료")
        print(f"Report written to {REPORT}", flush=True)
    except BaseException as failure:
        arena_path = MODELS / "arena_results.json"
        if len(training) == len(SKILLS) and arena_path.exists():
            arena = json.loads(arena_path.read_text())
        write_report(baseline if "Unit checks:" in baseline else "", smoke, training, arena, status=f"중단 — {failure}")
        raise


if __name__ == "__main__":
    main()
