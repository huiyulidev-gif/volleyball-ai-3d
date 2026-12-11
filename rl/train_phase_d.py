"""Resume Phase D training and publish the matched-seed evaluation report."""
from __future__ import annotations

import argparse
import json

from train_all import run_godot
from train_skill import ROOT, RUN_ROOT, train

STEPS = {"receive": 600_000, "serve": 300_000, "spike": 400_000}
SPIKE_FEEDS = RUN_ROOT / "spike" / "phase_d" / "toss_feeds.json"
RL = ROOT / "rl"
MODELS = RL / "models"
REPORT = RL / "AFK_REPORT_V2.md"
SEED = 1031


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_report(training, arena, manifest, state):
    records = arena.get("matchups", {})
    baseline = records.get("baseline", {})
    previous = RL / "phase_d_before.log"
    diagnostics = [
        json.loads(line) for line in previous.read_text(encoding="utf-8").splitlines()
        if line.startswith("{")
    ] if previous.exists() else []
    summary = next((row for row in diagnostics if "attacks" in row), {})
    lines = ["# Phase D 배구 RL 정밀 튜닝", "", f"상태 — {state}", "",
             "## 기존 모델 진단", ""]
    if summary:
        lines.extend([
            f"Phase C 스파이크 단독 100세트에서 RL 3번째 타격 {summary['attacks']:,}회, "
            f"평균 발사 속도 {summary['mean_speed']:.3f}m/s, 하향 비율 {summary['downward_fraction']:.1%}, "
            f"평균 하향각 {summary['mean_down_angle_deg']:.3f}°, 양 팀 스파이크 직접 득점 {summary['spike_kills']}회, "
            f"터치/포인트 {summary['touches_per_point']:.4f}를 재현했습니다.", "",
            "| 세트 / 시드 | 틱 | 공 중심 (X, Y, Z), m | 공 속도 (X, Y, Z), m/s | 발생 상태 |",
            "|---|---:|---|---|---|",
        ])
        for row in diagnostics:
            if "position" not in row:
                continue
            pos = ", ".join(f"{value:.9f}" for value in row["position"])
            velocity = ", ".join(f"{value:.9f}" for value in row["velocity"])
            lines.append(
                f"| {row['set']} / {row['seed']} | {row['tick']} | ({pos}) | ({velocity}) | "
                f"랠리 {row['flight_ticks']}틱, 정지 {row['stall_ticks']}틱, 마지막 슬롯 {row['last_touch']}, "
                f"팀 {row['team_touches']}터치 |"
            )
        lines.extend(["", "두 데드볼은 공이 움직이는 상태에서 60초 랠리 제한을 넘겨 발생했습니다. "
                      "스파이크를 더 짧은 비행과 빠른 하강으로 조정하고 기존 데드볼 제한과 집계를 유지했습니다. "
                      "[원본 진단 로그](phase_d_before.log)", ""])
    after_log = RL / "phase_d_after.log"
    if after_log.exists():
        after = next((json.loads(line) for line in after_log.read_text(encoding="utf-8-sig").splitlines()
                      if '"mean_down_angle_deg"' in line), {})
        if after:
            lines.extend([
                f"첫 스파이크 튜닝(20만 스텝) 이후 단독 100세트에서 평균 발사 속도 {after['mean_speed']:.3f}m/s, "
                f"하향 비율 {after['downward_fraction']:.1%}, 평균 하향각 {after['mean_down_angle_deg']:.3f}°, "
                f"직접 득점 {after['spike_kills']:,}회, 터치/포인트 {after['touches_per_point']:.4f}였습니다. "
                "[수정 후 계측 로그](phase_d_after.log)", "",
            ])
    final_spike_log = RL / "phase_d_final_spike.log"
    if final_spike_log.exists():
        measured = next((json.loads(line) for line in final_spike_log.read_text(encoding="utf-8-sig").splitlines()
                         if '"mean_down_angle_deg"' in line), {})
        if measured:
            lines.extend([
                f"최종 스파이크 40만 스텝 모델은 평균 발사 속도 {measured['mean_speed']:.3f}m/s, "
                f"하향 비율 {measured['downward_fraction']:.1%}, 평균 하향각 {measured['mean_down_angle_deg']:.3f}°, "
                f"양 팀 직접 득점 {measured['spike_kills']:,}회, 터치/포인트 {measured['touches_per_point']:.4f}를 기록했습니다. "
                "[최종 계측 로그](phase_d_final_spike.log)", "",
            ])
    rules_log = RL / "phase_d_rules.log"
    if rules_log.exists():
        regression = rules_log.read_text(encoding="utf-8").splitlines()
        evidence = [line for line in regression if line.startswith(("Unit checks:", "Sets completed:", "Acceptance targets:"))]
        if evidence:
            lines.extend(["### 규칙 회귀 검사", "", *[f"- {line}" for line in evidence], ""])
    lines.extend([
        "## 학습", "",
        "리시브는 초반 30%에 느리고 좁은 공을 사용하고, 나머지 70% 동안 서브와 강타 범위로 확대했습니다. "
        "성공률과 평균 보상은 신규 시드 128개를 사용한 결정론적 평가입니다. 토스는 기존 모델을 사용했습니다. "
        "첫 통합전은 0승이었습니다. 8세트 조합 분리 검사에서는 포인트 패배 88회 중 82회가 "
        "기존 토스 직후 세 번째 접촉 없이 자코트에 떨어진 공이었습니다. " 
        "토스 모델을 유지하고 실전 토스 궤적을 혼합해 스파이크를 20만 스텝 추가 학습했습니다. "
        "스파이크 홀드아웃은 미학습 실전 궤적과 합성 피드를 섞었습니다.", "",
        "| 스킬 | 스텝 | 시간(초) | 평균 보상 | 성공률 | 접촉률 | 추론 오차 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for skill in STEPS:
        if skill in training:
            row = training[skill]
            lines.append(
                f"| {skill} | {row['steps']:,} | {row['seconds']:.2f} | {row['mean_reward']:.3f} | "
                f"{row['success_rate']:.2%} | {row['contact_rate']:.2%} | {row['max_abs_error']:.2e} |"
            )
        else:
            lines.append(f"| {skill} | 대기 | — | — | — | — | — |")
    interrupted_log = RL / "phase_d_training.log"
    if "receive" in training and interrupted_log.exists():
        times = [line.split("|")[2].strip() for line in interrupted_log.read_text(encoding="utf-8-sig").splitlines()
                 if "time_elapsed" in line]
        if times and times[-1].isdigit():
            lines.extend(["", f"리시브 표의 시간은 체크포인트 재개 이후 경과입니다. 첫 실행은 "
                          f"중단 전 PPO 로그에 약 {times[-1]}초를 별도로 기록했습니다."])
    lines.extend([
        "", "## 100세트 승격전", "",
        "같은 시드 50개를 진영을 바꿔 반복했습니다. 각 대결의 안정성 기준은 100세트 완주, 오류·데드볼 0건입니다. "
        "리시브는 승률 55%와 훈련장 성공률 80%, 전체 통합은 승률 70%를 적용했습니다. 스파이크는 승률 55%, "
        "기준선 대비 같은 진영의 포인트당 직접 득점 20% 이상 증가, "
        "평균 터치 수 기준선 대비 10% 이내를 적용했습니다.", "",
        "| 대결 | 완주 | RL 승률 | 터치/포인트 | 3단 공격 | 스파이크 득점 RL/상대 | 서브 에이스 RL/상대 | 오류 | 데드볼 | 통과 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for name in ("baseline", "receive", "serve", "toss", "spike", "integrated"):
        if name not in records:
            continue
        row = records[name]
        lines.append(
            f"| {name} | {row['completed']:.0f}/100 | {row['win_rate']:.2%} | {row['mean_touches']:.3f} "
            f"| {row['three_hit_attacks']:.0f} | {row['rl_spike_kills']:.0f}/{row['rule_spike_kills']:.0f} "
            f"| {row['rl_aces']:.0f}/{row['rule_aces']:.0f} | {row['errors']:.0f} | {row['deadball_resets']:.0f} "
            f"| {'통과' if row['passed'] else '미통과'} |"
        )
    if baseline and "spike" in records:
        spike = records["spike"]
        lines.extend(["", f"스파이크 교체 진영의 100포인트당 직접 득점 "
                      f"{baseline['rl_spike_kills'] * 100 / max(1, baseline['points']):.2f} → "
                      f"{spike['rl_spike_kills'] * 100 / max(1, spike['points']):.2f}."])
    if manifest.get("phase") == "D":
        lines.extend(["", f"전체 승격 — **{'통과' if manifest['four_skill_promotion_passed'] else '미통과'}**. "
                      f"승격 모델 — **{', '.join(manifest['promoted_skills']) or '없음'}**. "
                      "[승격 매니페스트](models/promoted_manifest.json)"])
    if state != "검증 완료":
        lines.extend(["", "재개 명령", "", "```bash",
                      "cd /mnt/c/Users/MSI/.gemini/antigravity/scratch/volleyball-ai-3d && ~/rl/bin/python -Bu rl/train_phase_d.py --resume",
                      "```"])
    temp = REPORT.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temp.replace(REPORT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    training = {
        skill: metrics for skill in STEPS
        if (metrics := _read_json(RUN_ROOT / skill / "phase_d" / "metrics.json"))
    }
    results = MODELS / "arena_results_v2.json"
    manifest = MODELS / "promoted_manifest.json"
    if args.report_only:
        current = _read_json(manifest)
        _write_report(training, _read_json(results), current,
                      "검증 완료" if current.get("phase") == "D" else "진행 중")
        return
    try:
        for skill, steps in STEPS.items():
            _write_report(training, {}, {}, f"{skill} 학습 중")
            feeds = None
            if skill == "spike":
                SPIKE_FEEDS.parent.mkdir(parents=True, exist_ok=True)
                if not args.resume or not SPIKE_FEEDS.exists():
                    run_godot("rl/collect_spike_feeds.gd", RL / "phase_d_feed_collection.log", str(SPIKE_FEEDS))
                feeds = SPIKE_FEEDS
            training[skill] = train(skill, steps, SEED, resume=args.resume, phase_d=True, feeds=feeds)
        _write_report(training, _read_json(results), {}, "100세트 대결 검증 중")
        success = {skill: row["success_rate"] for skill, row in training.items()}
        options = ["--phase-d", f"--training-success={json.dumps(success)}"]
        if args.resume:
            options.append("--resume")
        run_godot("rl/eval_arena.gd", RL / "phase_d_arena.log", *options)
        _write_report(training, _read_json(results), _read_json(manifest), "검증 완료")
    except BaseException as failure:
        _write_report(training, _read_json(results), _read_json(manifest), f"중단 — {failure}")
        raise


if __name__ == "__main__":
    main()
