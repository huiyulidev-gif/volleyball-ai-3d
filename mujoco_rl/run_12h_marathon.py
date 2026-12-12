"""12-hour unattended marathon orchestrator: Stage 1A -> 1B -> 2A Receive -> 2B Serve."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"
CSV_PATH = ROOT / "marathon_results.csv"
REPORT_PATH = ROOT / "MARATHON_12H_REPORT.md"
COOLDOWN_SEC = 30

PHASE1_PRIMARY = [
    {"name": "1a_v4_default", "alive": 1.75, "fall": 50.0, "ankle": 1.0, "track": 1.0},
    {"name": "1a_v4_alive", "alive": 2.15, "fall": 50.0, "ankle": 1.0, "track": 1.0},
    {"name": "1a_v4_ankle", "alive": 1.75, "fall": 50.0, "ankle": 1.35, "track": 1.0},
    {"name": "1a_v4_relax", "alive": 1.75, "fall": 50.0, "ankle": 1.0, "track": 0.75},
]
PHASE1_CONSERVATIVE = [
    {"name": "1a_cons_alive25", "alive": 2.50, "fall": 55.0, "ankle": 1.40, "track": 0.65},
    {"name": "1a_cons_ankle16", "alive": 2.30, "fall": 55.0, "ankle": 1.60, "track": 0.70},
    {"name": "1a_cons_slow", "alive": 2.40, "fall": 60.0, "ankle": 1.35, "track": 0.55},
    {"name": "1a_cons_bal", "alive": 2.60, "fall": 50.0, "ankle": 1.45, "track": 0.60},
]
PHASE2_SWEEP = [
    {"name": "1b_jump_base", "jump_weight": 6.0, "fall_penalty": 50.0},
    {"name": "1b_jump_high", "jump_weight": 8.0, "fall_penalty": 50.0},
    {"name": "1b_jump_safe", "jump_weight": 5.5, "fall_penalty": 60.0},
]
PHASE3_SWEEP = [
    {"name": "2a_recv_base", "contact_weight": 8.0, "target_weight": 12.0},
    {"name": "2a_recv_touch", "contact_weight": 11.0, "target_weight": 10.0},
    {"name": "2a_recv_aim", "contact_weight": 8.0, "target_weight": 16.0},
]
PHASE4_SWEEP = [
    {"name": "2b_serv_base", "power_weight": 1.5, "inbounds_weight": 15.0},
    {"name": "2b_serv_pwr", "power_weight": 2.2, "inbounds_weight": 14.0},
    {"name": "2b_serv_acc", "power_weight": 1.2, "inbounds_weight": 20.0},
]


def _make_env() -> dict:
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.75"
    env["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _run_subprocess(cmd: list[str], env: dict) -> tuple[int, str]:
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT.parent), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        if "iterations limit reached" in line or "To disable the print warning" in line:
            continue
        print(line, end="", flush=True)
        lines.append(line)
    return proc.wait(), "".join(lines)


def _cooldown() -> None:
    print(f"[MARATHON] Cooldown {COOLDOWN_SEC}s (VRAM/RAM cleanup)...", flush=True)
    time.sleep(COOLDOWN_SEC)


def _record_row(row: dict) -> None:
    write_header = not CSV_PATH.exists()
    fields = ["phase", "run_name", "steps", "score_main", "metric_detail", "status", "checkpoint"]
    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerow(row)
    _update_report()


def _update_report() -> None:
    if not CSV_PATH.exists():
        return
    rows = list(csv.DictReader(CSV_PATH.open("r", encoding="utf-8")))
    lines = [
        "# 12시간 무인 마라톤 실행 리포트", "",
        "| Phase | Run | Steps | Main Score | Detail | Status |",
        "|---|---|---:|---:|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['phase']} | {r['run_name']} | {r['steps']} | {r['score_main']} | {r['metric_detail']} | {r['status']} |")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_1a_one(env: dict, cfg: dict, steps: int, run_idx: int, total_runs: int) -> tuple[float, Path | None]:
    run_name = cfg["name"]
    print(f"[SWEEP] run={run_idx}/{total_runs} name={run_name}", flush=True)
    cmd = [
        sys.executable, "-Bu", str(ROOT / "train_locomotion.py"),
        "--run-name", run_name, "--steps", str(steps), "--skip-smoke",
        "--alive-weight", str(cfg["alive"]), "--fall-penalty", str(cfg["fall"]),
        "--ankle-scale", str(cfg["ankle"]), "--tracking-scale", str(cfg["track"]),
    ]
    rc, _ = _run_subprocess(cmd, env)
    _cooldown()
    if rc != 0:
        _record_row({"phase": "1A", "run_name": run_name, "steps": steps, "score_main": "0.0", "metric_detail": f"exit={rc}", "status": "FAIL", "checkpoint": ""})
        return 0.0, None

    ckpt = Path.home() / "mjx_runs" / run_name / "full" / "best.pkl"
    ev_rc, ev_out = _run_subprocess([sys.executable, "-Bu", str(ROOT / "eval_locomotion.py"), "--checkpoint", str(ckpt), "--probe-cpu"], env)
    _cooldown()
    surv, secs = 0.0, 0.0
    if ev_rc == 0:
        for line in reversed(ev_out.splitlines()):
            if line.strip().startswith("{"):
                d = json.loads(line.strip())
                surv = float(d.get("survival", 0.0))
                secs = float(d.get("seconds", 0.0))
                break
    _record_row({"phase": "1A", "run_name": run_name, "steps": steps, "score_main": f"{surv:.2%}", "metric_detail": f"surv_sec={secs:.2f}s", "status": "OK", "checkpoint": str(ckpt)})
    return surv, ckpt


def _run_stage_one(env: dict, phase_label: str, train_script: str, eval_script: str, cfg: dict, steps: int, extra_args: list[str], metric_key: str, run_idx: int, total_runs: int, ckpt_out_dir_prefix: str) -> tuple[float, Path | None]:
    run_name = cfg["name"]
    print(f"[SWEEP] run={run_idx}/{total_runs} name={run_name}", flush=True)
    cmd = [sys.executable, "-Bu", str(ROOT / train_script), "--run-name", run_name, "--steps", str(steps)] + extra_args
    rc, _ = _run_subprocess(cmd, env)
    _cooldown()
    if rc != 0:
        _record_row({"phase": phase_label, "run_name": run_name, "steps": steps, "score_main": "0.0", "metric_detail": f"exit={rc}", "status": "FAIL", "checkpoint": ""})
        return 0.0, None

    ckpt = Path.home() / "mjx_runs" / run_name / "best.pkl"
    ev_rc, ev_out = _run_subprocess([sys.executable, "-Bu", str(ROOT / eval_script), "--checkpoint", str(ckpt)], env)
    _cooldown()
    score, detail = 0.0, ""
    if ev_rc == 0:
        for line in reversed(ev_out.splitlines()):
            if line.strip().startswith("{"):
                d = json.loads(line.strip())
                score = float(d.get(metric_key, 0.0))
                detail = json.dumps(d)
                break
    _record_row({"phase": phase_label, "run_name": run_name, "steps": steps, "score_main": f"{score:.2%}", "metric_detail": detail, "status": "OK", "checkpoint": str(ckpt)})
    return score, ckpt


PHASES = ("1A", "1B", "2A", "2B")
PHASE_RUN_COUNTS = {"1A": 16, "1B": 12, "2A": 8, "2B": 4}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-phase", choices=PHASES, default="1A",
                        help="Phase to start from (default: 1A; 1B skips 1A and runs 1B->2A->2B)")
    args = parser.parse_args()
    start_idx = PHASES.index(args.start_phase)

    env = _make_env()
    total_est = PHASE_RUN_COUNTS[args.start_phase]
    run_idx = 0

    # Phase 1: Stage 1A
    if start_idx <= 0:
        try:
            candidates = []
            for cfg in PHASE1_PRIMARY:
                run_idx += 1
                surv, ckpt = _run_1a_one(env, cfg, 45_056_000, run_idx, total_est)
                candidates.append((surv, cfg, ckpt))
            best_surv, best_cfg, best_ckpt = max(candidates, key=lambda x: x[0])
            if best_surv < 0.85:
                for cfg in PHASE1_CONSERVATIVE:
                    run_idx += 1
                    surv, ckpt = _run_1a_one(env, cfg, 45_056_000, run_idx, total_est)
                    candidates.append((surv, cfg, ckpt))
                best_surv, best_cfg, best_ckpt = max(candidates, key=lambda x: x[0])
            run_idx += 1
            final_cfg = dict(best_cfg, name="1a_v4_final80m")
            _, final_ckpt = _run_1a_one(env, final_cfg, 80_000_000, run_idx, total_est)
            chosen = final_ckpt if (final_ckpt and final_ckpt.exists()) else best_ckpt
            if chosen and chosen.exists():
                shutil.copyfile(chosen, CKPT_DIR / "stage1a_locomotion.pkl")
        except Exception as exc:
            print(f"[MARATHON] Phase 1 error: {exc}", flush=True)

    # Phase 2: Stage 1B
    if start_idx <= 1:
        try:
            c2 = []
            for cfg in PHASE2_SWEEP:
                run_idx += 1
                sc, ckpt = _run_stage_one(
                    env, "1B", "train_jump.py", "eval_jump.py", cfg, 30_000_000,
                    ["--jump-weight", str(cfg["jump_weight"]), "--fall-penalty", str(cfg["fall_penalty"])],
                    "success_rate", run_idx, total_est, "1b",
                )
                c2.append((sc, cfg, ckpt))
            _, best_cfg, best_ckpt = max(c2, key=lambda x: x[0])
            run_idx += 1
            fcfg = dict(best_cfg, name="1b_jump_final60m")
            _, fckpt = _run_stage_one(
                env, "1B", "train_jump.py", "eval_jump.py", fcfg, 60_000_000,
                ["--jump-weight", str(fcfg["jump_weight"]), "--fall-penalty", str(fcfg["fall_penalty"])],
                "success_rate", run_idx, total_est, "1b",
            )
            chosen = fckpt if (fckpt and fckpt.exists()) else best_ckpt
            if chosen and chosen.exists():
                shutil.copyfile(chosen, CKPT_DIR / "stage1b_jump.pkl")
        except Exception as exc:
            print(f"[MARATHON] Phase 2 error: {exc}", flush=True)

    # Phase 3: Stage 2A Receive
    if start_idx <= 2:
        try:
            c3 = []
            for cfg in PHASE3_SWEEP:
                run_idx += 1
                sc, ckpt = _run_stage_one(
                    env, "2A", "train_receive.py", "eval_receive.py", cfg, 30_000_000,
                    ["--contact-weight", str(cfg["contact_weight"]), "--target-weight", str(cfg["target_weight"])],
                    "valid_receive_rate", run_idx, total_est, "2a",
                )
                c3.append((sc, cfg, ckpt))
            _, best_cfg, best_ckpt = max(c3, key=lambda x: x[0])
            run_idx += 1
            fcfg = dict(best_cfg, name="2a_recv_final60m")
            _, fckpt = _run_stage_one(
                env, "2A", "train_receive.py", "eval_receive.py", fcfg, 60_000_000,
                ["--contact-weight", str(fcfg["contact_weight"]), "--target-weight", str(fcfg["target_weight"])],
                "valid_receive_rate", run_idx, total_est, "2a",
            )
            chosen = fckpt if (fckpt and fckpt.exists()) else best_ckpt
            if chosen and chosen.exists():
                shutil.copyfile(chosen, CKPT_DIR / "stage2a_receive.pkl")
        except Exception as exc:
            print(f"[MARATHON] Phase 3 error: {exc}", flush=True)

    # Phase 4: Stage 2B Serve
    if start_idx <= 3:
        try:
            c4 = []
            for cfg in PHASE4_SWEEP:
                run_idx += 1
                sc, ckpt = _run_stage_one(
                    env, "2B", "train_serve.py", "eval_serve.py", cfg, 30_000_000,
                    ["--power-weight", str(cfg["power_weight"]), "--inbounds-weight", str(cfg["inbounds_weight"])],
                    "inbounds_rate", run_idx, total_est, "2b",
                )
                c4.append((sc, cfg, ckpt))
            _, best_cfg, best_ckpt = max(c4, key=lambda x: x[0])
            run_idx += 1
            fcfg = dict(best_cfg, name="2b_serv_final60m")
            _, fckpt = _run_stage_one(
                env, "2B", "train_serve.py", "eval_serve.py", fcfg, 60_000_000,
                ["--power-weight", str(fcfg["power_weight"]), "--inbounds-weight", str(fcfg["inbounds_weight"])],
                "inbounds_rate", run_idx, total_est, "2b",
            )
            chosen = fckpt if (fckpt and fckpt.exists()) else best_ckpt
            if chosen and chosen.exists():
                shutil.copyfile(chosen, CKPT_DIR / "stage2b_serve.pkl")
        except Exception as exc:
            print(f"[MARATHON] Phase 4 error: {exc}", flush=True)

    print(f"[MARATHON] Completed. Report saved to {REPORT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
