"""Automated Stage 1A-v4 single-run & 4-config sweep runner."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "stage1a_locomotion.pkl"
CSV_PATH = ROOT / "v4_sweep_results.csv"
STEPS_DEFAULT = 45_056_000

SWEEP_CONFIGS = [
    {"name": "v4_default", "alive_weight": 1.75, "fall_penalty": 50.0, "ankle_scale": 1.0, "tracking_scale": 1.0},
    {"name": "v4_alive_up", "alive_weight": 2.15, "fall_penalty": 50.0, "ankle_scale": 1.0, "tracking_scale": 1.0},
    {"name": "v4_ankle_damp", "alive_weight": 1.75, "fall_penalty": 50.0, "ankle_scale": 1.35, "tracking_scale": 1.0},
    {"name": "v4_vel_relax", "alive_weight": 1.75, "fall_penalty": 50.0, "ankle_scale": 1.0, "tracking_scale": 0.75},
]


def _make_env() -> dict:
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.75"
    env["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _stream_cmd(cmd: list[str], env: dict) -> int:
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT.parent),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        if "iterations limit reached" in line or "To disable the print warning" in line:
            continue
        print(line, end="", flush=True)
    return proc.wait()


def _eval_and_report(run_name: str, env: dict) -> dict:
    run_dir = Path.home() / "mjx_runs" / run_name
    eval_code = (
        "import json; from pathlib import Path; import eval_locomotion as el; "
        f"el.RUN = Path.home() / 'mjx_runs' / '{run_name}'; "
        "gpu = el.evaluate_mjx(el.CHECKPOINT, el.TEST_SEED, 20); "
        "cpu = el.evaluate_cpu(el.CHECKPOINT, el.TEST_SEED, 20); "
        "nav = el.evaluate_cpu(el.CHECKPOINT, el.TEST_SEED + 1000, 20, navigate=True); "
        "el.report(cpu, gpu, nav); "
        "print('EVAL_JSON:' + json.dumps({'cpu': cpu, 'mjx': gpu, 'nav': {k: v for k, v in nav.items() if k != 'paths'}}), flush=True)"
    )
    proc = subprocess.run(
        [sys.executable, "-Bu", "-c", eval_code],
        cwd=str(ROOT.parent),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    result = {}
    for line in proc.stdout.splitlines():
        if line.startswith("EVAL_JSON:"):
            result = json.loads(line[len("EVAL_JSON:"):])
        elif "iterations limit reached" not in line and "To disable the print warning" not in line:
            print(line, flush=True)

    v3_report = ROOT / "STAGE1A_V3_REPORT.md"
    v4_report = ROOT / "STAGE1A_V4_REPORT.md"
    if v3_report.exists():
        text = v3_report.read_text(encoding="utf-8").replace("Stage 1A-v3", "Stage 1A-v4")
        v4_report.write_text(text, encoding="utf-8")
    return result


def _append_csv(row: dict) -> None:
    write_header = not CSV_PATH.exists()
    fieldnames = [
        "run_name", "alive_weight", "fall_penalty", "ankle_scale", "tracking_scale",
        "cpu_survival", "cpu_seconds", "vx_mae", "vy_mae", "nav_reach_rate", "checkpoint_path",
    ]
    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_single(steps: int) -> int:
    env = _make_env()
    cfg = SWEEP_CONFIGS[0]
    print(f"[SWEEP] run=1/1 name={cfg['name']}", flush=True)
    cmd = [
        sys.executable, "-Bu", str(ROOT / "train_locomotion.py"),
        "--run-name", "stage1a_v4",
        "--steps", str(steps),
        "--skip-smoke",
        "--alive-weight", str(cfg["alive_weight"]),
        "--fall-penalty", str(cfg["fall_penalty"]),
        "--ankle-scale", str(cfg["ankle_scale"]),
        "--tracking-scale", str(cfg["tracking_scale"]),
    ]
    rc = _stream_cmd(cmd, env)
    if rc != 0:
        return rc
    _eval_and_report("stage1a_v4", env)
    print(f"[SWEEP] completed single run -> {ROOT / 'STAGE1A_V4_REPORT.md'}", flush=True)
    return 0


def run_sweep(steps: int) -> int:
    env = _make_env()
    total = len(SWEEP_CONFIGS)
    best_score = (-1.0, -1.0, -1.0)
    best_ckpt: Path | None = None

    for idx, cfg in enumerate(SWEEP_CONFIGS, start=1):
        run_name = f"stage1a_{cfg['name']}"
        print(f"[SWEEP] run={idx}/{total} name={cfg['name']}", flush=True)
        cmd = [
            sys.executable, "-Bu", str(ROOT / "train_locomotion.py"),
            "--run-name", run_name,
            "--steps", str(steps),
            "--skip-smoke",
            "--alive-weight", str(cfg["alive_weight"]),
            "--fall-penalty", str(cfg["fall_penalty"]),
            "--ankle-scale", str(cfg["ankle_scale"]),
            "--tracking-scale", str(cfg["tracking_scale"]),
        ]
        rc = _stream_cmd(cmd, env)
        if rc != 0:
            print(f"[SWEEP] run {cfg['name']} failed with code {rc}", flush=True)
            continue

        saved_ckpt = Path.home() / "mjx_runs" / run_name / "full" / "best.pkl"
        metrics = _eval_and_report(run_name, env)
        cpu = metrics.get("cpu", {})
        nav = metrics.get("nav", {})
        surv = float(cpu.get("survival", 0.0))
        secs = float(cpu.get("seconds", 0.0))
        errs = cpu.get("errors", [9.9, 9.9, 9.9])
        reach = float(nav.get("reach_rate", 0.0))

        _append_csv({
            "run_name": cfg["name"],
            "alive_weight": cfg["alive_weight"],
            "fall_penalty": cfg["fall_penalty"],
            "ankle_scale": cfg["ankle_scale"],
            "tracking_scale": cfg["tracking_scale"],
            "cpu_survival": f"{surv:.4f}",
            "cpu_seconds": f"{secs:.3f}",
            "vx_mae": f"{float(errs[0]):.4f}",
            "vy_mae": f"{float(errs[1]):.4f}",
            "nav_reach_rate": f"{reach:.4f}",
            "checkpoint_path": str(saved_ckpt),
        })

        score = (surv, secs, reach)
        if score > best_score and saved_ckpt.exists():
            best_score = score
            best_ckpt = saved_ckpt

    if best_ckpt is not None and best_ckpt.exists():
        tmp = CHECKPOINT.with_suffix(".tmp")
        shutil.copyfile(best_ckpt, tmp)
        tmp.replace(CHECKPOINT)
        print(f"[SWEEP] Best checkpoint ({best_score[0]:.0%} survival) -> {CHECKPOINT}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["single", "sweep"], default="single")
    parser.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    args = parser.parse_args()
    if args.mode == "single":
        return run_single(args.steps)
    return run_sweep(args.steps)


if __name__ == "__main__":
    raise SystemExit(main())
