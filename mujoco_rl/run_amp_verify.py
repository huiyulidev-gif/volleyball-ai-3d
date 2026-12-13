"""Run from WSL with ~/mjx/bin/python run_amp_verify.py."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PYTHON = Path.home() / "mjx/bin/python"
STEPS = 20_000_000
ENV = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false",
           XLA_PYTHON_CLIENT_MEM_FRACTION="0.75", JAX_DEFAULT_MATMUL_PRECISION="highest")
ENV.pop("LD_LIBRARY_PATH", None)
ENV.pop("JAX_PLATFORMS", None)


def compare(skill, candidate, live, eligible=True):
    # Isolate CPU JAX from the GPU training processes.
    code = """
import json, sys
from pathlib import Path
if sys.argv[1] == 'receive':
    from eval_receive import evaluate_cpu
    def score(path):
        m = evaluate_cpu(path, episodes=20)
        return [m['valid_receive_rate']], m['valid_receive_rate']
else:
    from eval_locomotion import evaluate_cpu, TEST_SEED, cpu_rank
    def score(path):
        m = evaluate_cpu(path, TEST_SEED + 3000, 20)
        return cpu_rank({'cpu': m}), m['survival']
print(json.dumps([score(Path(p)) for p in sys.argv[2:]], allow_nan=False))
"""
    out = subprocess.check_output([PYTHON, "-B", "-c", code, skill, live, candidate],
                                  cwd=ROOT, env=dict(ENV, JAX_PLATFORMS="cpu"), text=True)
    (old, before), (new, after) = json.loads(out.splitlines()[-1])
    publish = eligible and new > old
    if publish:
        tmp = live.with_suffix(".verify.tmp")
        shutil.copyfile(candidate, tmp)
        tmp.replace(live)
    label = "2A 유효 리시브율" if skill == "receive" else "1A 생존율 (CPU 종합 순위로 판정)"
    return f"| {label} | {before:.1%} → {after:.1%} | {'갱신' if publish else '유지'} |"


def train(skill, name, *flags):
    subprocess.run([PYTHON, "-Bu", f"train_{skill}.py", "--run-name", name,
                    "--steps", str(STEPS), *flags], cwd=ROOT, env=ENV, check=True)
    return ROOT / "runs" / name


def main():
    recv = train("receive", "2a_amp_recv_test", "--resume")
    candidate = recv / "best.pkl"
    if not candidate.exists():
        candidate = max(recv.glob("step_*.pkl"))
    rows = [compare("receive", candidate, ROOT / "checkpoints/stage2a_receive.pkl")]
    print(rows[0], flush=True)
    time.sleep(20)
    live = ROOT / "checkpoints/stage1a_locomotion.pkl"
    folder = train("locomotion", "1a_amp_footwork_test", "--skip-smoke",
                   "--init-checkpoint", live) / "full"
    summary = json.loads((folder / "summary.json").read_text())
    if summary["actual_steps"] < STEPS:
        raise RuntimeError("Incomplete 1A run")
    candidate = folder / "best.pkl"
    if not summary["passed"]:
        candidate = folder / f"step_{summary['actual_steps']:09d}.pkl"
    rows.append(compare("locomotion", candidate, live, summary["passed"]))
    print(rows[-1], flush=True)
    (ROOT / "AMP_VERIFY_REPORT.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
