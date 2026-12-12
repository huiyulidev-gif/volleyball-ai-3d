"""CPU validation and guarded publication of the single-run skill candidates."""
import os
os.environ.pop("LD_LIBRARY_PATH", None)
os.environ["JAX_PLATFORMS"] = "cpu"
import argparse
import importlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = {"jump": ("1b_jump_v2","stage1b_jump"), "receive": ("2a_recv_v2","stage2a_receive"),
        "serve": ("2b_serv_v2","stage2b_serve")}


def rank(skill, row):
    if skill == "jump":
        return (row["landing_survival_rate"] >= .95, row["success_rate"],
                row["mean_rise_cm"], row["landing_survival_rate"])
    if skill == "receive":
        return (row["contact_rate"] >= .7, row["valid_receive_rate"], row["upward_rate"],
                row["contact_rate"], row["survival_rate"])
    return (row["inbounds_rate"], row["net_cross_rate"], row["contact_rate"], row["mean_ball_speed_mps"])


def run(skill):
    name, stem = RUNS[skill]
    folder = ROOT / "runs" / name
    evaluate = importlib.import_module("eval_" + skill).evaluate_cpu
    rows = {}
    files = sorted(folder.glob("step_*.pkl"))
    assert files and int(files[-1].stem.split("_")[1]) >= 20_000_000
    for path in [folder / "previous.pkl", *files]:
        rows[path.name] = evaluate(path, episodes=20)
        print(path.name, json.dumps(rows[path.name],allow_nan=False), flush=True)
    best = max(files, key=lambda p:rank(skill, rows[p.name]))
    row = rows[best.name]
    improved = rank(skill,row) > rank(skill,rows["previous.pkl"])
    if skill == "jump":
        improved &= row["mean_rise_cm"] > 18.593 and row["landing_survival_rate"] >= .95
    elif skill == "receive":
        improved &= row["contact_rate"] > .25 and row["upward_rate"] > 0
    else:
        improved &= row["contact_rate"] > 0
    dst = ROOT / "checkpoints" / (stem + ".pkl")
    if improved:
        assert dst.read_bytes() in [(folder/"previous.pkl").read_bytes(), best.read_bytes()]
        tmp = dst.with_suffix(".v2.tmp")
        tmp.write_bytes(best.read_bytes())
        tmp.replace(dst)
        assert dst.read_bytes() == best.read_bytes()
    result = dict(selected=best.name, promoted=improved, metrics=row, trials=rows)
    (folder/"evaluation.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("selected",best.name,"promoted",improved,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("skill",choices=RUNS)
    run(parser.parse_args().skill)
