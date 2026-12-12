"""Rank same-budget candidates by native physical outcomes before publication."""
import argparse
import json
import os
from pathlib import Path
os.environ["JAX_PLATFORMS"] = "cpu"
from importlib import import_module

ROOT = Path(__file__).resolve().parent


def select(skill):
    evaluate = import_module("eval_"+skill).evaluate_cpu
    stem = "stage2a_receive" if skill == "receive" else "stage2b_serve"
    before = ROOT / "runs" / "physics_fix" / (stem+".pkl")
    folder = ROOT / "runs" / (skill+"_elastic")
    snapshots = sorted(folder.glob("step_*.pkl"))
    if not snapshots or int(snapshots[-1].stem.split("_")[1]) < 15_000_000:
        raise RuntimeError("Training has not reached 15M")
    rows = {}
    for path in [before, *snapshots]:
        rows[path.name] = evaluate(path, episodes=20)
        print(path.name, json.dumps(rows[path.name], allow_nan=False), flush=True)

    def rank(row):
        if skill == "receive":
            return (row["valid_receive_rate"], row["upward_rate"], row["survival_rate"],
                    row["contact_rate"], -row["contact_ms"])
        return (row["inbounds_rate"], row["net_cross_rate"], row["contact_rate"],
                row["mean_ball_speed_mps"])

    best = max(snapshots, key=lambda path:rank(rows[path.name]))
    result = dict(candidate=best.name, trials=rows, metrics=rows[best.name],
                  holdout=evaluate(best, episodes=20, seed=817235))
    publish = rank(result["metrics"]) >= rank(rows[before.name])
    result["published"] = publish
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    if publish:
        target = ROOT / "checkpoints" / before.name
        if target.read_bytes() not in (before.read_bytes(), best.read_bytes()):
            raise RuntimeError("Unexpected concurrent checkpoint update")
        tmp = target.with_suffix(".elastic.tmp")
        tmp.write_bytes(best.read_bytes())
        tmp.replace(target)
    print("winner", best.name, "published", publish, "holdout", result["holdout"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("skill", choices=["receive", "serve"])
    select(parser.parse_args().skill)
