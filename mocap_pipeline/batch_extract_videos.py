#!/usr/bin/env python3
"""Batch video -> GVHMR (~/gvhmr_env) -> Mink retarget & QA (~/mink_env) pipeline.

Place raw volleyball videos in:
  mocap_pipeline/raw_videos/{locomotion,jump,receive,serve_spike}/

Outputs QA-passed 50 Hz AMP-compatible `.npz` clips to:
  assets/motions/<category>/<clip_name>.npz
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

CATEGORIES = ("locomotion", "jump", "receive", "serve_spike")
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
RAW_ROOT = PIPELINE_DIR / "raw_videos"
RETARGET_SCRIPT = PIPELINE_DIR / "retarget_to_volley.py"

DEFAULT_GVHMR_DIR = Path.home() / "GVHMR"
DEFAULT_GVHMR_PY = Path.home() / "gvhmr_env" / "bin" / "python"
DEFAULT_MINK_PY = Path.home() / "mink_env" / "bin" / "python"


def ensure_raw_dirs() -> None:
    for cat in CATEGORIES:
        (RAW_ROOT / cat).mkdir(parents=True, exist_ok=True)


def find_smplx_npz(gvhmr_dir: Path, smplx_dir: Path | None) -> Path:
    base = smplx_dir or (gvhmr_dir / "inputs" / "checkpoints" / "body_models" / "smplx")
    return base / "SMPLX_NEUTRAL.npz"


def run_video(
    video: Path,
    category: str,
    gvhmr_dir: Path,
    gvhmr_py: Path,
    mink_py: Path,
    smplx_dir: Path | None,
    static_cam: bool,
    overwrite: bool,
) -> bool:
    out_npz = REPO_ROOT / "assets" / "motions" / category / f"{video.stem}.npz"
    if out_npz.exists() and not overwrite:
        print(f"[batch] SKIP existing: {out_npz}")
        return True

    gvhmr_out_root = gvhmr_dir / "outputs" / "volleyball_batch" / category
    gvhmr_out_root.mkdir(parents=True, exist_ok=True)
    hmr_pt = gvhmr_out_root / video.stem / "hmr4d_results.pt"

    if not hmr_pt.exists() or overwrite:
        demo_py = gvhmr_dir / "tools" / "demo" / "demo.py"
        cmd = [
            str(gvhmr_py),
            str(demo_py),
            "--video",
            str(video),
            "--output_root",
            str(gvhmr_out_root),
        ]
        if static_cam:
            cmd.append("--static_cam")
        env = os.environ.copy()
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        print(f"[batch] GVHMR extracting {category}/{video.name} ...")
        res = subprocess.run(cmd, cwd=str(gvhmr_dir), env=env)
        if res.returncode != 0 or not hmr_pt.exists():
            print(f"[batch] ERROR: GVHMR failed on {video}", file=sys.stderr)
            return False

    retarget_cmd = [
        str(mink_py),
        str(RETARGET_SCRIPT),
        "--input",
        str(hmr_pt),
        "--category",
        category,
        "--clip-name",
        video.stem,
    ]
    if smplx_dir is not None:
        retarget_cmd.extend(["--smplx-dir", str(smplx_dir)])

    print(f"[batch] Mink retargeting + QA {category}/{video.stem} ...")
    res2 = subprocess.run(retarget_cmd, cwd=str(REPO_ROOT))
    return res2.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch extract volleyball videos with GVHMR + Mink.")
    parser.add_argument("--gvhmr-dir", type=Path, default=DEFAULT_GVHMR_DIR)
    parser.add_argument("--gvhmr-python", type=Path, default=DEFAULT_GVHMR_PY)
    parser.add_argument("--mink-python", type=Path, default=DEFAULT_MINK_PY)
    parser.add_argument("--smplx-dir", type=Path, default=None)
    parser.add_argument("--static-cam", action="store_true", help="Pass --static_cam to GVHMR")
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if .npz already exists")
    args = parser.parse_args()

    ensure_raw_dirs()

    smplx_npz = find_smplx_npz(args.gvhmr_dir, args.smplx_dir)
    if not smplx_npz.exists():
        print(
            f"[batch] Missing SMPLX_NEUTRAL.npz at {smplx_npz}\n"
            "Please place SMPLX_NEUTRAL.npz there (see mocap_pipeline/SETUP_GUIDE.md).",
            file=sys.stderr,
        )
        return 1

    videos: list[tuple[str, Path]] = []
    for cat in CATEGORIES:
        for p in sorted((RAW_ROOT / cat).iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                videos.append((cat, p))

    if not videos:
        print(f"[batch] No videos found under {RAW_ROOT}/{{{','.join(CATEGORIES)}}}/")
        return 0

    ok_count = 0
    fail_count = 0
    for cat, vid in videos:
        if run_video(
            vid,
            cat,
            args.gvhmr_dir,
            args.gvhmr_python,
            args.mink_python,
            args.smplx_dir,
            args.static_cam,
            args.overwrite,
        ):
            ok_count += 1
        else:
            fail_count += 1

    print(f"[batch] Done: {ok_count} passed, {fail_count} failed.")
    return 0 if fail_count == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
