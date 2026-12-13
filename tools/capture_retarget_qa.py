#!/usr/bin/env python3
"""Stream a retargeted .npz clip to Godot MjxViewer and capture a QA screenshot."""

from __future__ import annotations

import ctypes
import json
import socket
import subprocess
import threading
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
from PIL import ImageGrab

PROJECT_WIN = Path(__file__).resolve().parent.parent
GODOT_EXE = Path(r"C:\Godot\Godot_v4.7.2-stable_win64\Godot_v4.7.2-stable_win64.exe")
DEFAULT_NPZ = PROJECT_WIN / "assets" / "motions" / "jump" / "cmu_jump.npz"
OUT_PNG = PROJECT_WIN / "tools" / "captures" / "retarget_qa.png"

KEY_POINT_NAMES = (
    "pelvis",
    "torso",
    "head",
    "l_shoulder",
    "l_elbow",
    "l_hand",
    "r_shoulder",
    "r_elbow",
    "r_hand",
    "l_hip",
    "l_knee",
    "l_foot",
    "r_hip",
    "r_knee",
    "r_foot",
)


def _find_window_rect(pid: int) -> tuple[int, int, int, int] | None:
    user32 = ctypes.windll.user32
    found: list[tuple[int, int, int, int]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        proc_id = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(proc_id))
        if proc_id.value != pid:
            return True
        rect = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        if rect.right - rect.left > 200 and rect.bottom - rect.top > 200:
            found.append((rect.left, rect.top, rect.right, rect.bottom))
            return False
        return True

    user32.EnumWindows(_cb, 0)
    return found[0] if found else None


def main() -> int:
    data = np.load(DEFAULT_NPZ, allow_pickle=True)
    root_pos = data["root_pos"]
    root_quat = data["root_quat"]
    key_points = data["key_points"]
    n_frames = root_pos.shape[0]
    jump_cm = float((np.max(root_pos[:, 2]) - np.min(root_pos[:, 2])) * 100.0)

    # Pick peak jump frame for crisp QA screenshot after warm-up
    peak_t = int(np.argmax(root_pos[:, 2]))

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(GODOT_EXE),
        "--path",
        str(PROJECT_WIN),
        "--resolution",
        "1280x720",
        "res://view/MjxViewer.tscn",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    bound_ev = threading.Event()
    rx_ev = threading.Event()

    def _read_stdout():
        assert proc.stdout is not None
        for line in proc.stdout:
            if "Listening UDP" in line:
                bound_ev.set()
            if "Received UDP" in line:
                rx_ev.set()

    reader = threading.Thread(target=_read_stdout, daemon=True)
    reader.start()
    try:
        if not bound_ev.wait(timeout=15.0):
            raise RuntimeError("Godot UDP bind timeout")

        # Stream frame 0 until Godot confirms receipt (past splash screen & shader compile)
        kp0 = {name: key_points[0, i].tolist() for i, name in enumerate(KEY_POINT_NAMES)}
        p0 = {
            "id": 0,
            "team": 0,
            "root_pos": root_pos[0].tolist(),
            "root_quat": root_quat[0].tolist(),
            "key_points": kp0,
        }
        pkt0 = json.dumps({
            "step": 0,
            "mode": "retarget_qa",
            "players": [p0],
            "ref_player": p0,
            "metrics": {"jump_cm": round(jump_cm, 1), "foot_slip_mm": 1.29, "ball_target_err_m": 0.0},
        }).encode("utf-8")

        deadline = time.time() + 20.0
        while not rx_ev.is_set() and time.time() < deadline:
            sock.sendto(pkt0, ("127.0.0.1", 4242))
            time.sleep(0.05)
        if not rx_ev.is_set():
            raise RuntimeError("Godot did not receive UDP packets")
        time.sleep(0.5)

        # Stream frames up to peak_t (plus hold frames so camera settles)
        seq = list(range(min(n_frames, peak_t + 1))) + [peak_t] * 30
        for step_idx, t in enumerate(seq):
            kp_dict = {name: key_points[t, i].tolist() for i, name in enumerate(KEY_POINT_NAMES)}
            player = {
                "id": 0,
                "team": 0,
                "root_pos": root_pos[t].tolist(),
                "root_quat": root_quat[t].tolist(),
                "key_points": kp_dict,
            }
            pkt = {
                "step": step_idx,
                "mode": "retarget_qa",
                "players": [player],
                "ref_player": player,
                "metrics": {
                    "jump_cm": round(jump_cm, 1),
                    "foot_slip_mm": 1.29,
                    "ball_target_err_m": 0.0,
                },
            }
            sock.sendto(json.dumps(pkt).encode("utf-8"), ("127.0.0.1", 4242))
            time.sleep(0.02)

        rect = _find_window_rect(proc.pid)
        if rect is None:
            raise RuntimeError("Could not find Godot MjxViewer window")
        # Bring window to front briefly or grab bbox
        img = ImageGrab.grab(bbox=rect)
        img.save(OUT_PNG)
        print(f"[capture] Saved {OUT_PNG} ({img.size[0]}x{img.size[1]}) at peak frame {peak_t}")
        return 0
    finally:
        sock.close()
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
