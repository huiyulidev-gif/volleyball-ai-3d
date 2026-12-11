"""Dummy UDP sender for testing view/MjxViewer.tscn on 127.0.0.1:4242."""
import json
import math
import socket
import time

HOST = "127.0.0.1"
PORT = 4242


def make_packet(step: int, t: float) -> dict:
    jump_z = max(0.0, 0.35 * math.sin(t * 3.0))
    w = t * 4.5
    px, py = -2.0 + 0.5 * math.sin(t * 0.8), 0.0

    key_points = {
        "pelvis": [px, py, 0.95 + jump_z],
        "torso": [px, py, 1.38 + jump_z],
        "head": [px, py, 1.66 + jump_z],
        "l_shoulder": [px, py + 0.18, 1.45 + jump_z],
        "l_elbow": [px + 0.14 * math.cos(w), py + 0.34, 1.35 + 0.25 * math.sin(w) + jump_z],
        "l_hand": [px + 0.22 * math.cos(w), py + 0.44, 1.48 + 0.45 * math.sin(w) + jump_z],
        "r_shoulder": [px, py - 0.18, 1.45 + jump_z],
        "r_elbow": [px + 0.14 * math.cos(w), py - 0.34, 1.35 + 0.25 * math.cos(w) + jump_z],
        "r_hand": [px + 0.22 * math.cos(w), py - 0.44, 1.48 + 0.45 * math.cos(w) + jump_z],
        "l_hip": [px, py + 0.10, 0.90 + jump_z],
        "l_knee": [px + 0.14 * abs(math.sin(w)), py + 0.11, 0.50 + jump_z * 1.15],
        "l_foot": [px - 0.04 * abs(math.sin(w)), py + 0.11, 0.08 + jump_z * 1.3],
        "r_hip": [px, py - 0.10, 0.90 + jump_z],
        "r_knee": [px + 0.14 * abs(math.sin(w)), py - 0.11, 0.50 + jump_z * 1.15],
        "r_foot": [px - 0.04 * abs(math.sin(w)), py - 0.11, 0.08 + jump_z * 1.3],
    }

    return {
        "step": step,
        "mode": "stage1_locomotion_test",
        "target_pos": [-1.2, 0.5, 0.0],
        "ball_pos": [px + 0.6, 0.0, 2.2 + 0.4 * math.sin(t * 2.5)],
        "players": [
            {
                "id": 0,
                "team": 0,
                "root_pos": [px, py, 0.95 + jump_z],
                "root_quat": [1.0, 0.0, 0.0, 0.0],
                "joints": [0.0] * 23,
                "key_points": key_points,
            }
        ],
    }


def main() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    t0 = time.time()
    step = 0
    print(f"Sending dummy MJX packets to {HOST}:{PORT} ...", flush=True)
    try:
        while step < 360:
            t = time.time() - t0
            pkt = make_packet(step, t)
            sock.sendto(json.dumps(pkt).encode("utf-8"), (HOST, PORT))
            step += 1
            time.sleep(1.0 / 60.0)
    finally:
        sock.close()


if __name__ == "__main__":
    main()
