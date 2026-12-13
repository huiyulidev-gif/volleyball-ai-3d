"""Terminal-style Tkinter dashboard for Stage 1A-v4 MuJoCo MJX training & Xbot viewer."""
import queue
import socket
import re
import subprocess
import threading
import time
import tkinter as tk
from tkinter import scrolledtext
from pathlib import Path

PROJECT_WIN = Path(r"C:\Users\MSI\.gemini\antigravity\scratch\volleyball-ai-3d")
PROJECT_WSL = "/mnt/c/Users/MSI/.gemini/antigravity/scratch/volleyball-ai-3d"
GODOT_EXE = r"C:\Godot\Godot_v4.7.2-stable_win64\Godot_v4.7.2-stable_win64.exe"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# NAT isolates WSL loopback. Forward complete UDP datagrams through wsl.exe
# stdout, then send them to Windows loopback without opening firewall rules.
# Run inside WSL. Match the interpreter's actual script, project and exact flag.
STOP_STREAMS = r"""
import os, signal, time
from pathlib import Path
root = Path.cwd().resolve()
scripts = {(root / "mujoco_rl" / ("eval_" + name + ".py")).resolve()
           for name in ("locomotion", "jump", "receive", "serve", 'toss', 'spike', 'block', 'dig', 'getup', 'jump_serve', 'tip')}
def matches(proc):
    try:
        if proc.stat().st_uid != os.getuid() or not (proc / "exe").resolve().name.startswith("python"):
            return False
        args = (proc / "cmdline").read_bytes().decode().split(chr(0))[1:]
        if "--stream-udp" not in args:
            return False
        script = next((v for v in args if v and not v.startswith("-")), "")
        return ((proc / "cwd").resolve() / script).resolve() in scripts
    except (OSError, UnicodeError):
        return False
targets = [p for p in Path("/proc").glob("[0-9]*") if matches(p)]
for sig in (signal.SIGTERM, signal.SIGKILL):
    for proc in targets:
        if matches(proc):
            try:
                os.kill(int(proc.name), sig)
            except ProcessLookupError:
                pass
    if not targets:
        break
    for _ in range(20):
        if not any(map(matches, targets)):
            break
        time.sleep(.05)
"""

UDP_BRIDGE = r"""
import json, socket, subprocess, sys
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as listener:
    listener.bind(("127.0.0.1", 4242))
    listener.settimeout(0.2)
    child = subprocess.Popen([sys.executable, "-Bu", "mujoco_rl/eval_" + sys.argv[1] + ".py",
                              "--stream-udp"], stdout=sys.stderr)
    try:
        while True:
            try:
                packet = listener.recv(65535)
            except socket.timeout:
                if child.poll() is not None:
                    break
                continue
            try:
                obj = json.loads(packet)
            except (ValueError, UnicodeError):
                continue
            if isinstance(obj, dict) and obj.get("players"):
                print("MJX_FRAME " + json.dumps(obj, separators=(",", ":")), flush=True)
            if child.poll() is not None:
                break
        sys.exit(child.wait())
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()
"""

BG = "#0C0C0C"
PANEL_BG = "#141414"
FG_GREEN = "#00FF66"
FG_CYAN = "#33E6FF"
FG_YELLOW = "#FFD633"
FG_RED = "#FF4D4D"
FG_GRAY = "#999999"
FONT_MONO = ("Consolas", 10)
FONT_MONO_BOLD = ("Consolas", 10, "bold")

RE_SWEEP = re.compile(r"\[SWEEP\]\s+run=(\d+)/(\d+)\s+name=(\S+)")
RE_PROGRESS = re.compile(r"\[PROGRESS\]\s+step=(\d+)\s+total=(\d+)\s+sps=([\d.]+)\s+reward=([-\d.]+)")


def fmt_hm(seconds: float) -> str:
    if seconds < 0 or seconds > 86400 * 7:
        return "--시간 --분"
    total_min = int(round(seconds / 60.0))
    hrs, mins = divmod(total_min, 60)
    return f"{hrs}시간 {mins:02d}분"


def ascii_bar(pct: float, width: int = 24) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round(width * clamped / 100.0))
    return "[" + ("█" * filled) + ("░" * (width - filled)) + f"] {clamped:5.1f}%"


class MjxDashboard:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("VOLLEYBALL-AI 3D // MJX TERMINAL DASHBOARD")
        self.root.configure(bg=BG)
        self.root.geometry("980x680")

        self.proc: subprocess.Popen | None = None
        self.viewer_proc: subprocess.Popen | None = None
        self.viewer_stream = None
        self.viewer_lock = threading.Lock()
        self.viewer_cancel = threading.Event()
        self.bridge_proc = None
        self.log_queue: queue.Queue[str] = queue.Queue()

        self.is_running = False
        self.is_sweep = False
        self.run_idx = 1
        self.run_total = 1
        self.run_name = "idle"
        self.step = 0
        self.total_steps = 45_056_000
        self.sps = 0.0
        self.reward = 0.0
        self.job_start_ts = 0.0
        self.run_start_ts = 0.0
        self.gpu_text = "GPU: probing..."

        self._build_ui()
        self.root.after(200, self._drain_logs)
        self.root.after(1000, self._tick_status)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        btn_frame = tk.Frame(self.root, bg=BG, padx=10, pady=4)
        btn_frame.pack(fill=tk.X)
        btn_frame2 = tk.Frame(self.root, bg=BG, padx=10)
        btn_frame2.pack(fill=tk.X, pady=(0, 8))

        buttons_row1 = [
            ("[▶ v4 단발 학습 (~15분)]", self.start_single, FG_GREEN),
            ("[▶ 야간 4종 스윕 (~1시간)]", self.start_sweep, FG_CYAN),
            ("[▶ 12시간 마라톤 (1A→1B→리시브→서브)]", self.start_marathon, FG_GREEN),
            ("[▶ 마라톤 1B 이어하기 (1B→2A→2B)]", self.start_marathon_1b, FG_CYAN),
        ]
        buttons_row2 = [
            ("[■ 강제종료 (KILL)]", self.kill_all, FG_RED),
            ("[📊 즉시 평가]", self.run_eval, FG_YELLOW),
            ("[🤖 Xbot 뷰어]", self.launch_viewer, FG_CYAN),
            ("[▶ AMP 검증 (2A+1A)]", self.start_amp_verify, FG_GREEN),
            ("[▶ AMP 장기 본학습 (1A→1B→2A)]", self.start_amp_long_train, FG_GREEN),
        ]
        viewer_row = tk.Frame(self.root, bg=BG, padx=10)
        viewer_row.pack(fill=tk.X, pady=(0, 8))
        view_buttons = [
            ("[👀 보행 보기]", lambda: self.launch_viewer("locomotion"), FG_CYAN),
            ("[👀 점프 보기]", lambda: self.launch_viewer("jump"), FG_CYAN),
            ("[👀 리시브 보기]", lambda: self.launch_viewer("receive"), FG_CYAN),
            ("[👀 서브 보기]", lambda: self.launch_viewer("serve"), FG_CYAN),
            ("[👀 토스]", lambda: self.launch_viewer("toss"), FG_CYAN),
            ("[👀 스파이크]", lambda: self.launch_viewer("spike"), FG_CYAN),
            ("[👀 블로킹]", lambda: self.launch_viewer("block"), FG_CYAN),
            ("[👀 디그]", lambda: self.launch_viewer("dig"), FG_CYAN),
            ("[👀 기상]", lambda: self.launch_viewer("getup"), FG_CYAN),
            ("[👀 점프서브]", lambda: self.launch_viewer("jump_serve"), FG_CYAN),
            ("[👀 페인트]", lambda: self.launch_viewer("tip"), FG_CYAN),
            ("[👀 모션 QA 보기]", lambda: self.launch_viewer("motion_qa"), FG_YELLOW),
            ("[■ 뷰어 닫기]", self.close_viewer, FG_RED),
        ]
        skill_row = tk.Frame(self.root, bg=BG, padx=10)
        skill_row.pack(fill=tk.X, pady=(0, 8))
        for frame, row_btns in ((btn_frame, buttons_row1), (btn_frame2, buttons_row2),
                                (viewer_row, view_buttons[:4] + view_buttons[11:]),
                                (skill_row, view_buttons[4:11])):
            for label, cmd, color in row_btns:
                tk.Button(
                    frame, text=label, command=cmd,
                    bg=PANEL_BG, fg=color, activebackground="#222222", activeforeground=color,
                    font=FONT_MONO_BOLD, relief=tk.FLAT, bd=1, padx=8, pady=5, cursor="hand2"
                ).pack(side=tk.LEFT, padx=4)

        status_frame = tk.Frame(self.root, bg=PANEL_BG, padx=12, pady=10, highlightbackground="#2B2B2B", highlightthickness=1)
        status_frame.pack(fill=tk.X, padx=10, pady=(0, 8))

        self.lbl_run = tk.Label(status_frame, text="STATE: IDLE", bg=PANEL_BG, fg=FG_CYAN, font=FONT_MONO_BOLD, anchor="w")
        self.lbl_run.pack(fill=tk.X)

        self.lbl_bar = tk.Label(status_frame, text=ascii_bar(0.0), bg=PANEL_BG, fg=FG_GREEN, font=("Consolas", 12, "bold"), anchor="w")
        self.lbl_bar.pack(fill=tk.X, pady=3)

        self.lbl_metrics = tk.Label(status_frame, text="STEP: 0 / 45,056,000  |  SPS: 0.0  |  REWARD: 0.00", bg=PANEL_BG, fg=FG_YELLOW, font=FONT_MONO, anchor="w")
        self.lbl_metrics.pack(fill=tk.X)

        self.lbl_eta = tk.Label(status_frame, text="ELAPSED: 0시간 00분  |  ETA: --시간 --분", bg=PANEL_BG, fg=FG_GREEN, font=FONT_MONO, anchor="w")
        self.lbl_eta.pack(fill=tk.X, pady=(2, 0))

        self.lbl_gpu = tk.Label(status_frame, text=self.gpu_text, bg=PANEL_BG, fg=FG_GRAY, font=FONT_MONO, anchor="w")
        self.lbl_gpu.pack(fill=tk.X, pady=(4, 0))

        self.log_box = scrolledtext.ScrolledText(
            self.root, bg=BG, fg=FG_GREEN, insertbackground=FG_GREEN,
            font=FONT_MONO, relief=tk.FLAT, bd=0, padx=10, pady=8
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

    def append_log(self, text: str) -> None:
        self.log_queue.put(text)

    def _drain_logs(self) -> None:
        while not self.log_queue.empty():
            line = self.log_queue.get_nowait()
            self._parse_line(line)
            self.log_box.insert(tk.END, line)
            self.log_box.see(tk.END)
        self.root.after(150, self._drain_logs)

    def _parse_line(self, line: str) -> None:
        m_sweep = RE_SWEEP.search(line)
        if m_sweep:
            self.run_idx = int(m_sweep.group(1))
            self.run_total = int(m_sweep.group(2))
            self.run_name = m_sweep.group(3)
            self.step = 0
            self.run_start_ts = time.monotonic()
            return
        m_prog = RE_PROGRESS.search(line)
        if m_prog:
            self.step = int(m_prog.group(1))
            self.total_steps = max(1, int(m_prog.group(2)))
            self.sps = float(m_prog.group(3))
            self.reward = float(m_prog.group(4))

    def _wsl_python_cmd(self, py_args: str) -> list[str]:
        bash_cmd = (
            f"cd {PROJECT_WSL} && source ~/mjx/bin/activate && unset LD_LIBRARY_PATH && "
            "export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 "
            f"JAX_DEFAULT_MATMUL_PRECISION=highest && PYTHONPATH={PROJECT_WSL}/mujoco_rl python -Bu {py_args}"
        )
        return ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-c", bash_cmd]

    def _launch_bg(self, cmd: list[str], title: str, is_sweep: bool = False) -> None:
        if self.is_running:
            self.append_log(f"[WARN] 이미 작업이 실행 중입니다. 중복 실행이 차단되었습니다.\n")
            return
        self.is_running = True
        self.is_sweep = is_sweep
        self.step = 0
        self.sps = 0.0
        self.job_start_ts = time.monotonic()
        self.run_start_ts = self.job_start_ts
        self.run_name = title
        self.append_log(f"\n=== START: {title} ===\n")

        def worker() -> None:
            try:
                self.proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                    creationflags=NO_WINDOW,
                )
                assert self.proc.stdout is not None
                for line in self.proc.stdout:
                    self.append_log(line)
                rc = self.proc.wait()
                self.append_log(f"\n=== FINISHED ({title}) exit={rc} ===\n")
            except Exception as exc:
                self.append_log(f"\n[ERROR] {exc}\n")
            finally:
                self.proc = None
                self.is_running = False

        threading.Thread(target=worker, daemon=True).start()

    def start_single(self) -> None:
        self.run_idx, self.run_total = 1, 1
        self._launch_bg(self._wsl_python_cmd("mujoco_rl/run_v4_sweep.py --mode single"), "v4_single", is_sweep=False)

    def start_sweep(self) -> None:
        self.run_idx, self.run_total = 1, 4
        self._launch_bg(self._wsl_python_cmd("mujoco_rl/run_v4_sweep.py --mode sweep"), "v4_sweep", is_sweep=True)

    def start_marathon(self) -> None:
        self.run_idx, self.run_total = 1, 16
        self._launch_bg(self._wsl_python_cmd("mujoco_rl/run_12h_marathon.py"), "marathon_12h", is_sweep=True)

    def start_marathon_1b(self) -> None:
        self.run_idx, self.run_total = 1, 12
        self._launch_bg(self._wsl_python_cmd("mujoco_rl/run_12h_marathon.py --start-phase 1B"), "marathon_1b", is_sweep=True)

    def run_eval(self) -> None:
        self.run_idx, self.run_total = 1, 1
        self._launch_bg(self._wsl_python_cmd("mujoco_rl/eval_locomotion.py"), "eval_locomotion", is_sweep=False)

    def start_amp_verify(self) -> None:
        self.run_idx, self.run_total = 1, 2
        self._launch_bg(self._wsl_python_cmd("mujoco_rl/run_amp_verify.py"), "amp_verify_2a_1a", is_sweep=True)

    def start_amp_long_train(self) -> None:
        self.run_idx, self.run_total = 1, 3
        self._launch_bg(self._wsl_python_cmd("mujoco_rl/run_amp_long_train.py"), "amp_long_1a_1b_2a", is_sweep=True)

    def launch_viewer(self, skill="locomotion"):
        self._request_viewer(skill)

    def close_viewer(self):
        self._request_viewer(None)

    def _request_viewer(self, skill):
        self.viewer_cancel.set()
        cancel = self.viewer_cancel = threading.Event()
        self.viewer_stream = threading.Thread(
            target=self._switch_viewer, args=(skill, cancel), daemon=skill is not None)
        self.viewer_stream.start()

    def _stop_viewers(self):
        # Only standalone MjxViewer instances, never the editor or other scenes.
        import psutil
        for proc in psutil.process_iter(["name"]):
            if not (proc.info["name"] or "").lower().startswith("godot"):
                continue
            try:
                args = proc.cmdline()
                if "--editor" in args or "-e" in args or "--path" not in args:
                    continue
                path = Path(args[args.index("--path") + 1])
                if path.resolve() != PROJECT_WIN.resolve() or "res://view/MjxViewer.tscn" not in args:
                    continue
                proc.terminate()
                proc.wait(3)
            except (psutil.NoSuchProcess, psutil.AccessDenied, IndexError):
                continue
        self.viewer_proc = None
        result = subprocess.run(self._wsl_python_cmd("-"), input=STOP_STREAMS,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", timeout=15, creationflags=NO_WINDOW)
        if result.returncode:
            raise RuntimeError(result.stdout)
        if self.bridge_proc and self.bridge_proc.poll() is None:
            try:
                self.bridge_proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                # Only this dashboard's relay client, never the training client.
                self.bridge_proc.terminate()
                self.bridge_proc.wait(timeout=3)
        self.bridge_proc = None

    def _switch_viewer(self, skill, cancel):
        try:
            with self.viewer_lock:
                if cancel.is_set():
                    return
                self._stop_viewers()
                if not skill:
                    self.append_log("[VIEWER] 뷰어와 스트림을 닫았습니다.\n")
                    return
                if cancel.is_set():
                    return
                ready, received = threading.Event(), threading.Event()
                self.append_log(f"[VIEWER] {skill} · Godot 시작\n")
                viewer = self.viewer_proc = subprocess.Popen(
                    [GODOT_EXE, "--path", str(PROJECT_WIN), "res://view/MjxViewer.tscn"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    encoding="utf-8", errors="replace")
                threading.Thread(target=self._viewer_logs,
                                 args=(viewer, ready, received), daemon=True).start()
                if cancel.wait(1.5):
                    return
                for _ in range(100):
                    if cancel.is_set():
                        return
                    if viewer.poll() is not None:
                        raise RuntimeError(f"Godot exited: {viewer.returncode}")
                    if ready.wait(.1):
                        break
                else:
                    raise RuntimeError("Godot UDP 4242 bind timeout")
                if skill == "motion_qa":
                    self._stream_motion_qa(viewer, received, cancel)
                    return
                self.append_log(f"[WSL] eval_{skill}.py --stream-udp · 모델 로딩 중\n")
                bridge = self.bridge_proc = subprocess.Popen(
                    self._wsl_python_cmd("- " + skill), stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
                bridge.stdin.write(UDP_BRIDGE)
                bridge.stdin.close()
            self._relay_viewer(skill, viewer, bridge, received, cancel)
        except Exception as exc:
            if not cancel.is_set():
                self.append_log(f"[ERROR] Viewer: {exc}\n")

    def _viewer_logs(self, proc, ready, received):
        for line in proc.stdout:
            if "[MjxViewer] Listening UDP" in line:
                ready.set()
            if "[MjxViewer] Received" in line:
                received.set()
            self.append_log(line)
        ready.clear()

    def _relay_viewer(self, skill, viewer, bridge, received, cancel):
        frames = []
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            addr = ("127.0.0.1", 4242)
            for line in bridge.stdout:
                if cancel.is_set():
                    # Drain the pipe while WSL exits or wsl.exe can block on writes.
                    continue
                if viewer.poll() is not None:
                    with self.viewer_lock:
                        if not cancel.is_set():
                            self.close_viewer()
                    continue
                if line.startswith("MJX_FRAME "):
                    payload = line[10:].strip().encode()
                    frames.append(payload)
                    udp.sendto(payload, addr)
                else:
                    self.append_log(line)
            rc = bridge.wait()
            if cancel.is_set():
                return
            if rc or not frames or not received.wait(2):
                self.append_log(f"[ERROR] UDP 4242: {len(frames)} forwarded, Godot RX={received.is_set()}, exit={rc}\n")
                return
            self.append_log(f"[VIEWER] {skill} · Godot 수신 확인, {len(frames)}프레임 반복 재생\n")
            # Reuse the original CPU trajectory until switched or closed.
            hz = 60 if skill == "locomotion" else 50
            while not cancel.wait(.6) and viewer.poll() is None:
                start = time.monotonic()
                for index, payload in enumerate(frames):
                    if cancel.wait(max(0., start + index / hz - time.monotonic())) or viewer.poll() is not None:
                        return
                    udp.sendto(payload, addr)

    def _stream_motion_qa(self, viewer, received, cancel) -> None:
        import numpy as np

        motions_dir = PROJECT_WIN / "assets" / "motions"
        npz_files = sorted(motions_dir.rglob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not npz_files:
            self.append_log("[ERROR] assets/motions/ 에 .npz 파일이 없습니다.\n")
            return
        latest = npz_files[0]
        data = np.load(latest, allow_pickle=True)
        kp_names = (
            "pelvis", "torso", "head",
            "l_shoulder", "l_elbow", "l_hand",
            "r_shoulder", "r_elbow", "r_hand",
            "l_hip", "l_knee", "l_foot",
            "r_hip", "r_knee", "r_foot",
        )
        root_pos = data["root_pos"]
        root_quat = data["root_quat"]
        key_points = data["key_points"]
        fps = int(data["fps"]) if "fps" in data else 50
        jump_cm = round(float((np.max(root_pos[:, 2]) - np.min(root_pos[:, 2])) * 100.0), 1)
        frames = []
        for t in range(root_pos.shape[0]):
            kp_dict = {name: key_points[t, i].tolist() for i, name in enumerate(kp_names)}
            player = {
                "id": 0, "team": 0,
                "root_pos": root_pos[t].tolist(),
                "root_quat": root_quat[t].tolist(),
                "key_points": kp_dict,
            }
            pkt = {
                "step": t,
                "mode": f"motion_qa:{latest.stem}",
                "players": [player],
                "ref_player": player,
                "metrics": {"jump_cm": jump_cm, "foot_slip_mm": 0.0, "ball_target_err_m": 0.0},
            }
            frames.append(json.dumps(pkt, separators=(",", ":")).encode("utf-8"))
        self.append_log(f"[VIEWER] motion_qa · {latest.relative_to(PROJECT_WIN)} ({len(frames)}프레임 @ {fps}Hz, R키 나란히/겹쳐보기)\n")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            addr = ("127.0.0.1", 4242)
            while not cancel.is_set() and viewer.poll() is None:
                start = time.monotonic()
                for index, payload in enumerate(frames):
                    if cancel.wait(max(0., start + index / max(1, fps) - time.monotonic())) or viewer.poll() is not None:
                        return
                    udp.sendto(payload, addr)
                if not received.is_set():
                    received.wait(0.5)

    def kill_all(self) -> None:
        if self.proc is not None:
            try:
                self.proc.kill()
            except Exception:
                pass
            self.proc = None
        if self.viewer_proc is not None:
            try:
                self.viewer_proc.kill()
            except Exception:
                pass
            self.viewer_proc = None
        subprocess.run(
            ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-c", "pkill -9 -f 'train_locomotion.py|run_v4_sweep.py|eval_locomotion.py|run_12h_marathon.py|run_amp_long_train.py|run_amp_verify.py|train_jump.py|train_receive.py|train_serve.py|eval_jump.py|eval_receive.py|eval_serve.py' || true"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW,
        )
        self.is_running = False
        self.append_log("\n[KILL] 로컬 서브프로세스 및 WSL2 학습 프로세스를 강제 종료했습니다.\n")

    def _poll_gpu(self) -> None:
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=2,
                creationflags=NO_WINDOW,
            )
            if res.returncode == 0 and res.stdout.strip():
                parts = [p.strip() for p in res.stdout.strip().split(",")]
                if len(parts) >= 5:
                    self.gpu_text = f"GPU: {parts[0]}  |  TEMP: {parts[1]}°C  |  UTIL: {parts[2]}%  |  VRAM: {parts[3]} / {parts[4]} MiB"
        except Exception:
            pass

    def _tick_status(self) -> None:
        threading.Thread(target=self._poll_gpu, daemon=True).start()
        pct = (100.0 * self.step / self.total_steps) if self.total_steps > 0 else 0.0
        state_str = f"RUNNING ({self.run_idx}/{self.run_total} {self.run_name})" if self.is_running else "IDLE"
        self.lbl_run.config(text=f"STATE: {state_str}")
        self.lbl_bar.config(text=ascii_bar(pct))
        self.lbl_metrics.config(text=f"STEP: {self.step:,} / {self.total_steps:,}  |  SPS: {self.sps:,.1f}  |  REWARD: {self.reward:.2f}")

        if self.is_running and self.job_start_ts > 0:
            elapsed = time.monotonic() - self.job_start_ts
            run_elapsed = time.monotonic() - self.run_start_ts
            run_eta = (run_elapsed * (self.total_steps - self.step) / self.step) if self.step > 0 else -1.0
            if self.is_sweep and self.run_total > 1:
                total_steps_all = self.total_steps * self.run_total
                done_all = self.total_steps * (self.run_idx - 1) + self.step
                total_eta = (elapsed * (total_steps_all - done_all) / done_all) if done_all > 0 else -1.0
                self.lbl_eta.config(text=f"ELAPSED: {fmt_hm(elapsed)}  |  현재 런 남은 시간: {fmt_hm(run_eta)}  |  전체 남은 시간: {fmt_hm(total_eta)}")
            else:
                self.lbl_eta.config(text=f"ELAPSED: {fmt_hm(elapsed)}  |  예상 남은 시간: {fmt_hm(run_eta)}")
        else:
            self.lbl_eta.config(text="ELAPSED: 0시간 00분  |  예상 남은 시간: --시간 --분")

        self.lbl_gpu.config(text=self.gpu_text)
        self.root.after(1000, self._tick_status)

    def _on_close(self) -> None:
        if self.viewer_proc or self.bridge_proc or (self.viewer_stream and self.viewer_stream.is_alive()):
            self.close_viewer()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = MjxDashboard(root)
    root.mainloop()
