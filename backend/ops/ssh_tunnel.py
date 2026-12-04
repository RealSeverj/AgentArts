"""Optional SSH reverse tunnel for the legacy fixed HTTPS relay."""
from __future__ import annotations

import shutil
import subprocess
import threading


class TunnelSupervisor:
    """Keep an SSH reverse tunnel alive in a daemon thread and close it on exit."""

    def __init__(self, *, ssh_host: str, remote_port: int, local_host: str, local_port: int):
        self.ssh_host = ssh_host
        self.remote_port = remote_port
        self.local_host = local_host
        self.local_port = local_port
        self._stop = threading.Event()
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not shutil.which("ssh"):
            raise RuntimeError("未检测到系统 ssh 命令，无法建立公网反向隧道；可改用 python run.py local。")
        self._thread = threading.Thread(target=self._loop, name="ssh-tunnel", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        cmd = [
            "ssh",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3",
            "-o", "BatchMode=yes",
            "-N",
            "-R", f"127.0.0.1:{self.remote_port}:{self.local_host}:{self.local_port}",
            self.ssh_host,
        ]
        while not self._stop.is_set():
            try:
                with self._lock:
                    if self._stop.is_set():
                        break
                    self._proc = subprocess.Popen(cmd)
                proc = self._proc
                proc.wait()
            except OSError as exc:
                print(f"[隧道] 启动失败：{exc}", flush=True)
            finally:
                with self._lock:
                    self._proc = None
            if not self._stop.is_set():
                print("[隧道] 连接已断开，3 秒后自动重连...", flush=True)
                self._stop.wait(3.0)

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
