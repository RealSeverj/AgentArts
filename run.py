"""One-click launcher for the Retinal Screening & Hospital Closed-Loop System.

Usage:
    python run.py           # Start the local API and hospital portal (127.0.0.1:8000)
    python run.py doctor    # Check Python env, model weights, demo samples and LLM config
    python run.py test      # Run the unit test suite
    python run.py export --origin https://your-tunnel-url.trycloudflare.com
    python run.py up        # Start local server + optional SSH tunnel via .env.local
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parent
DEFAULT_PUBLIC_ORIGIN = "https://retina.example.com"
DEFAULT_SSH_HOST = "retina-server"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_REMOTE_PORT = 18000
DEFAULT_LLM_MODE = "auto"


def _load_local_env(root: Path = ROOT) -> list[Path]:
    """Load .env and .env.local without overriding existing shell environment variables."""
    loaded: list[Path] = []
    for name in (".env", ".env.local"):
        env_path = root / name
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                val = val[1:-1]
            if key:
                os.environ.setdefault(key, val)
        loaded.append(env_path)
    return loaded


def _env_int(name: str, fallback: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return fallback
    try:
        return int(raw)
    except ValueError:
        return fallback


def _env_str(name: str, fallback: str) -> str:
    raw = os.environ.get(name, "").strip()
    return raw or fallback


def _find_py310_python() -> Path | None:
    """Locate conda py310 interpreter when launched from another Python environment."""
    candidates = []
    env_override = os.environ.get("RETINA_PY310_PYTHON")
    if env_override:
        candidates.append(Path(env_override))
    candidates.extend([
        Path.home() / "anaconda3" / "envs" / "py310" / "python.exe",
        Path.home() / "miniconda3" / "envs" / "py310" / "python.exe",
        Path.home() / "anaconda3" / "envs" / "py310" / "bin" / "python",
        Path.home() / "miniconda3" / "envs" / "py310" / "bin" / "python",
    ])
    for item in candidates:
        if item.is_file():
            return item.resolve()
    return None


def _ensure_py310() -> None:
    if os.environ.get("RETINA_SKIP_PY310_REEXEC") == "1":
        return
    curr = Path(sys.executable).resolve()
    if "py310" in curr.as_posix().lower():
        return
    target = _find_py310_python()
    if target is None or target == curr:
        return
    env = dict(os.environ, RETINA_SKIP_PY310_REEXEC="1")
    code = subprocess.call([str(target), str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
    raise SystemExit(code)


class TunnelSupervisor:
    """Keep an SSH reverse tunnel alive in a daemon thread and close cleanly on exit."""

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


def cmd_export(origin: str) -> None:
    from agent.export_dify_workflows import export_dify_workflows, origin_url
    from portable.run import new_machine_key

    dify_dir = ROOT / "agent" / "agent_ready_local" / "dify_workflows"
    export_dify_workflows(dify_dir, origin=origin_url(origin), api_key=new_machine_key())
    print(f"[导出] 已生成 Dify 0.6.0 双应用工作流至：{dify_dir}")


def cmd_doctor() -> int:
    sys.path.insert(0, str(ROOT))
    from portable.local_llm_server import local_llm_paths

    print("=" * 64)
    print("视健康·本地开发环境自检")
    print("=" * 64)
    print(f"[Python] {sys.executable} (py310: {'是' if 'py310' in sys.executable.lower() else '否'})")

    env_local = ROOT / ".env.local"
    llm_mode = _env_str("RETINA_LLM_MODE", DEFAULT_LLM_MODE)
    maas_configured = bool(os.environ.get("MAAS_API_KEY", "").strip())
    print(f"[配置] .env.local: {'已存在' if env_local.is_file() else '未创建（可复制 .env.example 生成）'}")
    print(f"[配置] RETINA_LLM_MODE={llm_mode} | MAAS_API_KEY: {'已配置' if maas_configured else '未配置'}")

    models_ok = True
    registry_path = ROOT / "portable" / "models.json"
    if registry_path.is_file():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        for key, item in (registry.get("models") or {}).items():
            ckpt = ROOT / item["checkpoint"]
            ok = ckpt.is_file()
            models_ok = models_ok and ok
            print(f"[权重:{key}] {'就绪' if ok else '缺失'} -> {item['checkpoint']}")
    else:
        models_ok = False
        print("[权重] 缺失 portable/models.json")

    research_files = (
        ("glaucoma", "02_模型训练与评估/05_本轮训练结果_20261122/glaucoma_partial/best.pt"),
        ("dinov2_vitb14", "cloud_upload/pretrained/dinov2_vitb14_pretrain.pth"),
    )
    for key, rel in research_files:
        ok = (ROOT / rel).is_file()
        models_ok = models_ok and ok
        print(f"[权重:{key}] {'就绪' if ok else '缺失'} -> {rel}")

    samples_ok = True
    for rel in (
        "examples/IDRiD_03.jpg",
        "inference_runtime/local_gpu/retina_public_sample_proxy.jpg",
        "inference/reference_cases/idrid_03/masks.png",
    ):
        ok = (ROOT / rel).is_file()
        samples_ok = samples_ok and ok
        print(f"[样片] {'就绪' if ok else '缺失'} -> {rel}")

    exe, gguf = local_llm_paths(ROOT)
    print(f"[本地LLM(可选)] llama-server: {'有' if exe.is_file() else '无'} | Qwen GGUF: {'有' if gguf.is_file() else '无'}")
    print("=" * 64)
    return 0 if (models_ok and samples_ok) else 1


def cmd_test() -> int:
    res = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=str(ROOT))
    return res.returncode


def cmd_serve(*, with_tunnel: bool, public_origin: str, ssh_host: str, host: str, port: int, remote_port: int,
              device: str, llm_mode: str = "auto", maas_llm: bool = False) -> None:
    sys.path.insert(0, str(ROOT))
    from portable.run import serve

    tunnel: TunnelSupervisor | None = None
    if with_tunnel:
        tunnel = TunnelSupervisor(ssh_host=ssh_host, remote_port=remote_port, local_host=host, local_port=port)
        tunnel.start()

    print("=" * 64)
    print("视健康·眼底筛查与医患随访多智能体系统启动中")
    print(f"  本地检查接口 : http://{host}:{port}/readyz")
    print(f"  本地演示门户 : http://{host}:{port}/v1/demo")
    print(f"  本地拍片室   : http://{host}:{port}/v1/imaging_room")
    if with_tunnel:
        print(f"  公网演示门户 : {public_origin}/v1/demo")
        print(f"  公网拍片室   : {public_origin}/v1/imaging_room")
        print(f"  SSH 反向隧道 : {ssh_host} (127.0.0.1:{remote_port} -> {host}:{port})")
    print("  停止服务     : 按 Ctrl+C 即可安全退出")
    print("=" * 64, flush=True)

    effective_mode = "none" if with_tunnel else ("maas" if maas_llm else llm_mode)
    serve_args = argparse.Namespace(
        host=host,
        port=port,
        device=device,
        public_origin=public_origin if with_tunnel else None,
        local_llm=False,
        maas_llm=False,
        llm_mode=effective_mode,
    )
    try:
        serve(serve_args)
    finally:
        if tunnel is not None:
            print("\n[停止] 正在关闭 SSH 反向隧道...", flush=True)
            tunnel.stop()


def build_parser() -> argparse.ArgumentParser:
    origin_default = _env_str("RETINA_PUBLIC_ORIGIN", DEFAULT_PUBLIC_ORIGIN)
    ssh_default = _env_str("RETINA_SSH_HOST", DEFAULT_SSH_HOST)
    host_default = _env_str("RETINA_HOST", DEFAULT_HOST)
    port_default = _env_int("RETINA_PORT", DEFAULT_PORT)
    remote_port_default = _env_int("RETINA_REMOTE_PORT", DEFAULT_REMOTE_PORT)
    device_default = _env_str("RETINA_DEVICE", "auto")
    if device_default not in {"auto", "cpu", "cuda"}:
        device_default = "auto"
    llm_default = _env_str("RETINA_LLM_MODE", DEFAULT_LLM_MODE)
    if llm_default not in {"auto", "maas", "local", "none"}:
        llm_default = DEFAULT_LLM_MODE

    parser = argparse.ArgumentParser(description="视健康·眼底筛查多智能体系统一键启动脚本")
    sub = parser.add_subparsers(dest="command")

    for name in ("up", "local"):
        p = sub.add_parser(name, help="启动服务" + ("与公网 SSH 隧道" if name == "up" else "（仅本机模式）"))
        p.add_argument("--origin", default=origin_default)
        p.add_argument("--ssh-host", default=ssh_default)
        p.add_argument("--host", default=host_default)
        p.add_argument("--port", type=int, default=port_default)
        p.add_argument("--remote-port", type=int, default=remote_port_default)
        p.add_argument("--device", choices=("auto", "cpu", "cuda"), default=device_default)
        if name == "local":
            p.add_argument("--llm", choices=("auto", "maas", "local", "none"), default=llm_default,
                           help="医生端报告解读模式（默认 auto：有 MAAS_API_KEY 走华为 MaaS，否则检测本地 GGUF）")
            p.add_argument("--maas-llm", action="store_true", help="显式强制使用华为 MaaS DeepSeek 生成报告解读")

    exp = sub.add_parser("export", help="刷新导出 AgentArts 工作流包")
    exp.add_argument("--origin", default=origin_default)

    sub.add_parser("doctor", help="检查本地运行环境、模型权重、演示样片与配置")
    sub.add_parser("test", help="运行全部单元测试")
    return parser


def main() -> int:
    _ensure_py310()
    _load_local_env(ROOT)
    parser = build_parser()
    args = parser.parse_args()
    cmd = args.command or "local"

    if cmd == "doctor":
        return cmd_doctor()
    if cmd == "test":
        return cmd_test()
    if cmd == "export":
        cmd_export(getattr(args, "origin", _env_str("RETINA_PUBLIC_ORIGIN", DEFAULT_PUBLIC_ORIGIN)))
        return 0
    if cmd in ("up", "local"):
        cmd_serve(
            with_tunnel=(cmd == "up"),
            public_origin=getattr(args, "origin", _env_str("RETINA_PUBLIC_ORIGIN", DEFAULT_PUBLIC_ORIGIN)),
            ssh_host=getattr(args, "ssh_host", _env_str("RETINA_SSH_HOST", DEFAULT_SSH_HOST)),
            host=getattr(args, "host", _env_str("RETINA_HOST", DEFAULT_HOST)),
            port=getattr(args, "port", _env_int("RETINA_PORT", DEFAULT_PORT)),
            remote_port=getattr(args, "remote_port", _env_int("RETINA_REMOTE_PORT", DEFAULT_REMOTE_PORT)),
            device=getattr(args, "device", _env_str("RETINA_DEVICE", "auto")),
            llm_mode=getattr(args, "llm", _env_str("RETINA_LLM_MODE", DEFAULT_LLM_MODE)),
            maas_llm=getattr(args, "maas_llm", False),
        )
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
