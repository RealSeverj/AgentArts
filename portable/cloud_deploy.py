"""One-click cloud deployment helper for Huawei Cloud AgentArts Runtime."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import time
from typing import Any


def ensure_docker_running() -> bool:
    """Ensure Docker daemon is reachable, attempting 'docker desktop start' on Windows if needed."""
    try:
        probe = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=15)
        if probe.returncode == 0:
            return True
    except (subprocess.SubprocessError, FileNotFoundError):
        return False

    print("[部署] 本地 Docker 引擎未运行，正在尝试自动启动 Docker Desktop...", flush=True)
    try:
        start_res = subprocess.run(["docker", "desktop", "start"], timeout=120)
        if start_res.returncode == 0:
            probe2 = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=15)
            return probe2.returncode == 0
    except (subprocess.SubprocessError, FileNotFoundError):
        pass
    return False


def ensure_huawei_credentials(root: Path) -> bool:
    """Populate HUAWEICLOUD_SDK_AK/SK from RETINA_AGENTARTS_CREDENTIALS_FILE when unset."""
    ak = os.environ.get("HUAWEICLOUD_SDK_AK", "").strip()
    sk = os.environ.get("HUAWEICLOUD_SDK_SK", "").strip()
    if ak and sk:
        return True

    csv_raw = os.environ.get("RETINA_AGENTARTS_CREDENTIALS_FILE", "").strip()
    candidates = [Path(csv_raw)] if csv_raw else []
    candidates.append(root / "credentials.csv")

    for cand in candidates:
        path = cand if cand.is_absolute() else (root / cand)
        if not path.is_file():
            continue
        try:
            with path.open(encoding="utf-8-sig", newline="") as fh:
                row = next(csv.DictReader(fh), {})
        except (OSError, UnicodeError, csv.Error):
            continue
        ak = (row.get("Access Key Id") or "").strip()
        sk = (row.get("Secret Access Key") or "").strip()
        if ak and sk:
            os.environ["HUAWEICLOUD_SDK_AK"] = ak
            os.environ["HUAWEICLOUD_SDK_SK"] = sk
            return True
    return False


def sync_runtime_env_vars(agent_name: str, region: str, maas_api_key: str) -> None:
    """Inject MAAS_API_KEY into the deployed AgentArts Runtime without saving it to YAML."""
    if not maas_api_key.strip():
        print("[部署] 未检测到本地 MAAS_API_KEY，跳过云端环境变量注入（将沿用云端已有配置）。")
        return

    from agentarts.sdk.service.runtime_client import RuntimeClient
    from agentarts.sdk.utils.constant import get_control_plane_endpoint

    client = RuntimeClient(control_endpoint=get_control_plane_endpoint(region))
    existing = client.find_agent_by_name(agent_name)
    if not existing or not existing.get("id"):
        raise RuntimeError(f"云端未找到 Runtime '{agent_name}'，无法注入环境变量。")

    client.update_agent(
        agent_id=existing["id"],
        description="Retinal screening dual-role clinical multi-agent brain (LangGraph + Knowledge Base + MaaS).",
        env_vars=[{"key": "MAAS_API_KEY", "value": maas_api_key.strip()}],
    )
    print(f"[部署] 已安全同步云端环境变量 MAAS_API_KEY 至 {agent_name}（未写入配置文件）。")


def verify_cloud_runtime(agent_name: str, region: str) -> dict[str, Any]:
    """Verify the deployed cloud runtime responds with the new bridged multi-agent graph."""
    from agentarts.sdk.service.runtime_client import RuntimeClient
    from agentarts.sdk.utils.constant import get_control_plane_endpoint
    from inference.agentarts_client import AgentArtsPortalClient
    from inference.hospital_system import PortalChatRequest

    endpoint = os.environ.get("RETINA_AGENTARTS_ENDPOINT", "").strip()
    if not endpoint:
        client = RuntimeClient(control_endpoint=get_control_plane_endpoint(region))
        found = client.find_agent_by_name(agent_name)
        detail = client.find_agent_by_id(found["id"]) if found and found.get("id") else {}
        host = ((detail.get("version_detail") or {}).get("invoke_config") or {}).get("access_endpoint") or ""
        if host:
            endpoint = f"https://{host}"
            os.environ["RETINA_AGENTARTS_ENDPOINT"] = endpoint
            os.environ.setdefault("RETINA_AGENTARTS_REGION", region)
            os.environ.setdefault("RETINA_AGENTARTS_RUNTIME", agent_name)

    portal_client = AgentArtsPortalClient.from_env()
    if portal_client is None:
        raise RuntimeError("缺少 RETINA_AGENTARTS_ENDPOINT 配置，无法执行在线验收。")

    req = PortalChatRequest(
        role="patient",
        backend="cloud",
        session_id="deploy-smoke-test",
        action="education",
        query="豹纹状眼底是什么意思",
    )
    bridged_ctx = {
        "bound": True,
        "patient_profile": {
            "age": 48,
            "gender": "女",
            "chronic_history": "无特殊慢病",
            "eye_history": "近视",
        },
        "pending_eyes": [],
        "available_eyes": [],
        "history_summaries": [],
        "active_report": None,
    }
    return portal_client.chat(req, sanitized_message=req.query, context=bridged_ctx)


def deploy_to_agentarts(
    root: Path,
    *,
    agent_name: str | None = None,
    tag: str | None = None,
    swr_org: str | None = None,
    swr_repo: str | None = None,
    verify: bool = True,
) -> int:
    """Build ARM64 image, push to Huawei SWR, update AgentArts Runtime, and verify live traffic."""
    if not ensure_huawei_credentials(root):
        print("[部署失败] 未找到华为云 IAM 凭据，请配置 credentials.csv 或 HUAWEICLOUD_SDK_AK/SK。")
        return 1

    os.environ.setdefault("DOCKER_DEFAULT_PLATFORM", "linux/arm64")

    if not ensure_docker_running():
        print("[部署失败] Docker 引擎未启动，请先在桌面打开 Docker Desktop 后重试。")
        return 1

    from agentarts.toolkit.operations.runtime.config import get_agent, load_config
    from agentarts.toolkit.operations.runtime.deploy import DeployMode, deploy_project

    cfg_root = load_config()
    target_agent = agent_name or (cfg_root.default_agent if cfg_root else None) or "retina-patient-demo"
    agent_cfg = get_agent(target_agent)
    region = (agent_cfg.base.region if agent_cfg and agent_cfg.base.region else None) or os.environ.get(
        "RETINA_AGENTARTS_REGION", "cn-southwest-2"
    )

    image_tag = tag or ("v" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    print("=" * 64)
    print(f"开始部署华为云 AgentArts 多智能体容器：{target_agent}")
    print(f"  目标区域   : {region}")
    print(f"  镜像平台   : {os.environ.get('DOCKER_DEFAULT_PLATFORM')}")
    print(f"  镜像标签   : {image_tag}")
    print("=" * 64, flush=True)

    ok = deploy_project(
        agent_name=target_agent,
        mode=DeployMode.CLOUD,
        image_tag=image_tag,
        swr_org=swr_org,
        swr_repo=swr_repo,
        description="Retinal screening dual-role clinical multi-agent brain.",
    )
    if not ok:
        print("[部署失败] 镜像构建、推送或 Runtime 更新未完成。")
        return 1

    maas_key = os.environ.get("MAAS_API_KEY", "").strip()
    sync_runtime_env_vars(target_agent, region, maas_key)

    if verify:
        print("[验收] 等待云端实例切换版本（5秒）并发送脱敏测试请求...", flush=True)
        time.sleep(5)
        last_err: Exception | None = None
        for attempt in range(1, 5):
            try:
                res = verify_cloud_runtime(target_agent, region)
                print(
                    f"[验收成功] mode={res.get('mode')} | intent={res.get('intent')} | "
                    f"llm_status={res.get('llm_status')} | trace={len(res.get('agent_trace') or [])}步 | "
                    f"citations={[c.get('code') for c in (res.get('citations') or [])]}"
                )
                return 0
            except Exception as exc:
                last_err = exc
                print(f"[验收重试 {attempt}/4] 暂未就绪：{exc}", flush=True)
                time.sleep(5)
        print(f"[验收警告] Runtime 已更新，但自动冒烟未在超时内通过：{last_err}")
        return 1
    return 0
