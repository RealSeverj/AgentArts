"""Server-side caller for the deployed AgentArts patient demo."""
from __future__ import annotations

import csv
from http.client import HTTPException, HTTPSConnection
import os
from pathlib import Path
import re
from typing import Any, Callable
from urllib.parse import urlsplit

from inference.hospital_system import CLOUD_DEMO_PHONE, EYE_CN, PortalChatRequest, extract_eye, extract_phone
from inference.local_llm import _http_json
from inference.portal_pages import patient_chat_action


class CloudChatUnavailable(RuntimeError):
    """AgentArts could not return a valid demo reply."""


def _demo_message(request: PortalChatRequest) -> str:
    action = patient_chat_action(request)
    if action == "bind":
        phone = extract_phone(request.query) or extract_phone(request.phone or "")
        if phone == CLOUD_DEMO_PHONE:
            return CLOUD_DEMO_PHONE
        raise ValueError("请点击“绑定演示档案”，或输入页面上的演示号码。")
    if action == "report_or_diagnose":
        eye = extract_eye(request.query) if request.eye == "auto" else request.eye
        return f"帮我看{EYE_CN.get(eye, '')}最新报告"
    raise ValueError("云端演示支持绑定演示档案和查询报告。症状咨询和日常科普请切换到本地。")


class AgentArtsPortalClient:
    def __init__(self, endpoint: str, runtime: str, sign: Callable[..., dict[str, str]]):
        origin = urlsplit(endpoint)
        host = origin.hostname or ""
        if (origin.scheme != "https" or origin.netloc != host
                or not host.endswith((".huaweicloud-agentarts.com", ".huaweicloudapis.com"))
                or origin.path not in {"", "/"} or origin.query or origin.fragment):
            raise ValueError("AgentArts 网关应配置为华为云 HTTPS 网关地址。")
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,46}[a-z0-9]", runtime):
            raise ValueError("AgentArts Runtime 名称格式不正确。")
        self.host = host
        self.path = f"/runtimes/{runtime}/invocations"
        self.sign = sign

    @classmethod
    def from_env(cls) -> AgentArtsPortalClient | None:
        endpoint = os.environ.get("RETINA_AGENTARTS_ENDPOINT", "").strip()
        if not endpoint:
            return None
        runtime = os.environ.get("RETINA_AGENTARTS_RUNTIME", "").strip()
        region = os.environ.get("RETINA_AGENTARTS_REGION", "").strip()
        if not region:
            raise ValueError("缺少 AgentArts 区域配置。")
        ak = os.environ.get("HUAWEICLOUD_SDK_AK", "").strip()
        sk = os.environ.get("HUAWEICLOUD_SDK_SK", "").strip()
        csv_path = os.environ.get("RETINA_AGENTARTS_CREDENTIALS_FILE", "").strip()
        if not (ak or sk) and csv_path:
            try:
                with Path(csv_path).expanduser().open(encoding="utf-8-sig", newline="") as source:
                    row = next(csv.DictReader(source), {})
            except (OSError, UnicodeError, csv.Error) as error:
                raise ValueError("无法读取 AgentArts 凭据 CSV。") from error
            ak = (row.get("Access Key Id") or "").strip()
            sk = (row.get("Secret Access Key") or "").strip()
        if not (ak and sk):
            raise ValueError("缺少 AgentArts IAM 访问密钥。")
        from agentarts.sdk.utils.signer_v11 import V11Signer

        def sign(**request):
            return V11Signer(ak=ak, sk=sk, region_id=region).sign(**request)

        return cls(endpoint, runtime, sign)

    def chat(self, request: PortalChatRequest) -> dict[str, Any]:
        if not request.session_id:
            raise ValueError("云端演示需要会话编号，请刷新页面后再试。")
        message = _demo_message(request)
        headers = {
            "host": self.host,
            "Content-Type": "application/json",
            "x-hw-agentarts-session-id": request.session_id,
            "x-sdk-content-sha256": "UNSIGNED-PAYLOAD",
        }
        try:
            signed = self.sign(method="POST", path=self.path, query_params={}, headers=headers)
            status, result = _http_json(
                HTTPSConnection(self.host, timeout=25), "POST", self.path,
                payload={"message": message}, headers=signed,
            )
        except (OSError, HTTPException, ValueError, RecursionError) as error:
            raise CloudChatUnavailable("暂时连不上云端演示，请稍后再试。") from error
        reply = result.get("reply") or result.get("message")
        if status != 200 or result.get("demo") is not True or not isinstance(reply, str) or not reply.strip():
            raise CloudChatUnavailable("云端演示暂未返回有效结果，请稍后再试。")
        return {
            "ok": result.get("ok") is True,
            "role": "patient",
            "backend": "cloud",
            "reply": reply,
            "bound": result.get("bound"),
            "eye": result.get("eye"),
            "clinical_level": result.get("clinical_level"),
            "report_explanation_status": result.get("report_explanation_status"),
        }
