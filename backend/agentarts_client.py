"""Server-side caller for the deployed AgentArts clinical multi-agent runtime."""
from __future__ import annotations

from contextlib import closing
import csv
from http.client import HTTPException, HTTPSConnection
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

from backend.hospital_system import PortalChatRequest
from backend.local_llm import _http_json


class CloudChatUnavailable(RuntimeError):
    """AgentArts could not return a valid reply."""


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

    def chat(
        self,
        request: PortalChatRequest,
        *,
        sanitized_message: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not request.session_id:
            raise ValueError("云端智能体需要会话编号，请刷新页面后再试。")

        payload: dict[str, Any] = {
            "message": (sanitized_message if sanitized_message is not None else request.query),
            "role": request.role,
            "action": request.action,
            "eye": request.eye,
        }
        if context is not None:
            payload["context"] = context

        headers = {
            "host": self.host,
            "Content-Type": "application/json",
            "x-hw-agentarts-session-id": request.session_id,
            "x-sdk-content-sha256": "UNSIGNED-PAYLOAD",
        }
        try:
            signed = self.sign(method="POST", path=self.path, query_params={}, headers=headers)
            status, result = _http_json(
                HTTPSConnection(self.host, timeout=35),
                "POST",
                self.path,
                payload=payload,
                headers=signed,
            )
        except (OSError, HTTPException, ValueError, RecursionError) as error:
            raise CloudChatUnavailable("暂时连不上华为云 AgentArts 服务，请稍后重试或切换本地模式。") from error

        reply = result.get("reply") or result.get("message")
        if status != 200 or not isinstance(reply, str) or not reply.strip():
            raise CloudChatUnavailable("华为云 AgentArts 暂未返回有效结果，请稍后再试。")

        return {
            "ok": result.get("ok") is True,
            "role": request.role,
            "backend": "cloud",
            "mode": result.get("mode") or ("bridged" if context is not None else "demo"),
            "intent": result.get("intent"),
            "reply": reply,
            "bound": result.get("bound"),
            "eye": result.get("eye"),
            "clinical_level": result.get("clinical_level"),
            "clinical_decision": result.get("clinical_decision"),
            "comparison": result.get("comparison"),
            "agent_trace": result.get("agent_trace") or [],
            "citations": result.get("citations") or [],
            "urgent_detected": bool(result.get("urgent_detected")),
            "urgent_hits": result.get("urgent_hits") or [],
            "symptom_context": result.get("symptom_context"),
            "llm_status": result.get("llm_status") or "not_needed",
            "report_explanation_status": result.get("report_explanation_status"),
        }

    def stream_chat(
        self,
        request: PortalChatRequest,
        *,
        sanitized_message: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream events from AgentArts runtime, gracefully handling non-streaming cloud builds."""
        if not request.session_id:
            raise ValueError("云端智能体需要会话编号，请刷新页面后再试。")

        payload: dict[str, Any] = {
            "message": (sanitized_message if sanitized_message is not None else request.query),
            "role": request.role,
            "action": request.action,
            "eye": request.eye,
            "stream": True,
        }
        if context is not None:
            payload["context"] = context

        headers = {
            "host": self.host,
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
            "x-hw-agentarts-session-id": request.session_id,
            "x-sdk-content-sha256": "UNSIGNED-PAYLOAD",
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        try:
            signed = self.sign(method="POST", path=self.path, query_params={}, headers=headers)
            with closing(HTTPSConnection(self.host, timeout=45)) as conn:
                conn.request("POST", self.path, body=body, headers=signed)
                resp = conn.getresponse()
                if resp.status != 200:
                    raise CloudChatUnavailable("华为云 AgentArts 暂未返回有效结果，请稍后再试。")

                content_type = (resp.getheader("Content-Type") or "").lower()
                if "text/event-stream" not in content_type:
                    raw_text = resp.read(262144).decode("utf-8", errors="replace")
                    result = json.loads(raw_text)
                    reply = result.get("reply") or result.get("message")
                    if not isinstance(reply, str) or not reply.strip():
                        raise CloudChatUnavailable("华为云 AgentArts 暂未返回有效结果，请稍后再试。")
                    normalized = {
                        "ok": result.get("ok") is True,
                        "role": request.role,
                        "backend": "cloud",
                        "mode": result.get("mode") or ("bridged" if context is not None else "demo"),
                        "intent": result.get("intent"),
                        "reply": reply,
                        "bound": result.get("bound"),
                        "eye": result.get("eye"),
                        "clinical_level": result.get("clinical_level"),
                        "clinical_decision": result.get("clinical_decision"),
                        "comparison": result.get("comparison"),
                        "agent_trace": result.get("agent_trace") or [],
                        "citations": result.get("citations") or [],
                        "urgent_detected": bool(result.get("urgent_detected")),
                        "urgent_hits": result.get("urgent_hits") or [],
                        "symptom_context": result.get("symptom_context"),
                        "llm_status": result.get("llm_status") or "not_needed",
                        "report_explanation_status": result.get("report_explanation_status"),
                    }
                    yield {"type": "delta", "text": reply}
                    yield {"type": "result", "response": normalized}
                    return

                event_name = "message"
                data_lines: list[str] = []
                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if not line:
                        if data_lines:
                            try:
                                parsed = json.loads("\n".join(data_lines))
                            except ValueError:
                                parsed = None
                            if isinstance(parsed, dict):
                                ev_type = parsed.get("type") or event_name
                                if ev_type == "error":
                                    raise CloudChatUnavailable(parsed.get("reply") or "云端智能体返回异常。")
                                if ev_type == "result" and isinstance(parsed.get("response"), dict):
                                    res = parsed["response"]
                                    yield {
                                        "type": "result",
                                        "response": {
                                            **res,
                                            "role": request.role,
                                            "backend": "cloud",
                                            "ok": res.get("ok") is True,
                                        },
                                    }
                                else:
                                    yield {**parsed, "type": ev_type}
                        event_name = "message"
                        data_lines = []
                        continue
                    if line.startswith("event:"):
                        event_name = line[6:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].strip())
        except CloudChatUnavailable:
            raise
        except (OSError, HTTPException, ValueError, RecursionError) as error:
            raise CloudChatUnavailable("暂时连不上华为云 AgentArts 服务，请稍后重试或切换本地模式。") from error
