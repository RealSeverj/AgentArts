"""Serve the dual-role clinical multi-agent graph through the AgentArts SDK."""
from contextlib import asynccontextmanager
import os
from threading import BoundedSemaphore
from uuid import uuid4

from agentarts.sdk import AgentArtsRuntimeApp, RequestContext
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from inference.clinical_agent_graph import build_clinical_agent_graph, invoke_clinical_agent_graph
from inference.hospital_system import HospitalSystemStore, PortalChatRequest
from inference.local_llm import MaaSReportExplainer


@asynccontextmanager
async def lifespan(runtime):
    if os.environ.get("AGENTARTS_ENV") == "development":
        from run import _load_local_env

        _load_local_env()
    hospital = HospitalSystemStore(seed_pending_images=False)
    explainer = MaaSReportExplainer(os.environ.get("MAAS_API_KEY"))
    try:
        runtime.state.clinical_graph = build_clinical_agent_graph(
            hospital,
            get_engine=lambda: None,
            inference_gate=BoundedSemaphore(1),
            llm_generate=explainer.generate_agent_reply if explainer.is_available() else None,
            explain_patient=explainer.explain_patient if explainer.is_available() else None,
            include_report_link=False,
        )
        yield
    finally:
        hospital.close()


app = AgentArtsRuntimeApp(lifespan=lifespan)


@app.entrypoint
async def invoke(payload: dict, context: RequestContext | None = None) -> dict:
    session_id = (context.session_id if context else None) or uuid4().hex
    if not isinstance(payload, dict):
        return {"ok": False, "reply": "请求载荷格式无效。", "session_id": session_id}

    raw_role = payload.get("role", "patient")
    raw_action = payload.get("action", "auto")
    raw_eye = payload.get("eye", "auto")
    raw_message = payload.get("message")
    bridge_context = payload.get("context")
    if bridge_context is not None and not isinstance(bridge_context, dict):
        return {"ok": False, "reply": "context 参数必须为 JSON 对象。", "session_id": session_id}

    try:
        request = PortalChatRequest(
            role=raw_role,
            action=raw_action,
            eye=raw_eye,
            query=raw_message,
            session_id=session_id,
        )
    except ValidationError:
        return {"ok": False, "reply": "请输入有效的 message、role 和会话参数。", "session_id": session_id}

    if not request.query.strip():
        return {"ok": False, "reply": "请输入您想咨询的内容。", "session_id": session_id}

    result = await run_in_threadpool(
        invoke_clinical_agent_graph,
        app.state.clinical_graph,
        role=request.role,
        query=request.query,
        action=request.action,
        eye=request.eye,
        session_id=session_id,
        context=bridge_context,
        allow_llm=True,
    )
    is_demo = bridge_context is None
    return {
        **result,
        "session_id": session_id,
        "mode": "demo" if is_demo else "bridged",
        "demo": is_demo,
    }
