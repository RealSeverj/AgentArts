"""Serve the dual-role clinical multi-agent graph through the AgentArts SDK."""
import asyncio
from contextlib import asynccontextmanager
import json
import os
from threading import BoundedSemaphore
from uuid import uuid4

from agentarts.sdk import AgentArtsRuntimeApp, RequestContext
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse

from cloud_agent.graph import build_clinical_agent_graph, invoke_clinical_agent_graph, stream_clinical_agent_events
from backend.hospital_system import HospitalSystemStore, PortalChatRequest
from backend.local_llm import MaaSReportExplainer


@asynccontextmanager
async def lifespan(runtime):
    if os.environ.get("AGENTARTS_ENV") == "development":
        from run import _load_local_env

        _load_local_env()
    hospital = HospitalSystemStore(seed_pending_images=False)
    explainer = MaaSReportExplainer(os.environ.get("MAAS_API_KEY"))
    runtime.state.hospital = hospital
    runtime.state.explainer = explainer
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

    is_demo = bridge_context is None
    if payload.get("stream") is True:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict | None] = asyncio.Queue()
        explainer = getattr(app.state, "explainer", None)
        hospital = getattr(app.state, "hospital", None)

        def _producer():
            try:
                for ev in stream_clinical_agent_events(
                    hospital=hospital,
                    get_engine=lambda: None,
                    inference_gate=BoundedSemaphore(1),
                    llm_generate=explainer.generate_agent_reply if explainer and explainer.is_available() else None,
                    llm_stream=explainer.stream_agent_reply if explainer and explainer.is_available() else None,
                    explain_patient=explainer.explain_patient if explainer and explainer.is_available() else None,
                    include_report_link=False,
                    role=request.role,
                    query=request.query,
                    action=request.action,
                    eye=request.eye,
                    session_id=session_id,
                    context=bridge_context,
                    allow_llm=True,
                ):
                    if ev.get("type") == "result":
                        ev = {
                            "type": "result",
                            "response": {
                                **ev["response"],
                                "session_id": session_id,
                                "mode": "demo" if is_demo else "bridged",
                                "demo": is_demo,
                            },
                        }
                    loop.call_soon_threadsafe(queue.put_nowait, ev)
            except Exception:
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {"type": "error", "reply": "云端智能体流式处理异常，请稍后重试。"},
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async def _sse_stream():
            task = loop.run_in_executor(None, _producer)
            try:
                while True:
                    ev = await queue.get()
                    if ev is None:
                        break
                    ev_type = ev.get("type", "message")
                    yield f"event: {ev_type}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
            finally:
                await task

        return StreamingResponse(
            _sse_stream(),
            media_type="text/event-stream; charset=utf-8",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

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
    return {
        **result,
        "session_id": session_id,
        "mode": "demo" if is_demo else "bridged",
        "demo": is_demo,
    }
