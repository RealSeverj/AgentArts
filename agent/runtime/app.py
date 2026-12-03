"""Serve the patient workflow through the AgentArts SDK using bundled demo records."""
from contextlib import asynccontextmanager
import os
from threading import BoundedSemaphore
from uuid import uuid4

from agentarts.sdk import AgentArtsRuntimeApp, RequestContext
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from inference.hospital_system import HospitalSystemStore, PortalChatRequest
from inference.local_llm import MaaSReportExplainer
from inference.patient_graph import PatientInferenceBusy, build_patient_graph, invoke_patient_graph


@asynccontextmanager
async def lifespan(runtime):
    if os.environ.get("AGENTARTS_ENV") == "development":
        from run import _load_local_env

        _load_local_env()
    hospital = HospitalSystemStore(seed_pending_images=False)
    explainer = MaaSReportExplainer(os.environ.get("MAAS_API_KEY"))
    try:
        runtime.state.patient_graph = build_patient_graph(
            hospital, get_engine=lambda: None, inference_gate=BoundedSemaphore(1),
            explain=explainer.explain_patient if explainer.is_available() else None,
            include_report_link=False,
        )
        yield
    finally:
        hospital.close()


app = AgentArtsRuntimeApp(lifespan=lifespan)


@app.entrypoint
async def invoke(payload: dict, context: RequestContext | None = None) -> dict:
    session_id = (context.session_id if context else None) or uuid4().hex
    try:
        request = PortalChatRequest(role="patient", query=payload.get("message"), session_id=session_id)
    except ValidationError:
        return {"ok": False, "reply": "请输入有效的 message 和会话编号。"}
    if not request.query.strip():
        return {"ok": False, "reply": "请输入您想咨询的内容。"}
    try:
        result = await run_in_threadpool(
            invoke_patient_graph, app.state.patient_graph, request, allow_explanation=True,
        )
    except PatientInferenceBusy as error:
        return {"ok": False, "reply": str(error), "session_id": session_id}
    return {**result, "session_id": session_id, "demo": True}
