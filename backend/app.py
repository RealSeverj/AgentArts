"""FastAPI boundary: authenticated, bounded URL input and real model inference."""
from __future__ import annotations

from contextlib import asynccontextmanager
import asyncio
from datetime import datetime, timezone
import hmac
from ipaddress import ip_address
import json
import logging
from pathlib import Path
import re
import threading
from urllib.parse import urlsplit
import uuid

from fastapi import FastAPI, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from backend.agentarts_client import CloudChatUnavailable
from cloud_agent.graph import (
    _collect_media_cards,
    build_clinical_agent_graph,
    invoke_clinical_agent_graph,
    stream_clinical_agent_events,
)
from cloud_agent.knowledge_retriever import list_all_knowledge_items
from cloud_agent.media_tools import (
    extract_ophthalmic_topic,
    search_bilibili_videos,
    search_medical_articles,
)
from backend.clinical.clinical_review import build_clinical_review
from backend.clinical.clinical_workflow import (
    CareEvaluateRequest,
    ClinicalWorkflowStore,
    CompareRequest,
    IntakeRequest,
    evaluate_care_rules,
)
from backend.cloud_bridge import build_sanitized_context, merge_bridge_response, sanitize_query_for_cloud
from backend.hospital_system import (
    AgentQueryRequest,
    HospitalImageUploadRequest,
    HospitalSystemStore,
    PatientUpsertRequest,
    PortalChatRequest,
)
from backend.vision.image_io import InputImageError, URLFetchPolicy, fetch_and_decode_image
from backend.local_llm import LocalExplanationUnavailable, MaaSReportExplainer, strip_emoji
from backend.patient_graph import PatientInferenceBusy
from backend.schemas import FundusResponse, ScreenRequest, failure_response
from backend.settings import Settings


class KnowledgeCurateRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=120)
    category: str = "auto"
    allow_network: bool = True


class KnowledgeSaveRequest(BaseModel):
    code: str = ""
    title: str = Field(..., min_length=1, max_length=160)
    category: str = "general"
    keywords: list[str] = Field(default_factory=list)
    patient_content: str = ""
    clinical_content: str = ""
    videos: list[dict] = Field(default_factory=list)
    articles: list[dict] = Field(default_factory=list)
    source_meta: dict = Field(default_factory=dict)
    created_by: str = "agent"

LOGGER = logging.getLogger("retina.inference")
KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}


def _local_report_request(request: Request) -> bool:
    if request.client is None or request.url.hostname not in LOOPBACK_HOSTS:
        return False
    try:
        if not ip_address(request.client.host).is_loopback:
            return False
    except ValueError:
        return False
    origin = request.headers.get("origin")
    if origin is None:
        return True
    parsed = urlsplit(origin)
    return parsed.scheme in {"http", "https"} and parsed.hostname in LOOPBACK_HOSTS


def safe_json(payload, status_code=200):
    # Reject non-finite numbers even inside output dictionaries.
    json.dumps(payload, allow_nan=False)
    return JSONResponse(payload, status_code=status_code)


class RequestBoundary:
    """Read at most max_body_bytes before JSON parsing, including chunked bodies."""
    def __init__(self, app, max_body_bytes):
        self.app, self.max_body_bytes = app, max_body_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request_id = uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id

        async def identified_send(message):
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []),
                            (b"x-request-id", request_id.encode()), (b"cache-control", b"no-store")]}
            await send(message)

        if scope["method"] == "POST" and scope["path"] == "/v1/screen_fundus":
            body = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                if len(body) + len(chunk) > self.max_body_bytes:
                    response = safe_json(failure_response("input_error", "请求正文超过大小限制。", request_id,
                                                         reason="request_too_large"), 413)
                    return await response(scope, receive, identified_send)
                body.extend(chunk)
                if not message.get("more_body", False):
                    break
            consumed = False

            async def buffered_receive():
                nonlocal consumed
                if not consumed:
                    consumed = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            return await self.app(scope, buffered_receive, identified_send)
        return await self.app(scope, receive, identified_send)


def create_app(settings=None, *, engine=None, fetcher=None, visual_origin=None, report_explainer=None,
               cloud_chat=None):
    settings = settings or Settings.from_env()
    policy = URLFetchPolicy(**settings.image_policy)
    gate = threading.BoundedSemaphore(settings.max_concurrent_requests)
    report_explanation_gate = threading.BoundedSemaphore(1)
    injected_engine = engine
    origin = visual_origin or settings.visual_origin
    delivery = None
    if origin:
        from backend.vision.visual_delivery import VisualDelivery
        delivery = VisualDelivery(origin)
    workflow = ClinicalWorkflowStore(settings.workflow_db)
    hospital = HospitalSystemStore(settings.hospital_root, public_origin=origin)

    async def expire_views():
        while True:
            await asyncio.sleep(60)
            delivery.expire()

    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = injected_engine
        if not settings.api_key:
            LOGGER.error("inference_disabled: RETINA_API_KEY missing")
        else:
            try:
                if app.state.engine is None:
                    import torch
                    from backend.vision.engine import FundusEngine
                    from backend.vision.registry import ModelRegistry
                    torch.set_num_threads(settings.cpu_threads)
                    registry = ModelRegistry.from_file(settings.registry, weights_root=settings.weights_root)
                    research = None
                    if settings.research_root is not None:
                        from backend.vision.research_experts import ResearchExperts
                        device = settings.device if settings.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
                        research = ResearchExperts(settings.research_root, device=device)
                    app.state.engine = FundusEngine(registry, device=settings.device,
                                                   precision=settings.precision, routing=settings.routing,
                                                   research=research)
                await run_in_threadpool(app.state.engine.load)
            except Exception as error:
                app.state.engine = None
                LOGGER.error("model_startup_failed: %s", type(error).__name__)
        cleaner = asyncio.create_task(expire_views()) if delivery is not None else None
        try:
            yield
        finally:
            if cleaner is not None:
                cleaner.cancel()
                await asyncio.gather(cleaner, return_exceptions=True)
            workflow.close()
            hospital.close()
            app.state.engine = None

    app = FastAPI(title="Retinal screening inference", version="0.1.0", lifespan=lifespan,
                  docs_url="/docs" if settings.docs_enabled else None, redoc_url=None,
                  openapi_url="/openapi.json" if settings.docs_enabled else None)
    app.state.engine = injected_engine
    llm_generate = (
        report_explainer.generate_agent_reply
        if isinstance(report_explainer, MaaSReportExplainer) and report_explainer.is_available()
        else None
    )
    clinical_graph = build_clinical_agent_graph(
        hospital,
        get_engine=lambda: app.state.engine,
        inference_gate=gate,
        llm_generate=llm_generate,
        explain_patient=getattr(report_explainer, "explain_patient", None),
    )
    app.add_middleware(RequestBoundary, max_body_bytes=settings.max_body_bytes)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def request_id(request):
        return getattr(request.state, "request_id", uuid.uuid4().hex)

    def authorized(key):
        return bool(settings.api_key and key and hmac.compare_digest(key.encode("utf-8"), settings.api_key.encode("utf-8")))

    def ready():
        return bool(settings.api_key and app.state.engine is not None and app.state.engine.is_ready)

    @app.get("/v1/view/{token}/{name}", include_in_schema=False)
    def view(token: str, name: str):
        from backend.vision.visual_delivery import MEDIA
        assessment_record = None
        if delivery is not None and name == "report.html":
            linked_id = delivery.get_request_id(token)
            if linked_id:
                assessment_record = workflow.get_assessment(linked_id)
        payload = delivery.read(token, name, assessment_record=assessment_record) if delivery else None
        if payload is None:
            return Response(status_code=404)
        headers = {"Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff",
                   "X-Robots-Tag": "noindex, nofollow, noarchive",
                   "Content-Security-Policy": "default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"}
        return Response(payload, media_type=MEDIA[name], headers=headers)

    @app.get("/v1/demo", include_in_schema=False)
    @app.get("/v1/portal", include_in_schema=False)
    def demo_workbench_page(request: Request):
        from backend.portal_pages import render_dual_portal_html

        html_doc = render_dual_portal_html(
            ready=ready(), cloud_available=cloud_chat is not None and _local_report_request(request),
        )
        headers = {
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "X-Robots-Tag": "noindex, nofollow, noarchive",
            "Content-Security-Policy": (
                "default-src 'self'; img-src 'self' data: blob:; "
                "style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                "connect-src 'self'; base-uri 'none'; form-action 'self'"
            ),
        }
        return Response(html_doc.encode("utf-8"), media_type="text/html; charset=utf-8", headers=headers)

    @app.get("/v1/imaging_room", include_in_schema=False)
    def imaging_room_page():
        from backend.portal_pages import render_imaging_room_html

        html_doc = render_imaging_room_html(ready=ready())
        headers = {
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "X-Robots-Tag": "noindex, nofollow, noarchive",
            "Content-Security-Policy": (
                "default-src 'self'; img-src 'self' data: blob:; "
                "style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                "connect-src 'self'; base-uri 'none'; form-action 'self'"
            ),
        }
        return Response(html_doc.encode("utf-8"), media_type="text/html; charset=utf-8", headers=headers)

    @app.get("/v1/demo/sample/{sample_id}", include_in_schema=False)
    def demo_sample_image(sample_id: str):
        from backend.demo_workbench import get_sample_image_bytes

        blob = get_sample_image_bytes(sample_id)
        if blob is None:
            return Response(status_code=404)
        return Response(blob, media_type="image/jpeg", headers={"X-Content-Type-Options": "nosniff"})

    @app.post("/v1/demo/run", include_in_schema=False)
    def demo_run_workflow(body: dict):
        from backend.demo_workbench import DemoRunRequest, run_demo_workflow

        try:
            req = DemoRunRequest.model_validate(body)
        except Exception:
            return safe_json({"ok": False, "message": "演示请求参数格式有误，请检查输入字段。"}, 422)
        if req.mode != "no_image":
            if not ready():
                return safe_json({"ok": False, "message": "推理模型尚未就绪，可先切换「无图咨询」体验分诊与科普。"}, 503)
            if not gate.acquire(blocking=False):
                return safe_json({"ok": False, "message": "服务正在处理另一张图像，请稍候片刻重试。"}, 429)
        try:
            data = run_demo_workflow(
                req,
                engine=app.state.engine,
                workflow=workflow,
                delivery=delivery,
                policy=policy,
                fetcher=fetcher,
            )
            return safe_json(data, 200)
        except InputImageError as error:
            return safe_json({"ok": False, "message": str(error)}, 422)
        except Exception as error:
            LOGGER.error("demo_run_failed: %s", type(error).__name__)
            return safe_json({"ok": False, "message": "演示执行失败，请检查输入图片或日志。"}, 500)
        finally:
            if req.mode != "no_image":
                gate.release()

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error):
        # Never echo a signed URL, image payload or API key through Pydantic details.
        if authorized(request.headers.get("x-api-key")):
            LOGGER.warning("invalid_screen_request request_id=%s body_type=%s has_image_url=%s validation=%s",
                           request_id(request), type(error.body).__name__,
                           isinstance(error.body, dict) and "image_url" in error.body,
                           sorted({issue["type"] for issue in error.errors()}))
        if request.url.path != "/v1/screen_fundus":
            return safe_json({"ok": False, "data": None,
                              "error": {"code": "invalid_request", "message": "请求参数校验失败，请检查字段名、类型或长度限制。"},
                              "request_id": request_id(request)}, 422)
        return safe_json(failure_response("input_error", "请求参数无效；仅接受 image_url 字段。",
                                        request_id(request), reason="invalid_request"), 422)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error):
        return safe_json(failure_response("error", "请求的接口或方法不可用。", request_id(request),
                                         reason="http_error"), error.status_code)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, error):
        LOGGER.error("request_failed: %s", type(error).__name__)
        return safe_json(failure_response("error", "推理服务发生内部错误。", request_id(request),
                                         reason="internal_error"), 500)

    @app.get("/healthz", tags=["health"])
    def health():
        return {"alive": True}

    @app.get("/readyz", tags=["health"])
    def readiness():
        return safe_json({"ready": ready()}, 200 if ready() else 503)

    @app.get("/v1/models", tags=["models"])
    def models(request: Request, key: str | None = Security(KEY_HEADER)):
        if not authorized(key):
            return safe_json(failure_response("error", "接口认证失败。", request_id(request), reason="unauthorized"), 401)
        if not ready():
            return safe_json(failure_response("tool_unavailable", "模型尚未准备完成。", request_id(request)), 503)
        return {"models": app.state.engine.model_info()}

    @app.post("/v1/screen_fundus", response_model=FundusResponse, operation_id="screen_fundus", tags=["screening"],
              responses={code: {"model": FundusResponse} for code in (401, 413, 415, 422, 429, 500, 503)})
    def screen(body: ScreenRequest, request: Request, key: str | None = Security(KEY_HEADER)):
        rid = request_id(request)
        if not authorized(key):
            return safe_json(failure_response("error", "接口认证失败。", rid, reason="unauthorized"), 401)
        if not ready():
            return safe_json(failure_response("tool_unavailable", "模型尚未准备完成。", rid), 503)
        if not gate.acquire(blocking=False):
            response = failure_response("tool_unavailable", "服务正在处理其他图像，请稍后重试。", rid)
            response["warnings"].append("service_busy")
            return safe_json(response, 429)
        decoded = None
        try:
            decoded = (fetcher or fetch_and_decode_image)(body.image_url, policy=policy)
            response = app.state.engine.screen(decoded.image, request_id=rid, image_sha256=decoded.sha256)
            response["warnings"].extend(decoded.warnings)
            response = FundusResponse.model_validate(response).model_dump(exclude_unset=True)
            summary = response.get("report_summary")
            intake = {"eye": body.eye, "symptoms": body.symptoms, "history": body.history}
            if summary is not None:
                summary["clinical_decision"] = evaluate_care_rules(response, intake)["clinical_decision"]
            if delivery is not None and response["status"] in {"ok", "partial"}:
                try:
                    response["visual_report"] = delivery.create(
                        decoded.image, {**response, "_report_intake": intake}, decoded.sha256, rid
                    )
                except Exception as error:
                    LOGGER.warning("visual_report_unavailable request_id=%s reason=%s", rid, type(error).__name__)
                    response["warnings"].append("visual_report_unavailable")
            if summary is not None:
                summary["clinical_review"] = build_clinical_review(response)
                visual = response.get("visual_report") or {}
                if visual.get("reference_grade") is not None:
                    summary["clinical_decision"] = evaluate_care_rules(response, intake)["clinical_decision"]
            if response["status"] in {"ok", "partial", "quality_rejected"}:
                workflow.record_screening(
                    response,
                    eye=body.eye,
                    symptoms=body.symptoms,
                    history=body.history,
                )
            status_code = {"tool_unavailable": 503, "error": 500}.get(response["status"], 200)
            return safe_json(response, status_code)
        except InputImageError as error:
            LOGGER.warning("screen_image_rejected request_id=%s reason=%s", rid, error.code)
            code = error.code
            if decoded is not None and code in {"image_uniform", "image_fully_transparent"}:
                # AgentArts stops a conversation on non-2xx tool status. A decoded
                # photo with no visible detail is an input assessment, not a tool outage.
                from backend.clinical.report_summary import build_report_summary
                response = failure_response("input_error", str(error), rid, reason=code,
                                            image_sha256=decoded.sha256)
                skipped = response["results"]["quality"]
                response.update(contract_version="research-20261122.1",
                                research_results={name: dict(skipped) for name in ("multilabel_11", "glaucoma")})
                response["report_summary"] = build_report_summary(response["results"], response["research_results"])
                response["report_summary"]["clinical_review"] = build_clinical_review(response)
                intake = {"eye": body.eye, "symptoms": body.symptoms, "history": body.history}
                response["report_summary"]["clinical_decision"] = evaluate_care_rules(response, intake)["clinical_decision"]
                return safe_json(FundusResponse.model_validate(response).model_dump(exclude_unset=True))
            status = 413 if code in {"image_too_large", "image_pixel_limit"} else 415 if code in {
                "unsupported_image_format", "image_animated"} else 422
            return safe_json(failure_response("input_error", str(error), rid, reason=code), status)
        except Exception as error:
            LOGGER.error("inference_failed: %s", type(error).__name__)
            return safe_json(failure_response("error", "图像分析失败，请稍后重试或人工复核。", rid,
                                             reason="internal_error", image_sha256=decoded.sha256 if decoded else None), 500)
        finally:
            try:
                if decoded is not None:
                    decoded.image.close()
            finally:
                gate.release()

    @app.get("/v1/context", operation_id="get_context", tags=["workflow"])
    def get_context(request: Request, session_id: str = "default", key: str | None = Security(KEY_HEADER)):
        rid = request_id(request)
        if not authorized(key):
            return safe_json(failure_response("error", "接口认证失败。", rid, reason="unauthorized"), 401)
        data = workflow.get_context(session_id=session_id)
        return safe_json({"ok": True, "data": data, "error": None, "request_id": rid}, 200)

    @app.get("/v1/assessments/{assessment_id}", operation_id="get_assessment", tags=["workflow"])
    def get_assessment(assessment_id: str, request: Request, key: str | None = Security(KEY_HEADER)):
        rid = request_id(request)
        if not authorized(key):
            return safe_json(failure_response("error", "接口认证失败。", rid, reason="unauthorized"), 401)
        record = workflow.get_assessment(assessment_id)
        if record is None:
            return safe_json({"ok": False, "data": None,
                              "error": {"code": "assessment_not_found", "message": "未找到对应的筛查评估记录。"},
                              "request_id": rid}, 404)
        return safe_json({"ok": True, "data": record, "error": None, "request_id": rid}, 200)

    @app.post("/v1/intake", operation_id="record_intake", tags=["workflow"])
    def record_intake(body: IntakeRequest, request: Request, key: str | None = Security(KEY_HEADER)):
        rid = request_id(request)
        if not authorized(key):
            return safe_json(failure_response("error", "接口认证失败。", rid, reason="unauthorized"), 401)
        try:
            data = workflow.record_intake(body)
        except KeyError:
            return safe_json({"ok": False, "data": None,
                              "error": {"code": "assessment_not_found", "message": "未找到对应的筛查评估记录，请先上传眼底图完成筛查。"},
                              "request_id": rid}, 404)
        return safe_json({"ok": True, "data": data, "error": None, "request_id": rid}, 200)

    @app.post("/v1/care/evaluate", operation_id="evaluate_care", tags=["workflow"])
    def evaluate_care(body: CareEvaluateRequest, request: Request, key: str | None = Security(KEY_HEADER)):
        rid = request_id(request)
        if not authorized(key):
            return safe_json(failure_response("error", "接口认证失败。", rid, reason="unauthorized"), 401)
        try:
            plan = workflow.evaluate_care(body)
        except KeyError:
            return safe_json({"ok": False, "data": None,
                              "error": {"code": "assessment_not_found", "message": "未找到对应的筛查评估记录，请先上传眼底图完成筛查。"},
                              "request_id": rid}, 404)
        return safe_json({"ok": True, "data": plan, "error": None, "request_id": rid}, 200)

    @app.post("/v1/comparisons", operation_id="compare_assessments", tags=["workflow"])
    def compare_assessments(body: CompareRequest, request: Request, key: str | None = Security(KEY_HEADER)):
        rid = request_id(request)
        if not authorized(key):
            return safe_json(failure_response("error", "接口认证失败。", rid, reason="unauthorized"), 401)
        try:
            result = workflow.compare_assessments(body)
        except KeyError:
            return safe_json({"ok": False, "data": None,
                              "error": {"code": "assessment_not_found", "message": "至少有一条评估记录不存在，无法进行对比。"},
                              "request_id": rid}, 404)
        return safe_json({"ok": True, "data": result, "error": None, "request_id": rid}, 200)

    # --- Hospital imaging sync, dual-audience persistent reports & single-query AgentArts routes ---

    @app.get("/v1/his/patients", include_in_schema=False)
    def his_list_patients():
        return safe_json({"ok": True, "patients": hospital.list_patients_brief()}, 200)

    @app.get("/v1/his/patients/{phone}", include_in_schema=False)
    def his_get_patient(phone: str):
        overview = hospital.get_patient_overview(phone)
        if overview is None:
            return safe_json({"ok": False, "message": "未找到该手机号对应的患者档案。"}, 404)
        return safe_json({"ok": True, **overview}, 200)

    @app.post("/v1/his/patients", include_in_schema=False)
    def his_upsert_patient(body: PatientUpsertRequest):
        overview = hospital.upsert_patient(body)
        return safe_json({"ok": True, **overview}, 200)

    @app.post("/v1/his/images/upload", include_in_schema=False)
    def his_upload_image(body: HospitalImageUploadRequest):
        try:
            res = hospital.upload_hospital_image(body)
            return safe_json(res, 200)
        except (ValueError, InputImageError) as err:
            return safe_json({"ok": False, "message": str(err)}, 422)

    @app.get("/v1/his/reports/{report_id}", include_in_schema=False)
    def his_get_report_detail(report_id: str):
        report = hospital.get_report(report_id)
        if report is None:
            return safe_json({"ok": False, "message": "未找到对应的眼底检查报告。"}, 404)
        return safe_json({"ok": True, "report": report}, 200)

    @app.get("/v1/his/reports/{report_id}/{name}", include_in_schema=False)
    def his_view_report(report_id: str, name: str, request: Request):
        if name == "patient.html":
            doc = hospital.render_patient_report_html(report_id)
            if doc is None:
                return Response(status_code=404)
            return Response(doc.encode("utf-8"), media_type="text/html; charset=utf-8",
                            headers={"X-Content-Type-Options": "nosniff"})
        if name == "doctor.html":
            explanation_label = report_explainer.label if report_explainer and _local_report_request(request) else None
            doc = hospital.render_doctor_report_html(
                report_id, report_explanation_label=explanation_label
            )
            if doc is None:
                return Response(status_code=404)
            return Response(doc.encode("utf-8"), media_type="text/html; charset=utf-8",
                            headers={"X-Content-Type-Options": "nosniff"})
        if name in {"original.jpg", "overlay.jpg"}:
            blob = hospital.read_report_media(report_id, name)
            if blob is None:
                return Response(status_code=404)
            return Response(blob, media_type="image/jpeg", headers={"X-Content-Type-Options": "nosniff"})
        return Response(status_code=404)

    @app.post("/v1/his/reports/{report_id}/report-explanation", include_in_schema=False)
    def his_report_explanation(report_id: str, request: Request):
        if report_explainer is None or not _local_report_request(request):
            return safe_json({"ok": False, "message": "请从本机医生端打开报告后生成解读。"}, 404)
        report = hospital.get_report(report_id)
        if report is None:
            return safe_json({"ok": False, "message": "未找到对应的眼底报告。"}, 404)
        if not report_explanation_gate.acquire(blocking=False):
            return safe_json({"ok": False, "message": "模型正在解读另一份报告，请稍后重试。"}, 429)
        try:
            result = report_explainer.explain(report["screening"], report["care_plan"]["clinical_decision"])
        except LocalExplanationUnavailable as error:
            return safe_json({"ok": False, "message": str(error) or "模型暂未完成解读，请稍后重试。"}, 503)
        finally:
            report_explanation_gate.release()
        return safe_json({"ok": True, **result})

    @app.get("/v1/his/portal/config", include_in_schema=False)
    def his_portal_config(request: Request):
        cloud_ready = cloud_chat is not None and _local_report_request(request)
        return safe_json({
            "ok": True,
            "ready": ready(),
            "cloud_available": cloud_ready,
            "llm_label": getattr(report_explainer, "label", None),
            "default_backend": "cloud" if cloud_ready else "local",
        })

    @app.post("/v1/his/portal/chat", include_in_schema=False)
    def his_portal_chat(body: PortalChatRequest, request: Request):
        from backend.portal_pages import handle_doctor_records_query

        if body.backend == "cloud":
            if cloud_chat is None or not _local_report_request(request):
                return safe_json({"ok": False, "reply": "此门户暂未启用云端智能体，可继续使用本地模式。"}, 503)
            try:
                cloud_context, local_meta = build_sanitized_context(
                    hospital, body, engine=app.state.engine, gate=gate,
                )
                sanitized_msg = sanitize_query_for_cloud(
                    body.query,
                    patient_name=local_meta.get("patient_name"),
                    phone=local_meta.get("phone"),
                    role=body.role,
                )
                cloud_res = cloud_chat.chat(
                    body,
                    sanitized_message=sanitized_msg,
                    context=cloud_context,
                )
                return safe_json(merge_bridge_response(
                    cloud_res, local_meta, role=body.role, backend="cloud",
                ))
            except PatientInferenceBusy as err:
                return safe_json({"ok": False, "reply": str(err)}, 429)
            except ValueError as error:
                return safe_json({"ok": False, "reply": str(error)}, 422)
            except CloudChatUnavailable as error:
                return safe_json({"ok": False, "reply": str(error)}, 502)
            except RuntimeError as err:
                return safe_json({"ok": False, "reply": str(err)}, 503)

        if body.role == "doctor" and body.action == "auto" and any(
            k in (body.query or "") for k in ("调出", "调阅", "全部已归档")
        ):
            phone = (body.phone or "").strip() or hospital.get_active_phone("doctor")
            if phone:
                eye_arg = "" if body.eye == "auto" else ("左眼" if body.eye == "left" else "右眼")
                rec = handle_doctor_records_query(hospital, f"{phone} {eye_arg} {body.query}")
                return safe_json({
                    "ok": True,
                    "role": "doctor",
                    "backend": "local",
                    "intent": "records_list",
                    **rec,
                    "overview": hospital.get_patient_overview(phone),
                    "agent_trace": [
                        {"agent": "A1 · 导诊与急症守门", "status": "done", "summary": "识别为医生调阅已归档报告"},
                        {"agent": "A4 · 档案历史调阅", "status": "done", "summary": f"已检索 {len(rec.get('reports') or [])} 份历史临床报告"},
                    ],
                    "citations": [],
                    "urgent_detected": False,
                }, 200)

        try:
            local_context, local_meta = build_sanitized_context(
                hospital, body, engine=app.state.engine, gate=gate,
            )
            agent_res = invoke_clinical_agent_graph(
                clinical_graph,
                role=body.role,
                query=body.query,
                action=body.action,
                eye=body.eye,
                session_id=body.session_id,
                context=local_context,
                allow_llm=_local_report_request(request),
            )
            return safe_json(merge_bridge_response(
                agent_res, local_meta, role=body.role, backend="local",
            ), 200)
        except PatientInferenceBusy as err:
            return safe_json({"ok": False, "reply": str(err)}, 429)
        except RuntimeError as err:
            return safe_json({"ok": False, "reply": str(err)}, 503)

    @app.post("/v1/his/portal/chat/stream", include_in_schema=False)
    async def his_portal_chat_stream(body: PortalChatRequest, request: Request):
        from backend.cloud_bridge import _needs_report_analysis
        from backend.hospital_system import extract_eye, extract_phone

        def _sse(event: str, payload: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        async def _generate():
            try:
                if body.backend == "cloud" and (cloud_chat is None or not _local_report_request(request)):
                    yield _sse("error", {"ok": False, "reply": "此门户暂未启用云端智能体，请切换本地离线模式。"})
                    return

                yield _sse("trace", {
                    "step": 1,
                    "total": 4,
                    "agent": "H1 · 档案与影像调度",
                    "summary": "正在检索院内患者档案与影像队列",
                    "label": "正在检索院内患者档案与影像队列...",
                })

                channel = "doctor" if body.role == "doctor" else (f"patient:{body.session_id}" if body.session_id else "patient")
                phone = extract_phone(body.phone or "") or extract_phone(body.query) or hospital.get_active_phone(channel)
                overview_preview = hospital.get_patient_overview(phone) if phone else None
                pending_eyes = set((overview_preview or {}).get("pending_eyes") or [])
                target_eye = extract_eye(body.query) if body.eye == "auto" else body.eye
                will_infer = bool(
                    overview_preview
                    and _needs_report_analysis(body)
                    and pending_eyes
                    and (target_eye is None or target_eye in pending_eyes)
                )

                step2_label = (
                    "正在运行本地六模型视觉引擎与四类病灶定位..."
                    if will_infer
                    else "正在提取结构化筛查证据并执行隐私脱敏..."
                )
                yield _sse("trace", {
                    "step": 2,
                    "total": 4,
                    "agent": "V1 · 本地视觉引擎与脱敏" if will_infer else "B1 · 脱敏上下文构建",
                    "summary": step2_label,
                    "label": step2_label,
                })

                ctx, local_meta = await run_in_threadpool(
                    build_sanitized_context, hospital, body, engine=app.state.engine, gate=gate,
                )

                greeting_prefix = ""
                patient_name = local_meta.get("patient_name")
                if local_meta.get("bound") and patient_name:
                    if body.role == "doctor":
                        if body.action in {"bind", "report_or_diagnose"} or will_infer or (ctx.get("active_report") is not None):
                            greeting_prefix = f"会诊患者：**{patient_name}**（{local_meta.get('phone') or '--'}）\n"
                    elif not local_meta.get("has_history"):
                        greeting_prefix = f"{patient_name}您好，"

                loop = asyncio.get_running_loop()
                queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
                backend_used = "cloud" if body.backend == "cloud" else "local"

                def _run_stream():
                    try:
                        if body.backend == "cloud":
                            sanitized_msg = sanitize_query_for_cloud(
                                body.query,
                                patient_name=local_meta.get("patient_name"),
                                phone=local_meta.get("phone"),
                                role=body.role,
                            )
                            iterator = cloud_chat.stream_chat(
                                body,
                                sanitized_message=sanitized_msg,
                                context=ctx,
                            )
                        else:
                            allow_llm = _local_report_request(request)
                            iterator = stream_clinical_agent_events(
                                hospital=hospital,
                                get_engine=lambda: app.state.engine,
                                inference_gate=gate,
                                llm_generate=getattr(report_explainer, "generate_agent_reply", None),
                                llm_stream=getattr(report_explainer, "stream_agent_reply", None),
                                explain_patient=getattr(report_explainer, "explain_patient", None),
                                include_report_link=True,
                                role=body.role,
                                query=body.query,
                                action=body.action,
                                eye=body.eye,
                                session_id=body.session_id,
                                context=ctx,
                                allow_llm=allow_llm,
                                enable_media_search=True,
                                allow_media_network=_local_report_request(request),
                            )
                        for ev in iterator:
                            loop.call_soon_threadsafe(queue.put_nowait, ("event", ev))
                    except Exception as exc:
                        loop.call_soon_threadsafe(queue.put_nowait, ("exc", exc))
                    finally:
                        loop.call_soon_threadsafe(queue.put_nowait, ("end", None))

                worker = loop.run_in_executor(None, _run_stream)
                sent_prefix = False
                final_agent_res: dict[str, Any] | None = None

                try:
                    while True:
                        kind, payload_item = await queue.get()
                        if kind == "end":
                            break
                        if kind == "exc":
                            raise payload_item
                        ev = payload_item
                        ev_type = ev.get("type")
                        if ev_type == "trace":
                            yield _sse("trace", {
                                "step": ev.get("step", 3),
                                "total": ev.get("total", 4),
                                "agent": ev.get("agent", ""),
                                "summary": ev.get("summary", ""),
                                "label": ev.get("label") or ev.get("summary") or "正在推理中...",
                            })
                        elif ev_type == "delta":
                            chunk_text = ev.get("text") or ""
                            if not chunk_text:
                                continue
                            if not sent_prefix:
                                sent_prefix = True
                                if greeting_prefix and patient_name and patient_name not in chunk_text:
                                    chunk_text = greeting_prefix + chunk_text
                            if len(chunk_text) <= 18:
                                yield _sse("delta", {"text": chunk_text})
                                await asyncio.sleep(0)
                            else:
                                for idx in range(0, len(chunk_text), 6):
                                    yield _sse("delta", {"text": chunk_text[idx: idx + 6]})
                                    await asyncio.sleep(0.012)
                        elif ev_type == "replace_text":
                            rep_text = ev.get("text") or ""
                            if greeting_prefix and patient_name and patient_name not in rep_text:
                                rep_text = greeting_prefix + rep_text
                            sent_prefix = True
                            yield _sse("replace", {"text": rep_text})
                        elif ev_type == "result":
                            final_agent_res = ev.get("response")
                finally:
                    await worker

                if final_agent_res is None:
                    raise RuntimeError("智能体未返回最终结构化结果。")

                if not final_agent_res.get("media_cards") and not final_agent_res.get("needs_followup"):
                    active_rep = (ctx or {}).get("active_report") or {}
                    lbls = list(active_rep.get("reached_labels") or [])
                    dr_g = active_rep.get("dr_grade")
                    if isinstance(dr_g, int) and 1 <= dr_g <= 4:
                        lbls.append(f"DR{dr_g}")
                    for trig in (active_rep.get("clinical_decision") or {}).get("trigger_items") or []:
                        if trig.get("code"):
                            lbls.append(str(trig["code"]))
                    supp_cards = await run_in_threadpool(
                        _collect_media_cards,
                        query=body.query,
                        label_codes=lbls,
                        role=body.role,
                        intent=str(final_agent_res.get("intent") or "knowledge_education"),
                        active_report=active_rep or None,
                        urgent_detected=bool(final_agent_res.get("urgent_detected")),
                        knowledge_entries=list(final_agent_res.get("citations") or []),
                        allow_network=_local_report_request(request),
                    )
                    if supp_cards:
                        final_agent_res = {**final_agent_res, "media_cards": supp_cards}

                merged = merge_bridge_response(final_agent_res, local_meta, role=body.role, backend=backend_used)
                if not sent_prefix and merged.get("reply"):
                    yield _sse("delta", {"text": merged["reply"]})
                yield _sse("done", merged)
            except PatientInferenceBusy as err:
                yield _sse("error", {"ok": False, "reply": str(err)})
            except CloudChatUnavailable as err:
                yield _sse("error", {"ok": False, "reply": str(err)})
            except ValueError as err:
                yield _sse("error", {"ok": False, "reply": str(err)})
            except RuntimeError as err:
                yield _sse("error", {"ok": False, "reply": str(err)})
            except Exception:
                yield _sse("error", {"ok": False, "reply": "本次智能体处理异常，请稍后重试。"})

        return StreamingResponse(
            _generate(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "Content-Encoding": "identity",
            },
        )

    @app.post("/v1/his/agent/patient/session", tags=["hospital_agent"])
    def his_agent_patient_session(body: AgentQueryRequest, request: Request, key: str | None = Security(KEY_HEADER)):
        rid = request_id(request)
        if not authorized(key):
            return safe_json(failure_response("error", "接口认证失败。", rid, reason="unauthorized"), 401)
        from backend.portal_pages import handle_patient_session_query

        return safe_json(handle_patient_session_query(hospital, body.query), 200)

    @app.post("/v1/his/agent/patient/report", tags=["hospital_agent"])
    def his_agent_patient_report(body: AgentQueryRequest, request: Request, key: str | None = Security(KEY_HEADER)):
        rid = request_id(request)
        if not authorized(key):
            return safe_json(failure_response("error", "接口认证失败。", rid, reason="unauthorized"), 401)
        from backend.portal_pages import handle_patient_report_query

        if not gate.acquire(blocking=False):
            return safe_json({"ok": False, "reply": "当前推理队列正忙，请稍候几秒再试。"}, 429)
        try:
            return safe_json(handle_patient_report_query(hospital, body.query, app.state.engine), 200)
        except RuntimeError as err:
            return safe_json({"ok": False, "reply": str(err)}, 503)
        finally:
            gate.release()

    @app.post("/v1/his/agent/patient/symptom", tags=["hospital_agent"])
    def his_agent_patient_symptom(body: AgentQueryRequest, request: Request, key: str | None = Security(KEY_HEADER)):
        rid = request_id(request)
        if not authorized(key):
            return safe_json(failure_response("error", "接口认证失败。", rid, reason="unauthorized"), 401)
        from backend.portal_pages import handle_patient_symptom_query

        return safe_json(handle_patient_symptom_query(hospital, body.query), 200)

    @app.post("/v1/his/agent/doctor/patient", tags=["hospital_agent"])
    def his_agent_doctor_patient(body: AgentQueryRequest, request: Request, key: str | None = Security(KEY_HEADER)):
        rid = request_id(request)
        if not authorized(key):
            return safe_json(failure_response("error", "接口认证失败。", rid, reason="unauthorized"), 401)
        from backend.portal_pages import handle_doctor_patient_query

        return safe_json(handle_doctor_patient_query(hospital, body.query), 200)

    @app.post("/v1/his/agent/doctor/diagnose", tags=["hospital_agent"])
    def his_agent_doctor_diagnose(body: AgentQueryRequest, request: Request, key: str | None = Security(KEY_HEADER)):
        rid = request_id(request)
        if not authorized(key):
            return safe_json(failure_response("error", "接口认证失败。", rid, reason="unauthorized"), 401)
        from backend.portal_pages import handle_doctor_diagnose_query

        if not gate.acquire(blocking=False):
            return safe_json({"ok": False, "reply": "当前推理队列正忙，请稍候再试。"}, 429)
        try:
            return safe_json(handle_doctor_diagnose_query(hospital, body.query, app.state.engine), 200)
        except RuntimeError as err:
            return safe_json({"ok": False, "reply": str(err)}, 503)
        finally:
            gate.release()

    @app.post("/v1/his/agent/doctor/records", tags=["hospital_agent"])
    def his_agent_doctor_records(body: AgentQueryRequest, request: Request, key: str | None = Security(KEY_HEADER)):
        rid = request_id(request)
        if not authorized(key):
            return safe_json(failure_response("error", "接口认证失败。", rid, reason="unauthorized"), 401)
        from backend.portal_pages import handle_doctor_records_query

        return safe_json(handle_doctor_records_query(hospital, body.query), 200)

    # --- Living Agent-Managed Ophthalmology Knowledge Hub routes ---

    @app.get("/v1/his/knowledge", include_in_schema=False)
    def his_list_knowledge(category: str = "all", q: str = "", role: str = "all", knowledge_type: str = "all"):
        custom_entries = hospital.list_custom_knowledge()
        role_clean = (role or "all").strip().lower()
        items = list_all_knowledge_items(
            custom_entries,
            category=category,
            query=q,
            role=role_clean,
            knowledge_type=knowledge_type,
        )
        payload_items = []
        for item in items:
            row = {
                "code": item["code"],
                "title": item["title"],
                "doc": item["doc"],
                "audience": item["audience"],
                "knowledge_type": item["knowledge_type"],
                "authority": item["authority"],
                "category": item["category"],
                "keywords": item["keywords"],
                "patient_content": item["patient_content"],
                "clinical_content": item["clinical_content"],
                "videos": [] if role_clean == "doctor" else item["videos"],
                "articles": item["articles"],
                "source_meta": item["source_meta"],
                "updated_utc": item["updated_utc"],
                "is_custom": item["is_custom"],
            }
            if role_clean == "patient":
                row["active_content"] = item["patient_content"]
            elif role_clean == "doctor":
                row["active_content"] = item["clinical_content"]
            payload_items.append(row)
        return safe_json(
            {
                "ok": True,
                "total": len(payload_items),
                "custom_count": sum(1 for it in payload_items if it["is_custom"]),
                "items": payload_items,
            },
            200,
        )

    @app.post("/v1/his/knowledge/curate/stream", include_in_schema=False)
    async def his_curate_knowledge_stream(body: KnowledgeCurateRequest, request: Request):
        if not _local_report_request(request):
            return safe_json({"ok": False, "message": "仅限本机浏览器工作台触发 Agent 自主采集与编撰。"}, 403)

        def _sse(event: str, payload: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        topic = body.topic.strip()
        resolved_cat, _ = extract_ophthalmic_topic(topic)
        final_cat = resolved_cat if body.category in {"", "auto", "all"} else body.category.strip().lower()

        async def _curate():
            try:
                yield _sse(
                    "trace",
                    {
                        "step": 1,
                        "total": 4,
                        "agent": "C1 · 权威临床文献与指南检索",
                        "summary": f"正在面向医生端检索「{topic}」PubMed 文献与权威眼科指南共识...",
                    },
                )
                articles = await run_in_threadpool(
                    search_medical_articles,
                    topic,
                    role="doctor",
                    limit=2,
                    allow_network=body.allow_network,
                )

                yield _sse(
                    "trace",
                    {
                        "step": 2,
                        "total": 4,
                        "agent": "C2 · 患者科普视频精选",
                        "summary": f"已锁定 {len(articles)} 篇权威临床参考，正在为患者科普侧匹配 B 站科普视频...",
                    },
                )
                videos = await run_in_threadpool(
                    search_bilibili_videos,
                    topic,
                    limit=2,
                    allow_network=body.allow_network,
                )

                yield _sse(
                    "trace",
                    {
                        "step": 3,
                        "total": 4,
                        "agent": "C3 · 医患双端内容分化编撰",
                        "summary": f"正在生成「患者亲切科普与问诊提示」与「医生权威循证要点」...",
                    },
                )

                ref_entries = [
                    {
                        "code": f"WEB_REF_{idx + 1}",
                        "title": art["title"],
                        "doc": art["domain"],
                        "authority": art["domain"],
                        "knowledge_type": "权威指南",
                        "excerpt": art["snippet"],
                    }
                    for idx, art in enumerate(articles)
                ]

                def _build_draft_texts() -> tuple[str, str, str]:
                    mode = "offline_template"
                    patient_text = ""
                    clinical_text = ""
                    llm_ok = (
                        report_explainer is not None
                        and callable(getattr(report_explainer, "is_available", None))
                        and report_explainer.is_available()
                        and body.allow_network
                    )
                    if llm_ok:
                        try:
                            patient_text = report_explainer.generate_agent_reply(
                                role="patient",
                                intent="knowledge_education",
                                user_query=(
                                    f"请面向眼科患者，用通俗易懂的日常中文撰写关于「{topic}」的科普与就医提示，"
                                    "讲清常见原因、日常护眼习惯、去医院前可以观察哪些情况以及急诊警示信号，不要出现英文缩写、代码编号或晦涩专业术语。"
                                ),
                                clinical_context={"bound": False},
                                knowledge_entries=ref_entries,
                                base_reply="",
                            )
                            clinical_text = report_explainer.generate_agent_reply(
                                role="doctor",
                                intent="knowledge_education",
                                user_query=(
                                    f"请严格面向眼科医师，依据权威临床指南与检索文献整理关于「{topic}」的循证临床问答速查："
                                    "涵盖核心临床表现、指南/共识依据、关键鉴别诊断与必查辅助检查（如 OCT/OCTA/FFA/眼压/视野）以及 L0-L4 随访转诊边界。"
                                ),
                                clinical_context={"bound": False},
                                knowledge_entries=ref_entries,
                                base_reply="",
                            )
                            mode = "maas_llm"
                        except Exception:
                            patient_text = ""
                            clinical_text = ""

                    if not patient_text:
                        art_highlights = "；".join(a["snippet"] for a in articles if a.get("snippet"))
                        patient_text = (
                            f"很多朋友看到「{topic}」时会有点担心，其实先不用慌。简单来说，{art_highlights or '它与眼底或视功能健康密切相关，早发现早管理都很稳妥。'}\n\n"
                            "平时可以顺手做好的几件小事：\n"
                            "1. 按医生或眼健康管家的提醒定期复查眼底或常规视力，把前后两次结果放在一起对比最有参考价值。\n"
                            "2. 如果平时觉得眼睛发糊、干涩或看直线发弯，可以记一下是左眼还是右眼、持续了几天，来找我做一次温和预问诊或直接带给医生看。\n"
                            "3. 急诊提醒：如果突然出现视力明显下降、眼前大量黑影飞蚊、闪光感或剧烈眼痛头痛，请别等待，尽快前往眼科急诊排查。"
                        )
                    if not clinical_text:
                        ref_titles = "；".join(f"{a['title']}（{a['domain']}）" for a in articles if a.get("title"))
                        clinical_text = (
                            f"**核心临床要点（{topic}）**：\n"
                            "- **指南与文献参考**：" + (ref_titles or "中华医学会眼科学分会及 AAO 现行临床诊疗指南共识") + "。\n"
                            "- **鉴别诊断与必查辅助检查**：眼底彩照可作为初筛底图，临床确诊与分期需结合裂隙灯、黄斑结构 OCT/OCTA、Goldmann 眼压、房角镜、视野或 FFA 等针对性检查。\n"
                            "- **随访与转诊边界**：高危异常、活动性渗出/新生血管或动态进展提示须纳入 L3/L4 缩短复查周期并转眼底/专科面诊；突发急症症状优先绿色通道急诊。\n"
                            "- **医学边界**：本条目仅作临床循证参考，不作为最终临床确诊结论或具体处方依据。"
                        )
                    return patient_text, clinical_text, mode

                patient_raw, clinical_raw, synth_mode = await run_in_threadpool(_build_draft_texts)

                yield _sse(
                    "trace",
                    {
                        "step": 4,
                        "total": 4,
                        "agent": "C4 · 医疗边界与零表情合规审查",
                        "summary": "正在校验零表情输出、脱敏检索合规性及双端诊疗边界声明...",
                    },
                )

                patient_clean = strip_emoji(patient_raw).strip()
                clinical_clean = strip_emoji(clinical_raw).strip()
                if "确诊" not in clinical_clean and "不作为" not in clinical_clean:
                    clinical_clean += "\n\n（注：本条目仅作临床辅助与科普参考，不作为最终临床确诊结论或处方依据。）"

                raw_slug = re.sub(r"[^A-Z0-9]+", "_", final_cat.upper()).strip("_") or "OPHTH"
                code = f"SRC_AGENT_{raw_slug}_{datetime.now(timezone.utc).strftime('%m%d%H%M')}_{uuid.uuid4().hex[:4].upper()}"
                keywords = [tok for tok in re.split(r"[\s,，、/]+", topic) if tok]
                if final_cat not in keywords:
                    keywords.append(final_cat)

                authority_label = " / ".join(
                    dict.fromkeys(str(a.get("domain") or "").strip() for a in articles if a.get("domain"))
                ) or "Agent 循证文献检索与双视角整理"
                draft = {
                    "code": code,
                    "title": strip_emoji(topic),
                    "category": final_cat,
                    "keywords": keywords[:8],
                    "patient_content": patient_clean,
                    "clinical_content": clinical_clean,
                    "videos": videos,
                    "articles": articles,
                    "source_meta": {
                        "origin": "agent_curated",
                        "synthesis_mode": synth_mode,
                        "authority": authority_label,
                        "knowledge_type": "临床与科普",
                        "curated_utc": datetime.now(timezone.utc).isoformat(),
                    },
                    "created_by": "agent",
                }
                yield _sse("draft", {"ok": True, "draft": draft})
                yield _sse("done", {"ok": True, "draft": draft})
            except Exception as err:
                yield _sse("error", {"ok": False, "message": f"知识采集流程中断：{err}"})

        return StreamingResponse(
            _curate(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "Content-Encoding": "identity",
            },
        )

    @app.post("/v1/his/knowledge", include_in_schema=False)
    def his_save_knowledge(body: KnowledgeSaveRequest, request: Request):
        if not _local_report_request(request):
            return safe_json({"ok": False, "message": "仅限本机浏览器工作台发布或编辑知识条目。"}, 403)
        try:
            saved = hospital.upsert_custom_knowledge(body.model_dump())
            return safe_json({"ok": True, "entry": saved}, 200)
        except ValueError as err:
            return safe_json({"ok": False, "message": str(err)}, 400)

    @app.delete("/v1/his/knowledge/{code}", include_in_schema=False)
    def his_delete_knowledge(code: str, request: Request):
        if not _local_report_request(request):
            return safe_json({"ok": False, "message": "仅限本机浏览器工作台删除自定义知识条目。"}, 403)
        try:
            deleted = hospital.delete_custom_knowledge(code)
            if not deleted:
                return safe_json({"ok": False, "message": f"未找到编码为 {code} 的自定义知识条目。"}, 404)
            return safe_json({"ok": True, "deleted": True, "code": code.upper()}, 200)
        except ValueError as err:
            return safe_json({"ok": False, "message": str(err)}, 400)

    frontend_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    frontend_index = frontend_dist / "index.html"
    if frontend_index.is_file():
        assets_dir = frontend_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend_assets")

        @app.get("/", include_in_schema=False)
        @app.get("/patient", include_in_schema=False)
        @app.get("/patient/{subpath:path}", include_in_schema=False)
        @app.get("/doctor", include_in_schema=False)
        @app.get("/doctor/{subpath:path}", include_in_schema=False)
        @app.get("/imaging", include_in_schema=False)
        @app.get("/knowledge", include_in_schema=False)
        @app.get("/knowledge/{subpath:path}", include_in_schema=False)
        def frontend_root(subpath: str = ""):
            return FileResponse(
                str(frontend_index),
                headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
            )

    return app
