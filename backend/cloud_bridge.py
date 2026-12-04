"""Local-to-cloud sanitized context builder and response merger for AgentArts."""
from __future__ import annotations

from threading import BoundedSemaphore
from typing import Any

from backend.clinical.clinical_workflow import _coerce_str_list, _detect_urgent_symptoms, _extract_predictions
from backend.hospital_system import (
    EYE_CN,
    EYE_MEDICAL,
    PHONE_RE,
    HospitalSystemStore,
    PortalChatRequest,
    extract_eye,
    extract_phone,
)
from backend.patient_graph import PatientInferenceBusy


def sanitize_query_for_cloud(
    query: str,
    *,
    patient_name: str | None = None,
    phone: str | None = None,
    role: str = "patient",
) -> str:
    """Strip personal identifiers (phone numbers, patient names) before sending text to cloud."""
    text = PHONE_RE.sub("", query or "")
    if phone:
        text = text.replace(phone, "")
    if patient_name and patient_name.strip():
        replacement = "该患者" if role == "doctor" else ""
        text = text.replace(patient_name.strip(), replacement)
    text = " ".join(text.split()).strip(" ，,。.")
    if text:
        return text
    return "查询患者脱敏档案与影像状态" if role == "doctor" else "查看个人脱敏档案与检查状态"


def _needs_report_analysis(req: PortalChatRequest) -> bool:
    q = (req.query or "").strip().lower()
    if req.role == "doctor":
        if req.action == "report_or_diagnose":
            return True
        if req.action == "bind":
            return False
        return any(k in q for k in ("分析", "诊断", "判读", "新片", "辅助", "左眼", "右眼", "报告", "结果", "对比"))

    if _detect_urgent_symptoms(_coerce_str_list(q)):
        return False
    if req.action == "report_or_diagnose":
        return True
    if req.action in {"bind", "symptom", "education"}:
        return False
    if any(k in q for k in ("青光眼", "白内障", "飞蚊", "注意什么", "科普", "怎么发生", "豹纹", "玻璃膜疣", "激光瘢痕")):
        return False
    if any(k in q for k in ("今早", "突然", "黑影", "闪光", "模糊", "疼", "痛", "遮挡", "怎么回事", "咋回事")):
        return False
    return any(k in q for k in ("报告", "情况", "左眼", "右眼", "解读", "结果", "检查", "新照片", "对比"))


def build_sanitized_context(
    hospital: HospitalSystemStore,
    req: PortalChatRequest,
    *,
    engine: Any,
    gate: BoundedSemaphore,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Query local SQLite / run local GPU inference when needed and return (cloud_context, local_meta)."""
    channel = "doctor" if req.role == "doctor" else (f"patient:{req.session_id}" if req.session_id else "patient")
    phone = extract_phone(req.phone or "") or extract_phone(req.query) or hospital.get_active_phone(channel)

    overview = hospital.get_patient_overview(phone) if phone else None
    if phone and overview is not None:
        hospital.set_active_phone(channel, phone)

    custom_kb = hospital.list_custom_knowledge()
    if overview is None:
        unbound_ctx: dict[str, Any] = {
            "bound": False,
            "patient_profile": None,
            "pending_eyes": [],
            "available_eyes": [],
            "history_summaries": [],
            "active_report": None,
        }
        if custom_kb:
            unbound_ctx["custom_knowledge"] = custom_kb
        return (
            unbound_ctx,
            {
                "bound": False,
                "phone": phone,
                "patient_name": None,
                "overview": None,
                "eye": None,
            },
        )

    patient = overview["patient"]
    patient_profile = {
        "age": patient.get("age"),
        "gender": patient.get("gender"),
        "chronic_history": patient.get("chronic_history") or "",
        "eye_history": patient.get("eye_history") or "",
    }

    eye_summaries: list[str] = []
    seen_eyes: set[str] = set()
    for r in overview.get("reports") or []:
        if r["eye"] in seen_eyes:
            continue
        seen_eyes.add(r["eye"])
        rep = hospital.get_report(r["report_id"])
        if not rep:
            continue
        _, reached, dr_grade = _extract_predictions(rep["screening"])
        eye_cn = EYE_CN.get(r["eye"], r["eye"])
        eye_summaries.append(
            f"{eye_cn}最近记录({rep['analyzed_utc'][:10]})：糖网{dr_grade if dr_grade is not None else '--'}级，"
            f"关注项:{'、'.join(sorted(reached)) if reached else '未见明显异常'}"
        )

    active_report_ctx: dict[str, Any] | None = None
    local_meta: dict[str, Any] = {
        "bound": True,
        "phone": phone,
        "patient_name": patient.get("name"),
        "overview": overview,
        "eye": None,
        "has_image": None,
        "has_new_image": None,
        "patient_report_url": None,
        "doctor_report_url": None,
        "clinical_level": None,
        "clinical_decision": None,
        "comparison": None,
    }

    if _needs_report_analysis(req):
        eye = extract_eye(req.query) if req.eye == "auto" else req.eye
        if not gate.acquire(blocking=False):
            raise PatientInferenceBusy("推理服务正忙，请稍候片刻再试。")
        try:
            res = hospital.analyze_or_fetch_eye(phone=phone, eye=eye, engine=engine)
        finally:
            gate.release()

        overview = hospital.get_patient_overview(phone) or overview
        local_meta["overview"] = overview
        local_meta["eye"] = res.get("eye")
        local_meta["has_image"] = res.get("has_image")
        local_meta["has_new_image"] = res.get("has_new_image")

        rep = res.get("report")
        if rep is not None:
            scr = rep["screening"]
            care = rep["care_plan"]
            decision = care.get("clinical_decision") or {}
            _, reached, dr_grade = _extract_predictions(scr)
            quality = (scr.get("results") or {}).get("quality") or {}
            quality_label = (quality.get("output") or {}).get("predicted_label") if quality.get("status") == "completed" else None
            review = (scr.get("report_summary") or {}).get("clinical_review") or {}
            lesion_legend = (scr.get("visual_report") or {}).get("legend") or []
            lesion_names = [item["name"] for item in lesion_legend if item.get("name")]

            local_meta["patient_report_url"] = rep["urls"]["patient_report_url"]
            local_meta["doctor_report_url"] = rep["urls"]["doctor_report_url"]
            local_meta["clinical_decision"] = decision
            local_meta["clinical_level"] = decision.get("level")
            local_meta["comparison"] = rep.get("comparison")

            ext = rep.get("extended_findings") or {}
            disc = ext.get("optic_disc") or {}
            burden = ext.get("lesion_burden") or {}
            media = ext.get("media_clarity") or {}
            vascular = ext.get("systemic_vascular") or {}
            extended_summary = {
                "vcdr": disc.get("vcdr"),
                "hcdr": disc.get("hcdr"),
                "acdr": disc.get("acdr"),
                "inter_eye_vcdr_diff": disc.get("inter_eye_vcdr_diff"),
                "asymmetry_alert": disc.get("asymmetry_alert"),
                "lesion_total_permille": burden.get("total_permille"),
                "media_clarity_label": media.get("label"),
                "systemic_vascular_label": vascular.get("label"),
            }

            active_report_ctx = {
                "eye": res.get("eye"),
                "has_image": bool(res.get("has_image")),
                "has_new_image": bool(res.get("has_new_image")),
                "analyzed_date": (rep.get("analyzed_utc") or "")[:10],
                "quality_label": quality_label,
                "dr_grade": dr_grade,
                "reached_labels": sorted(reached),
                "lesion_names": lesion_names,
                "care_priority": care.get("care_priority"),
                "priority_label": care.get("priority_label"),
                "followup_time": care.get("followup_time"),
                "clinical_decision": decision,
                "clinical_review_primary": review.get("primary") or "",
                "references": list(care.get("references") or []),
                "comparison": rep.get("comparison"),
                "extended_summary": extended_summary,
            }
        else:
            active_report_ctx = {
                "eye": res.get("eye"),
                "has_image": False,
                "has_new_image": False,
            }

    cloud_context = {
        "bound": True,
        "patient_profile": patient_profile,
        "pending_eyes": list(overview.get("pending_eyes") or []),
        "available_eyes": list(overview.get("available_eyes") or []),
        "history_summaries": eye_summaries,
        "active_report": active_report_ctx,
    }
    if custom_kb:
        cloud_context["custom_knowledge"] = custom_kb
    return cloud_context, local_meta


def merge_bridge_response(
    agent_res: dict[str, Any],
    local_meta: dict[str, Any],
    *,
    role: str,
    backend: str,
) -> dict[str, Any]:
    """Attach local patient identity, overview, and local A4 report links back onto the agent response."""
    reply = str(agent_res.get("reply") or agent_res.get("message") or "").strip()
    patient_name = local_meta.get("patient_name")
    phone = local_meta.get("phone")
    eye = local_meta.get("eye") or agent_res.get("eye")

    if local_meta.get("bound") and patient_name:
        if role == "doctor":
            if patient_name not in reply:
                reply = f"会诊患者：**{patient_name}**（{phone or '--'}）\n{reply}"
        elif patient_name not in reply and not reply.startswith(f"{patient_name}"):
            reply = f"{patient_name}您好，{reply}"

    if role == "patient" and local_meta.get("patient_report_url"):
        url = local_meta["patient_report_url"]
        if url not in reply:
            eye_cn = EYE_CN.get(eye or "", "眼底")
            reply += f"\n\n您的个人解读报告在这里（页面支持一键保存 PDF）：\n[打开您的{eye_cn}专属健康报告]({url})"
    elif role == "doctor" and local_meta.get("doctor_report_url"):
        url = local_meta["doctor_report_url"]
        if url not in reply:
            eye_med = EYE_MEDICAL.get(eye or "", "眼底")
            label_name = patient_name or "患者"
            reply += f"\n\n临床辅助诊断与病灶分析报告（支持导出 A4 PDF）：\n[打开{label_name}{eye_med}临床辅助报告]({url})"

    merged: dict[str, Any] = {
        "ok": agent_res.get("ok") is not False,
        "role": role,
        "backend": backend,
        "intent": agent_res.get("intent"),
        "bound": bool(local_meta.get("bound")) if "bound" in local_meta else agent_res.get("bound"),
        "phone": phone,
        "patient_name": patient_name,
        "eye": eye,
        "has_image": local_meta.get("has_image") if local_meta.get("has_image") is not None else agent_res.get("has_image"),
        "has_new_image": local_meta.get("has_new_image") if local_meta.get("has_new_image") is not None else agent_res.get("has_new_image"),
        "clinical_level": local_meta.get("clinical_level") or agent_res.get("clinical_level"),
        "clinical_decision": local_meta.get("clinical_decision") or agent_res.get("clinical_decision"),
        "comparison": local_meta.get("comparison") or agent_res.get("comparison"),
        "patient_report_url": local_meta.get("patient_report_url"),
        "doctor_report_url": local_meta.get("doctor_report_url"),
        "overview": local_meta.get("overview"),
        "agent_trace": agent_res.get("agent_trace") or [],
        "citations": agent_res.get("citations") or [],
        "media_cards": agent_res.get("media_cards") or [],
        "urgent_detected": bool(agent_res.get("urgent_detected")),
        "urgent_hits": agent_res.get("urgent_hits") or [],
        "symptom_context": agent_res.get("symptom_context"),
        "llm_status": agent_res.get("llm_status") or "not_needed",
        "report_explanation_status": agent_res.get("report_explanation_status"),
        "reply": reply,
    }
    return merged
