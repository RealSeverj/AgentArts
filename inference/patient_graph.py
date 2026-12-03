"""Patient portal workflow shared by FastAPI and the AgentArts runtime."""
from __future__ import annotations

from threading import BoundedSemaphore
from typing import Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import tracing_context

from inference.hospital_system import HospitalSystemStore, PortalChatRequest
from inference.local_llm import LocalExplanationUnavailable
from inference.portal_pages import handle_portal_chat, patient_chat_action, patient_portal_report


class PatientGraphState(TypedDict, total=False):
    request: PortalChatRequest
    allow_explanation: bool
    report: dict[str, Any] | None
    response: dict[str, Any]


class PatientInferenceBusy(RuntimeError):
    """The shared image inference slot is busy."""


def build_patient_graph(
    hospital: HospitalSystemStore, *,
    get_engine: Callable[[], Any],
    inference_gate: BoundedSemaphore,
    explain: Callable[[dict], str] | None = None,
    include_report_link: bool = True,
):
    def route(state: PatientGraphState) -> Literal["report", "portal"]:
        return "report" if patient_chat_action(state["request"]) == "report_or_diagnose" else "portal"

    def portal(state: PatientGraphState) -> PatientGraphState:
        return {"response": handle_portal_chat(hospital, state["request"], None)}

    def report(state: PatientGraphState) -> PatientGraphState:
        if not inference_gate.acquire(blocking=False):
            raise PatientInferenceBusy("推理服务正忙，请稍候片刻再试。")
        try:
            response, saved_report = patient_portal_report(
                hospital, state["request"], get_engine(), include_report_link=include_report_link,
            )
        finally:
            inference_gate.release()
        return {"response": response, "report": saved_report}

    def after_report(state: PatientGraphState) -> Literal["explain", "__end__"]:
        decision = ((state["report"] or {}).get("care_plan") or {}).get("clinical_decision")
        if explain is not None and state["allow_explanation"] and decision:
            if decision.get("status") not in {"emergency", "image_ungradable"}:
                return "explain"
        return END

    def explain_report(state: PatientGraphState) -> PatientGraphState:
        response = state["response"].copy()
        decision = state["report"]["care_plan"]["clinical_decision"]
        try:
            detail = explain(decision)
        except LocalExplanationUnavailable:
            response["report_explanation_status"] = "unavailable"
        else:
            if detail:
                response["reply"] += f"\n\n再多说一句：{detail}"
                response["report_explanation_status"] = "generated"
        return {"response": response}

    graph = StateGraph(PatientGraphState)
    graph.add_node("portal", portal)
    graph.add_node("report", report)
    graph.add_node("explain", explain_report)
    graph.add_conditional_edges(START, route)
    graph.add_conditional_edges("report", after_report)
    graph.add_edge("portal", END)
    graph.add_edge("explain", END)
    return graph.compile()


def invoke_patient_graph(graph: CompiledStateGraph, request: PortalChatRequest, *,
                         allow_explanation: bool) -> dict[str, Any]:
    # Graph state can contain patient identifiers and reports.
    with tracing_context(enabled=False):
        result = graph.invoke({"request": request, "allow_explanation": allow_explanation})
    return result["response"]
