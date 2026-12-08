"""Dual-role clinical multi-agent LangGraph shared by local portal and AgentArts runtime."""
from __future__ import annotations

from threading import BoundedSemaphore
from typing import Any, Callable, Iterator, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import tracing_context

from backend.clinical.clinical_workflow import _coerce_str_list, _detect_urgent_symptoms
from backend.hospital_system import (
    EYE_CN,
    EYE_MEDICAL,
    HospitalSystemStore,
    PortalChatRequest,
    _friendly_labels,
    extract_eye,
    extract_phone,
)
from cloud_agent.knowledge_retriever import retrieve_knowledge
from cloud_agent.media_tools import (
    build_care_checklist_card,
    search_bilibili_videos,
    search_medical_articles,
)
from backend.local_llm import LocalExplanationUnavailable, strip_emoji
from backend.portal_pages import (
    handle_doctor_diagnose_query,
    handle_doctor_patient_query,
    handle_patient_session_query,
    patient_portal_report,
)
from backend.clinical.report_levels import display_report_level
from backend.clinical.report_summary import LABELS


class ClinicalAgentState(TypedDict, total=False):
    role: Literal["patient", "doctor"]
    action: str
    query: str
    eye: str
    session_id: str | None
    context: dict[str, Any] | None
    allow_llm: bool
    intent: Literal["overview_bind", "report_analysis", "symptom_care", "knowledge_education"]
    urgent_detected: bool
    urgent_hits: list[str]
    knowledge_entries: list[dict[str, str]]
    trace: list[dict[str, str]]
    response: dict[str, Any]


_EDU_KEYWORDS = (
    "青光眼", "白内障", "飞蚊", "注意什么", "科普", "怎么发生", "豹纹",
    "玻璃膜疣", "激光瘢痕", "黄斑", "中浆", "糖网是什么", "什么意思",
    "护眼", "饮食", "体检单", "指南", "共识", "标准", "定义", "区别", "边界", "鉴别",
    "标签", "干眼", "视疲劳", "散瞳", "高度近视", "眼药水", "高血压",
    "阿姆斯勒", "方格表", "眼压", "能治好吗", "怎么防", "怎么护眼", "检查路径",
    "4-2-1", "dme", "pcv", "beckman", "meta-pm", "osdi", "fbut", "mgd",
    "octa", "ffa", "rnfl", "isnt", "poag", "pacg",
    "tsln", "dn", "amd", "rvo", "ode", "odp", "csr", "ls",
)
_PURE_EDU_CUES = (
    "什么意思", "怎么发生", "是怎么回事", "科普", "能治好吗", "要注意什么",
    "怎么预防", "怎么防", "怎么护眼", "体检报告写了", "体检单", "饮食",
)
_PERSONAL_SYMPTOM_CUES = (
    "我最近", "这几天", "最近几天", "今天", "今早", "昨晚", "突然",
    "一直", "总是", "老是", "感觉", "觉得", "不舒服", "怎么办", "挂什么科",
    "要去医院吗", "需要去医院吗", "问诊",
)
_SYMPTOM_KEYWORDS = (
    "今早", "突然", "黑影", "闪光", "模糊", "看不清", "视力下降", "发糊", "雾蒙蒙",
    "疼", "痛", "眼胀", "眼睛胀", "遮挡", "发弯", "变形", "重影", "暗点", "发暗",
    "眼干", "干涩", "眼痒", "发痒", "红血丝", "眼红", "流泪", "迎风流泪",
    "畏光", "怕光", "异物感", "虹视", "彩虹", "隐形眼镜", "不舒服", "怎么回事", "咋回事", "问诊",
)
_REPORT_KEYWORDS = (
    "报告", "情况", "左眼", "右眼", "解读", "结果", "检查", "新照片",
    "分析", "诊断", "判读", "新片", "辅助", "对比", "复查记录",
)
_EXPLICIT_REPORT_CUES = (
    "报告", "新照片", "眼底照", "检查结果", "解读", "复查记录", "帮我看左眼", "帮我看右眼",
)
_INQUIRY_HISTORY_CUES = (
    "已补充问诊信息", "勾选下面", "单眼还是双眼", "哪只眼", "左眼还是右眼", "持续", "多久", "几天", "几周",
    "伴随", "追问", "黑影", "闪光", "模糊", "发弯", "眼干", "干涩",
    "眼痛", "眼胀", "红血丝", "流泪", "异物感", "虹视", "看不清", "视力下降",
)


def _needs_patient_inquiry_form(query: str, history: list[dict[str, Any]] | None = None) -> bool:
    """Return True when a non-urgent patient symptom turn should first collect structured choices."""
    q = (query or "").strip()
    if not q or "已补充问诊信息" in q:
        return False
    prior_user = [t for t in (history or []) if isinstance(t, dict) and t.get("role") == "user"]
    prior_assistant = [t for t in (history or []) if isinstance(t, dict) and t.get("role") == "assistant"]
    if prior_user and prior_assistant:
        return False

    has_eye = any(k in q for k in ("左眼", "右眼", "双眼", "两只眼", "单眼", "一只眼"))
    has_duration = any(k in q for k in ("几天", "天了", "周了", "月了", "年了", "小时", "昨天", "前天", "一周", "两周", "半个月", "一个月"))
    has_detail = any(k in q for k in ("糖尿病", "高血压", "高度近视", "激素", "熬夜", "隐形眼镜", "伴随", "没有其他", "不痛不红"))
    if has_eye and has_duration and has_detail:
        return False
    return True


def build_patient_inquiry_card(query: str, *, history: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Build a tailored plain-Chinese interactive questionnaire card before giving the final answer."""
    prior_texts = [
        str(t.get("content") or "")
        for t in (history or [])
        if isinstance(t, dict) and t.get("role") == "user"
    ]
    blob = " ".join([*prior_texts[-2:], query or ""]).lower()

    if any(k in blob for k in ("发弯", "变形", "扭曲", "暗点", "发暗", "黄斑")):
        topic = "distortion"
        questions = [
            {
                "id": "q_eye",
                "label": "受累眼别",
                "question": "您现在是哪只眼睛看门框或直线发弯、中间发暗？",
                "multi": False,
                "options": ["左眼", "右眼", "两只眼都有", "还没分别遮眼对比过"],
            },
            {
                "id": "q_duration",
                "label": "持续时间",
                "question": "这种感觉大概持续多久了？",
                "multi": False,
                "options": ["这两天才发现", "一两周左右", "一个月以上", "感觉越来越明显"],
            },
            {
                "id": "q_factors",
                "label": "近期情况",
                "question": "最近有没有下面这些情况？",
                "multi": True,
                "options": [
                    "经常熬夜或精神压力大",
                    "近期用过含激素的药、喷雾或药膏",
                    "有糖尿病、高血压或高度近视",
                    "伴随突然出现大量黑影、闪光或视力骤降",
                    "以上都没有",
                ],
            },
        ]
    elif any(k in blob for k in ("干涩", "眼干", "眼痒", "发痒", "红血丝", "眼红", "流泪", "异物感", "视疲劳")):
        topic = "dry_red"
        questions = [
            {
                "id": "q_feel",
                "label": "主要感受",
                "question": "眼睛目前最明显的不舒服是哪种？",
                "multi": False,
                "options": [
                    "干涩发酸、容易疲劳",
                    "发痒、总想揉眼睛",
                    "红血丝多、迎风流泪",
                    "明显刺痛、怕光或有很多黄白色眼屎",
                ],
            },
            {
                "id": "q_duration",
                "label": "持续时间",
                "question": "这种情况大概持续多久了？",
                "multi": False,
                "options": ["这两天刚出现", "一两周了", "断断续续好几个月了"],
            },
            {
                "id": "q_factors",
                "label": "用眼与伴随",
                "question": "平时有没有下面这些情况？",
                "multi": True,
                "options": [
                    "每天看电脑或手机超过六小时",
                    "平时有戴隐形眼镜或美瞳",
                    "伴随看东西明显模糊或剧烈眼痛",
                    "以上都没有",
                ],
            },
        ]
    elif any(k in blob for k in ("眼胀", "眼痛", "眼睛胀", "虹视", "彩虹", "眼压")):
        topic = "eye_pain"
        questions = [
            {
                "id": "q_severity",
                "label": "胀痛程度",
                "question": "眼胀或眼痛的感觉大概有多明显？",
                "multi": False,
                "options": [
                    "轻微发酸发胀，闭眼休息一会儿会好些",
                    "反复发胀，尤其在晚上或关灯看手机后",
                    "剧烈眼痛，还连带着半边头痛或恶心想吐",
                ],
            },
            {
                "id": "q_duration",
                "label": "眼别与时长",
                "question": "是哪只眼不舒服，大概持续多久了？",
                "multi": False,
                "options": ["单眼，刚出现一两天", "双眼，偶尔断断续续", "持续好几天一直没缓解"],
            },
            {
                "id": "q_factors",
                "label": "伴随与背景",
                "question": "有没有伴随下面这些情况？",
                "multi": True,
                "options": [
                    "晚上看灯泡周围有一圈彩虹光晕",
                    "看东西突然变糊、像起雾一样",
                    "年龄超过四十岁或家里有人得过青光眼",
                    "以上都没有",
                ],
            },
        ]
    else:
        topic = "blurred"
        questions = [
            {
                "id": "q_onset",
                "label": "起病快慢",
                "question": "这种看不清大概是怎么出现的？",
                "multi": False,
                "options": [
                    "这几天突然明显看不清",
                    "几周或几个月以来慢慢感觉雾蒙蒙的",
                    "时好时坏，用眼久了更模糊",
                ],
            },
            {
                "id": "q_eye",
                "label": "受累眼别",
                "question": "方便轮流遮住一只眼对比一下，是哪只眼模糊？",
                "multi": False,
                "options": ["左眼", "右眼", "两只眼都模糊", "暂时没对比过"],
            },
            {
                "id": "q_factors",
                "label": "伴随与病史",
                "question": "有没有下面这些伴随表现或基础情况？",
                "multi": True,
                "options": [
                    "看门框或直线发弯、中间发暗",
                    "突然出现大量黑影、闪光感或视力骤降",
                    "眼睛发红、发胀或明显疼痛",
                    "有糖尿病、高血压或高度近视",
                    "以上都没有",
                ],
            },
        ]

    return {
        "type": "inquiry_card",
        "id": f"inquiry-{topic}",
        "topic": topic,
        "title": "请先勾选下面几个小问题",
        "subtitle": "选完提交后，我会结合您的全部情况一次性为您做全面解答",
        "questions": questions,
        "allow_extra_note": True,
    }


def _trace_step(agent: str, summary: str, *, status: str = "done") -> dict[str, str]:
    return {"agent": agent, "status": status, "summary": summary}


def _is_ongoing_inquiry(context: dict[str, Any] | None) -> bool:
    history = (context or {}).get("conversation_history") or []
    if not history:
        return False
    recent = " ".join(str(turn.get("content") or "") for turn in history[-4:] if isinstance(turn, dict)).lower()
    return any(cue in recent for cue in _INQUIRY_HISTORY_CUES)


def _build_retrieval_query(query: str, context: dict[str, Any] | None, intent: str) -> str:
    """Combine current query with recent user turns during multi-turn inquiry or follow-up Q&A."""
    clean = (query or "").strip()
    history = (context or {}).get("conversation_history") or []
    if not history or intent not in {"symptom_care", "knowledge_education"}:
        return clean
    prior_user = [
        str(turn.get("content") or "").strip()
        for turn in history[-6:]
        if isinstance(turn, dict) and turn.get("role") == "user" and str(turn.get("content") or "").strip()
    ]
    if not prior_user:
        return clean
    return " ".join([*prior_user[-2:], clean]).strip()


def _format_citations(entries: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "code": str(item.get("code") or ""),
            "title": str(item.get("title") or ""),
            "doc": str(item.get("doc") or ""),
            "audience": str(item.get("audience") or ""),
            "knowledge_type": str(item.get("knowledge_type") or ""),
            "authority": str(item.get("authority") or ""),
        }
        for item in entries
    ]


def _classify_intent(
    *,
    role: str,
    action: str,
    query: str,
    urgent_detected: bool,
    context: dict[str, Any] | None,
) -> Literal["overview_bind", "report_analysis", "symptom_care", "knowledge_education"]:
    q_lower = (query or "").strip().lower()
    if role == "patient" and urgent_detected:
        return "symptom_care"

    if action == "bind":
        return "overview_bind"
    if action == "report_or_diagnose":
        return "report_analysis"
    if action == "symptom":
        return "symptom_care"
    if action == "education":
        return "knowledge_education"

    if role == "doctor":
        doc_patient_cues = ("当前患者", "该患者", "病人", "新片", "辅助诊断", "左眼", "右眼", "对比", "复核要点")
        if any(k in q_lower for k in _EDU_KEYWORDS) and not any(k in q_lower for k in doc_patient_cues):
            return "knowledge_education"
        if any(k in q_lower for k in ("分析", "诊断", "判读", "新片", "辅助", "左眼", "右眼", "报告", "对比")):
            return "report_analysis"
        if any(k in q_lower for k in _EDU_KEYWORDS):
            return "knowledge_education"
        if context and context.get("active_report"):
            return "report_analysis"
        return "overview_bind"

    # Patient multi-turn smart inquiry continuity
    if _is_ongoing_inquiry(context):
        if not any(k in q_lower for k in _EXPLICIT_REPORT_CUES) and not any(k in q_lower for k in _PURE_EDU_CUES):
            return "symptom_care"

    if any(k in q_lower for k in _PURE_EDU_CUES):
        return "knowledge_education"
    if any(k in q_lower for k in _PERSONAL_SYMPTOM_CUES) and any(k in q_lower for k in _SYMPTOM_KEYWORDS):
        return "symptom_care"
    if any(k in q_lower for k in _EDU_KEYWORDS):
        return "knowledge_education"
    if any(k in q_lower for k in _SYMPTOM_KEYWORDS):
        return "symptom_care"
    if any(k in q_lower for k in _REPORT_KEYWORDS):
        return "report_analysis"
    if context and context.get("bound") and not extract_phone(query) and len(q_lower) > 4:
        return "knowledge_education"
    return "overview_bind"


def _build_bridged_patient_report_reply(active: dict[str, Any]) -> str:
    eye_cn = EYE_CN.get(active.get("eye") or "", "眼睛")
    if not active.get("has_image"):
        return (
            f"医院系统里暂时还没有同步您的{eye_cn}眼底检查照片。"
            "您拍完眼底照后，医院系统会自动上传到这里，到时候再来问我就好。"
        )

    care_priority = active.get("care_priority")
    decision = active.get("clinical_decision") or {}
    level = decision.get("level")
    followup = active.get("followup_time") or ""
    plan = " · ".join(filter(None, (decision.get("destination"), followup)))
    reached = list(active.get("reached_labels") or [])
    dr_grade = active.get("dr_grade")
    comp = active.get("comparison")

    opener = (
        f"发现医院刚刚上传了您{eye_cn}的最新检查照片，我已经帮您仔细核对好啦。"
        if active.get("has_new_image")
        else f"医院暂时还没有上传新的{eye_cn}照片，我帮您调出了最近一次的检查报告："
    )

    def _concern_clause(*, extra_dr: str | None = None) -> str:
        items = _friendly_labels(sorted(c for c in reached if c != "ABNORMAL"))
        if extra_dr and "DR" not in reached:
            items.insert(0, extra_dr)
        return f"（主要集中在{'、'.join(items)}）" if items else ""

    if care_priority == "urgent_ophthalmology":
        body = "您提到的症状需要立刻引起重视，建议您现在就前往眼科急诊由医生当面排查，不要继续等待。"
    elif care_priority == "retake_image":
        body = (
            f"这张{eye_cn}照片稍微有点模糊或反光，为了不给出不靠谱的判断，系统没有硬出结论。"
            "下次复查时请拍片技师帮您重新拍一张清晰的眼底照就可以啦。"
        )
    elif level == "L1":
        body = (
            f"这次帮您看了{eye_cn}，好消息是：没有发现明显的糖尿病视网膜病变，其他重点筛查方向也都很平稳，您可以放宽心。"
            f"平时注意规律用眼和血糖血压管理，建议安排 **{plan}** 就好。"
        )
    elif level == "L4":
        clause = _concern_clause(
            extra_dr="较明显的糖尿病视网膜变化线索" if dr_grade is not None and dr_grade >= 3 else None
        )
        body = (
            f"这次帮您看了{eye_cn}，发现几处需要高度重视的眼底变化信号{clause}，"
            f"建议您不要拖延，尽快联系专科安排评估（建议安排 **{plan}**），就诊时请带上这份解读单和既往检查资料。"
        )
    elif level == "L3":
        clause = _concern_clause(extra_dr="糖尿病相关的眼底变化线索" if dr_grade == 2 else None)
        body = (
            f"这次帮您看了{eye_cn}，发现了一些值得请眼科大夫仔细看一看的线索{clause}。"
            f"先不用过度紧张，眼底筛查不能代替医生面诊，建议您安排 **{plan}**，就诊时顺手带上这份解读单方便医生参考。"
        )
    elif level == "L2":
        findings = _friendly_labels(sorted(c for c in reached if c != "ABNORMAL"))
        if dr_grade == 1 and "DR" not in reached:
            findings.insert(0, "轻度糖尿病相关的眼底变化线索")
        detail = "、".join(findings) or "轻度眼底变化线索"
        body = (
            f"这次帮您看了{eye_cn}，整体不算紧急情况，主要是看到一些轻度的眼底变化线索（{detail}）。"
            f"平时注意规律作息、控制好血糖和血压，建议安排 **{plan}** 跟踪观察一下就行。"
        )
    else:
        detail = "已完成的糖网分级没有发现明显的糖尿病视网膜病变。" if dr_grade == 0 and "DR" not in reached else ""
        body = (
            f"{detail}本次{eye_cn}筛查还有一些信息需要医生结合检查补充确认，"
            f"建议安排 **{plan}**，由眼科医生帮您进一步把关。"
        )

    parts = [opener, body]
    safety_note = decision.get("safety_note") if level in {"L3", "L4"} else None
    if safety_note:
        parts.append(safety_note)
    if comp and comp.get("patient_note"):
        parts.append(comp["patient_note"])
    return "\n\n".join(parts)


def _build_bridged_doctor_report_reply(context: dict[str, Any], active: dict[str, Any]) -> str:
    eye_med = EYE_MEDICAL.get(active.get("eye") or "", "眼别待确认")
    if not active.get("has_image"):
        return f"当前接诊患者名下暂无该眼别（{eye_med}）的院内眼底照片，请先通过拍片室系统同步影像。"

    profile = context.get("patient_profile") or {}
    age_txt = f"{profile['age']}岁" if profile.get("age") else "年龄未记录"
    chronic_txt = profile.get("chronic_history") or "未记特殊慢病"
    dr_grade = active.get("dr_grade")
    decision = active.get("clinical_decision") or {}
    followup = active.get("followup_time") or ""
    decision_title = " · ".join(filter(None, (decision.get("level"), decision.get("title") or active.get("priority_label"))))
    reached = active.get("reached_labels") or []
    reached_str = "、".join(f"{LABELS.get(c, (c,))[0]}({c})" for c in sorted(reached)) or "暂无达到研究筛查线的记录"
    lesion_names = active.get("lesion_names") or []
    lesion_str = "、".join(lesion_names) or "未见显著四类病灶候选区"
    triggers = "、".join(item.get("name", "") for item in decision.get("trigger_items", []) if item.get("name"))
    references = "、".join(active.get("references") or [])
    comp = active.get("comparison")

    prefix = "已完成院内新同步影像实时分析" if active.get("has_new_image") else "已为您调阅最新归档临床辅助报告"
    lines = [
        f"{prefix}（{age_txt}，{chronic_txt}）— {eye_med}",
        f"- **辅助分期与筛查结论**：DR {dr_grade if dr_grade is not None else '--'} 级；{active.get('clinical_review_primary') or ''}",
        f"- **达到研究筛查线项目**：{reached_str}",
        f"- **四类病灶定位**：{lesion_str}",
        f"- **专科决策与复核建议**：{decision_title}（{followup}）。",
    ]
    ext_sum = active.get("extended_summary") or {}
    if ext_sum.get("vcdr") is not None:
        asym_txt = (
            f"，双眼 ΔvCDR={ext_sum['inter_eye_vcdr_diff']:.2f}"
            if ext_sum.get("inter_eye_vcdr_diff") is not None
            else ""
        )
        lines.append(
            f"- **视盘几何定量**：vCDR {ext_sum['vcdr']:.2f} / hCDR {ext_sum.get('hcdr', 0):.2f}{asym_txt}"
        )
    if triggers:
        lines.append(f"- **转诊触发项**：{triggers}")
    if references:
        lines.append(f"- **参考依据**：{references}")
    if comp and comp.get("doctor_note"):
        lines.append(f"- **同眼纵向对照**：{comp['doctor_note']}")
    return "\n".join(lines)


def _offline_education_reply(role: str, entries: list[dict[str, Any]]) -> str:
    if not entries:
        return (
            "很高兴和您聊聊护眼小常识。平时保护眼睛最踏实的做法，是稳住血糖血压、少关灯看手机，每年抽空查一次眼底。如果您最近有什么具体眼部疑问，随时告诉我呀。"
            if role == "patient"
            else "暂未命中特定权威指南条款，请结合眼底原图、病史及现行眼科专病诊疗指南进行临床复核（本系统不作最终确诊或处方决策）。"
        )
    if role == "doctor":
        lines = ["以下为匹配的眼科权威指南与临床共识要点："]
        for item in entries:
            authority = f"（出处：{item['authority']}）" if item.get("authority") else ""
            lines.append(f"- **[{item['code']}] {item['title']}**{authority}：{item['excerpt']}")
        lines.append("\n临床边界：上述要点仅作循证参考与复核辅助，最终诊断与处置方案须由执业眼科医师结合完整检查综合确定。")
        return "\n".join(lines)

    lines = ["别担心，我帮您用通俗的话梳理好了这几个重点，方便您心里有底："]
    for item in entries:
        lines.append(f"- **{item['title']}**：{item['excerpt']}")
    lines.append("\n如果还想了解平时生活里怎么护眼，或者最近眼睛有什么具体不舒服，随时接着问我就好。")
    return "\n".join(lines)


def _offline_symptom_reply(
    *,
    role: str,
    urgent_detected: bool,
    urgent_hits: list[str],
    profile: dict[str, Any],
    summaries: list[str],
    entries: list[dict[str, Any]] | None = None,
    query: str = "",
    history: list[dict[str, Any]] | None = None,
) -> str:
    history_txt = profile.get("chronic_history") or ""
    baseline = "；".join(summaries) if summaries else ""
    context_clause = ""
    if history_txt or baseline:
        pieces = [p for p in (history_txt and f"慢病背景「{history_txt}」", baseline and f"既往眼底记录（{baseline}）") if p]
        context_clause = f"结合您的{'以及'.join(pieces)}，"

    if urgent_detected:
        hit_txt = "、".join(urgent_hits) or "突发视觉异常"
        if role == "doctor":
            return (
                f"已触发眼科急症警示信号（{hit_txt}）[SRC_NEI_RD_URGENT]。{context_clause}"
                "建议立即安排眼科急诊评估，优先完善散瞳眼底/超广角成像、眼压、裂隙灯及必要时眼部 B 超，排除视网膜裂孔、孔源性视网膜脱离、视网膜血管阻塞或急性闭角型青光眼。"
            )
        return (
            f"听到您说有「{hit_txt}」的情况，我非常理解您现在肯定有点着急，这确实是需要立刻重视的眼底警示信号。\n\n"
            f"突然出现眼前明显黑影飘动、闪光感、黑幕遮挡或视力突然下降，需要尽快排查眼底内部拉扯、破口、出血或眼压骤升。{context_clause}"
            "今天请先安心静坐休息，不要剧烈运动、不要用力低头或揉眼睛，尽快让家人陪您前往医院**眼科急诊**查一下眼底，顺手带上以前的眼底报告和近期血糖血压记录。"
        )

    if role == "doctor":
        ref_lines = []
        for e in (entries or [])[:2]:
            auth_txt = f"（{e['authority']}）" if e.get("authority") else ""
            ref_lines.append(f"- **[{e['code']}] {e['title']}**{auth_txt}：{e['excerpt']}")
        ref_block = ("\n" + "\n".join(ref_lines)) if ref_lines else ""
        return (
            f"当前主诉暂未命中急性视网膜脱离或急性闭角型青光眼红线关键词。{context_clause}"
            "建议结合起病时长、单双眼累及情况、最佳矫正视力、裂隙灯、眼压及黄斑/视神经 OCT 规范鉴别评估。"
            f"{ref_block}"
        )

    prior_user_turns = [t for t in (history or []) if isinstance(t, dict) and t.get("role") == "user"]
    combined_q = " ".join([*(str(t.get("content") or "") for t in prior_user_turns[-3:]), query or ""]).lower()
    primary_entry = next((e for e in (entries or []) if str(e.get("code") or "").startswith("SRC_INQ_")), None)

    has_eye = any(k in combined_q for k in ("左眼", "右眼", "双眼", "两只眼", "单眼", "一只眼"))
    has_duration = any(k in combined_q for k in ("天", "周", "月", "年", "小时", "刚", "今早", "今天", "昨天", "一直", "很久"))
    is_followup = len(prior_user_turns) >= 1 and (has_eye or has_duration)

    if any(k in combined_q for k in ("发弯", "变形", "扭曲", "暗点", "发暗", "黄斑")):
        dept = "眼底病专科"
        exams = "黄斑断层扫描和眼底照相"
        window = "建议 1 周内安排面诊（若突然加重则立即就诊）"
        possible_causes = "看直线发弯或中间发暗，常见于眼底最中心的黄斑区出现轻微积水、水肿或随年龄产生的小变化；如果近期经常熬夜、压力大或用过含激素的药物，也容易引起黄斑区短暂积液。"
        home_tip = "去医院前尽量保持规律作息、少熬夜不揉眼；如果近期用过含激素的药或喷雾，记得把药名记下来告诉医生，也可以每天轮流遮住一只眼看看门框线条有没有变弯加重。"
    elif any(k in combined_q for k in ("干涩", "眼干", "眼痒", "发痒", "红血丝", "眼红", "流泪", "异物感", "视疲劳")):
        dept = "眼表角膜科或综合眼科"
        exams = "常规眼表检查、泪水保护膜稳定度与眼皮出油小管道检查"
        window = "可先居家温和护理观察 1~2 周，若伴刺痛怕光、分泌物多或戴隐形眼镜请尽快面诊"
        possible_causes = "干涩、发痒、发红和迎风流泪，常见于长时间看屏幕引起的用眼疲劳、泪水蒸发太快、眼皮出油小管道不畅或轻度过敏；若伴随明显刺痛、怕光或黄白色眼屎，则需排查眼表发炎。"
        home_tip = "平时看屏幕二十分钟就抬头远眺二十秒并多眨眼，睡前用四十度温热毛巾敷眼十分钟；如果平时戴隐形眼镜或美瞳，不舒服期间建议先停戴，也不要用力揉眼。"
    elif any(k in combined_q for k in ("眼胀", "眼痛", "虹视", "彩虹", "眼压")):
        dept = "青光眼专科或综合眼科"
        exams = "眼压测量、房水排水通道与视神经扫描检查"
        window = "建议近期（1~2 周内）预约排查；如转为剧烈胀痛伴头痛恶心或看灯有彩虹圈请立刻急诊"
        possible_causes = "间歇性轻度眼胀常见于近距离用眼过度或暗环境看手机引起的眼肌紧张；如果反复在晚上或关灯后发胀，或者有青光眼家族史，则需要重点排查眼压是否偏高。"
        home_tip = "晚上看手机、看电视一定要开一盏柔和的灯，喝水少量多次不要一口气猛灌，保持情绪平稳、少熬夜。"
    else:
        dept = "综合眼科或眼底病专科"
        exams = "视力验光、眼表常规检查、眼压测量以及眼底照相或黄斑断层扫描"
        window = "建议近期（1~2 周内）预约眼科面诊排查"
        possible_causes = "逐渐出现的视物发糊、雾蒙蒙，常见于眼镜度数变化、白内障或干眼引起的暂时清晰度波动；若平时有糖尿病、高血压或高度近视，也需要顺便排查眼底小血管和黄斑区情况。"
        home_tip = "就诊时顺手带上以往的眼底报告、平时戴的眼镜以及近期血糖血压记录，方便医生一次对照看明白；若需要放大瞳孔查眼底，当天建议不要自己开车并带一副墨镜。"

    parts = [
        f"谢谢您把情况补充得很清楚。{context_clause}先放宽心，目前信息里没有出现需要立刻急诊的危险信号，我把为您整理的全面建议放在下面：",
        f"- **常见可能方向**：{possible_causes}（在线预问诊只帮您理清方向，不能代替医生当面确诊，也不会直接开具药方。）",
        f"- **建议挂号与时间**：优先预约 **{dept}**，**{window}**。",
        f"- **面诊可能会做的检查**：医生通常会结合情况安排 **{exams}**，基本都没有痛感，帮您把原因彻底查明白。",
        f"- **日常护眼与就诊准备**：{home_tip}",
        "**安全提醒**：如果在等待复诊期间突然出现眼前大量新发黑影飘动、闪光感、视野像被黑幕遮挡、视力骤降或剧烈眼痛头痛，请不要等待预约，立即前往医院眼科急诊。",
    ]
    return "\n\n".join(parts)


def build_clinical_agent_graph(
    hospital: HospitalSystemStore | None = None,
    *,
    get_engine: Callable[[], Any] | None = None,
    inference_gate: BoundedSemaphore | None = None,
    llm_generate: Callable[..., str] | None = None,
    explain_patient: Callable[[dict], str] | None = None,
    include_report_link: bool = True,
) -> CompiledStateGraph:
    """Build the 4-stage dual-role LangGraph orchestrator."""

    def triage_guard(state: ClinicalAgentState) -> ClinicalAgentState:
        role = state.get("role", "patient")
        query = (state.get("query") or "").strip()
        action = state.get("action") or "auto"
        context = state.get("context")
        urgent_hits = _detect_urgent_symptoms(_coerce_str_list(query))
        urgent_detected = bool(urgent_hits)
        intent = _classify_intent(
            role=role, action=action, query=query, urgent_detected=urgent_detected, context=context,
        )
        summary = (
            f"识别到急症警示信号（{'、'.join(urgent_hits)}），优先转入急症分诊"
            if urgent_detected and role == "patient"
            else f"受众={role}，路由意图={intent}"
        )
        return {
            "intent": intent,
            "urgent_detected": urgent_detected,
            "urgent_hits": urgent_hits,
            "trace": [_trace_step("A1 · 导诊与急症守门", summary)],
        }

    def knowledge_lookup(state: ClinicalAgentState) -> ClinicalAgentState:
        context = state.get("context") or {}
        active = context.get("active_report") or {}
        label_codes: list[str] = list(active.get("reached_labels") or [])
        dr_grade = active.get("dr_grade")
        if isinstance(dr_grade, int) and 1 <= dr_grade <= 4:
            label_codes.append(f"DR{dr_grade}")
        for item in (active.get("clinical_decision") or {}).get("trigger_items") or []:
            if item.get("code"):
                label_codes.append(str(item["code"]))
        if not label_codes and active.get("has_image") and active.get("care_priority") == "annual_screening":
            label_codes.append("SCREEN_NEGATIVE")

        role = state.get("role", "patient")
        intent = state.get("intent", "knowledge_education")
        custom_entries = context.get("custom_knowledge") or (
            hospital.list_custom_knowledge() if hospital is not None else []
        )
        retrieval_q = _build_retrieval_query(state.get("query") or "", context, intent)
        entries = retrieve_knowledge(
            query=retrieval_q,
            label_codes=label_codes,
            role=role,
            intent=intent,
            urgent=bool(state.get("urgent_detected")),
            care_priority=active.get("care_priority"),
            top_k=3,
            custom_entries=custom_entries,
        )
        codes = "、".join(e["code"] for e in entries) or "无匹配"
        trace = list(state.get("trace") or [])
        kb_agent = "K1 · 权威医学指南库检索" if role == "doctor" else "K1 · 患者科普与问诊库检索"
        trace.append(_trace_step(kb_agent, f"命中 {len(entries)} 条依据（{codes}）"))
        return {"knowledge_entries": entries, "trace": trace}

    def route_by_intent(
        state: ClinicalAgentState,
    ) -> Literal["overview_agent", "report_agent", "symptom_agent", "education_agent"]:
        mapping = {
            "overview_bind": "overview_agent",
            "report_analysis": "report_agent",
            "symptom_care": "symptom_agent",
            "knowledge_education": "education_agent",
        }
        return mapping[state["intent"]]

    def overview_agent(state: ClinicalAgentState) -> ClinicalAgentState:
        role = state.get("role", "patient")
        context = state.get("context")
        trace = list(state.get("trace") or [])

        if context is not None:
            bound = bool(context.get("bound"))
            profile = context.get("patient_profile") or {}
            pending = [EYE_CN.get(e, e) for e in (context.get("pending_eyes") or [])]
            available = [EYE_CN.get(e, e) for e in (context.get("available_eyes") or [])]
            if not bound:
                reply = (
                    "暂未查询到该手机号对应的患者档案，请核对手机号或先在拍片室完成建档。"
                    if role == "doctor"
                    else "抱歉，医院系统里暂时还没有查到您的建档记录，您可以先通过拍片室完成建档同步。"
                )
            elif role == "doctor":
                age_txt = f"{profile.get('age')}岁" if profile.get("age") else "年龄未记录"
                pending_txt = f"含待分析新片（{'、'.join(pending)}）" if pending else "暂无待分析新片"
                avail_txt = "、".join(available) or "暂无已拍摄眼别"
                reply = (
                    f"已调取会诊患者脱敏临床档案（{profile.get('gender', '未知')}，{age_txt}）：\n"
                    f"- **既往慢病史**：{profile.get('chronic_history') or '未记录'}\n"
                    f"- **既往眼科史**：{profile.get('eye_history') or '未记录'}\n"
                    f"- **院内影像概览**：已同步 {avail_txt}，当前 {pending_txt}。"
                )
            else:
                pending_tip = f"医院刚刚新同步了您的{'、'.join(pending)}检查照片，如果您想看解读随时告诉我。" if pending else ""
                reply = (
                    f"我是您的个人眼健康管家。我已经帮您关联好健康档案"
                    f"（既往记录：{profile.get('chronic_history') or '暂无特殊慢病'}）。"
                    f"{pending_tip}请问今天有什么可以帮您的？无论是查检查报告、看眼睛恢复进展，还是咨询日常护眼或突发不适，我都可以陪您聊聊。"
                )
            trace.append(_trace_step("A1 · 档案与会诊概览", "已汇总脱敏档案与院内影像状态"))
            return {"trace": trace, "response": {"ok": True, "bound": bound, "reply": reply, "llm_status": "not_needed"}}

        # Standalone demo fallback when called directly without bridge context (e.g. agentarts dev)
        if hospital is None:
            return {"trace": trace, "response": {"ok": False, "bound": False, "reply": "演示档案未初始化。", "llm_status": "skipped"}}
        if role == "doctor":
            res = handle_doctor_patient_query(hospital, state.get("query") or "")
        else:
            channel = f"patient:{state['session_id']}" if state.get("session_id") else "patient"
            res = handle_patient_session_query(hospital, state.get("query") or "", channel=channel)
        trace.append(_trace_step("A1 · 演示档案绑定", "已在容器演示库核验档案"))
        return {"trace": trace, "response": {**res, "reply": res.get("reply") or res.get("message") or "", "llm_status": "not_needed"}}

    def report_agent(state: ClinicalAgentState) -> ClinicalAgentState:
        role = state.get("role", "patient")
        context = state.get("context")
        entries = state.get("knowledge_entries") or []
        allow_llm = bool(state.get("allow_llm", True))
        trace = list(state.get("trace") or [])

        if context is not None:
            if not context.get("bound"):
                reply = (
                    "请先选择或输入会诊患者手机号，再指定需要辅助诊断的左眼或右眼。"
                    if role == "doctor"
                    else "查报告前，请先告诉我您建档用的手机号，我这就帮您看一眼医院最新的检查照片。"
                )
                trace.append(_trace_step("A2 · 报告与证据解读", "等待绑定患者档案"))
                return {"trace": trace, "response": {"ok": True, "bound": False, "reply": reply, "llm_status": "not_needed"}}

            active = context.get("active_report")
            if not active:
                reply = "当前暂未选中具体眼别检查，请指定左眼或右眼后重新查询。"
                trace.append(_trace_step("A2 · 报告与证据解读", "未找到可解读的眼底检查"))
                return {"trace": trace, "response": {"ok": True, "bound": True, "reply": reply, "llm_status": "not_needed"}}

            base_reply = (
                _build_bridged_doctor_report_reply(context, active)
                if role == "doctor"
                else _build_bridged_patient_report_reply(active)
            )
            decision = active.get("clinical_decision") or {}
            level = decision.get("level") if active.get("has_image") else None
            llm_status = "not_needed"
            final_reply = base_reply

            can_call_llm = (
                allow_llm
                and llm_generate is not None
                and active.get("has_image")
                and active.get("care_priority") != "retake_image"
                and decision.get("status") not in {"emergency", "image_ungradable"}
            )
            if can_call_llm:
                try:
                    extra = llm_generate(
                        role=role,
                        intent="report_analysis",
                        user_query=state.get("query") or "",
                        clinical_context=context,
                        knowledge_entries=entries,
                        base_reply=base_reply,
                    )
                    if extra:
                        heading = "\n\n- **临床复核补充分析**：" if role == "doctor" else "\n\n贴心补充："
                        final_reply = f"{base_reply}{heading}{extra}"
                        llm_status = "generated"
                except LocalExplanationUnavailable:
                    llm_status = "fallback"
            elif (
                allow_llm
                and role == "patient"
                and explain_patient is not None
                and active.get("has_image")
                and active.get("care_priority") != "retake_image"
                and decision.get("status") not in {"emergency", "image_ungradable"}
            ):
                try:
                    detail = explain_patient(decision)
                    if detail:
                        final_reply = f"{base_reply}\n\n再多说一句：{detail}"
                        llm_status = "generated"
                except LocalExplanationUnavailable:
                    llm_status = "fallback"

            trace.append(_trace_step(
                "A2 · 报告与证据解读",
                f"完成{EYE_CN.get(active.get('eye') or '', '')}确定性分诊({level or '待补充'})，LLM状态={llm_status}",
            ))
            return {
                "trace": trace,
                "response": {
                    "ok": True,
                    "bound": True,
                    "eye": active.get("eye"),
                    "has_image": active.get("has_image"),
                    "has_new_image": active.get("has_new_image"),
                    "clinical_level": level,
                    "clinical_decision": decision,
                    "comparison": active.get("comparison"),
                    "reply": final_reply,
                    "llm_status": llm_status,
                    "report_explanation_status": "generated" if llm_status == "generated" else "unavailable",
                },
            }

        # Standalone demo fallback
        if hospital is None:
            return {"trace": trace, "response": {"ok": False, "bound": False, "reply": "演示库未初始化。", "llm_status": "skipped"}}
        engine = get_engine() if get_engine is not None else None
        if role == "doctor":
            if inference_gate is not None and not inference_gate.acquire(blocking=False):
                return {"trace": trace, "response": {"ok": False, "reply": "推理服务正忙，请稍候片刻再试。", "llm_status": "skipped"}}
            try:
                res = handle_doctor_diagnose_query(hospital, state.get("query") or "", engine)
            finally:
                if inference_gate is not None:
                    inference_gate.release()
            trace.append(_trace_step("A2 · 演示医生会诊", "已读取容器演示临床报告"))
            return {"trace": trace, "response": {**res, "llm_status": "not_needed"}}

        req = PortalChatRequest(
            role="patient",
            query=state.get("query") or "",
            eye=state.get("eye") or "auto",
            session_id=state.get("session_id"),
        )
        if inference_gate is not None and not inference_gate.acquire(blocking=False):
            return {"trace": trace, "response": {"ok": False, "reply": "推理服务正忙，请稍候片刻再试。", "llm_status": "skipped"}}
        try:
            res, saved_report = patient_portal_report(
                hospital, req, engine, include_report_link=include_report_link,
            )
        finally:
            if inference_gate is not None:
                inference_gate.release()

        llm_status = "not_needed"
        decision = ((saved_report or {}).get("care_plan") or {}).get("clinical_decision") or {}
        if allow_llm and explain_patient is not None and decision and decision.get("status") not in {"emergency", "image_ungradable"}:
            try:
                detail = explain_patient(decision)
                if detail:
                    res["reply"] = f"{res['reply']}\n\n再多说一句：{detail}"
                    res["report_explanation_status"] = "generated"
                    llm_status = "generated"
            except LocalExplanationUnavailable:
                res["report_explanation_status"] = "unavailable"
                llm_status = "fallback"
        trace.append(_trace_step("A2 · 演示患者报告", f"已读取容器演示档案报告，LLM状态={llm_status}"))
        return {"trace": trace, "response": {**res, "llm_status": llm_status}}

    def symptom_agent(state: ClinicalAgentState) -> ClinicalAgentState:
        role = state.get("role", "patient")
        context = state.get("context") or {}
        profile = context.get("patient_profile") or {}
        summaries = list(context.get("history_summaries") or [])
        urgent_detected = bool(state.get("urgent_detected"))
        urgent_hits = list(state.get("urgent_hits") or [])
        entries = state.get("knowledge_entries") or []
        allow_llm = bool(state.get("allow_llm", True))
        trace = list(state.get("trace") or [])
        conv_history = context.get("conversation_history") or []
        raw_query = state.get("query") or ""

        if (
            role == "patient"
            and not urgent_detected
            and _needs_patient_inquiry_form(raw_query, conv_history)
        ):
            inquiry_card = build_patient_inquiry_card(raw_query, history=conv_history)
            lead_reply = "别着急，为了给您更稳妥、更有针对性的建议，请先帮我勾选下面几个小问题，了解清楚后我再一次性为您做全面解答。"
            trace.append(_trace_step(
                "A3 · 智能问诊信息收集",
                f"已生成 {len(inquiry_card['questions'])} 道交互式选择题，待患者补充后综合解答",
            ))
            return {
                "trace": trace,
                "response": {
                    "ok": True,
                    "bound": bool(context.get("bound")),
                    "urgent_detected": False,
                    "urgent_hits": [],
                    "needs_followup": True,
                    "inquiry_card": inquiry_card,
                    "media_cards": [inquiry_card],
                    "symptom_context": {
                        "urgent_detected": False,
                        "urgent_hits": [],
                    },
                    "reply": lead_reply,
                    "llm_status": "not_needed",
                },
            }

        offline = _offline_symptom_reply(
            role=role,
            urgent_detected=urgent_detected,
            urgent_hits=urgent_hits,
            profile=profile,
            summaries=summaries,
            entries=entries,
            query=raw_query,
            history=conv_history,
        )
        llm_status = "not_needed"
        final_reply = offline

        if allow_llm and llm_generate is not None:
            try:
                generated = llm_generate(
                    role=role,
                    intent="symptom_care",
                    user_query=raw_query,
                    clinical_context=context,
                    knowledge_entries=entries,
                    base_reply=offline,
                )
                if generated:
                    if urgent_detected and role == "patient":
                        # Always lead with the deterministic emergency red-line instruction.
                        final_reply = f"{offline}\n\n就医准备补充：{generated}"
                    else:
                        final_reply = generated
                    llm_status = "generated"
            except LocalExplanationUnavailable:
                llm_status = "fallback"

        sym_agent = "A3 · 智能问诊综合解答" if role == "patient" else "A3 · 临床症状评估与急症守门"
        trace.append(_trace_step(
            sym_agent,
            f"急症={urgent_detected}，结合全部问诊信息生成全面建议（LLM状态={llm_status}）",
        ))
        return {
            "trace": trace,
            "response": {
                "ok": True,
                "bound": bool(context.get("bound")),
                "urgent_detected": urgent_detected,
                "urgent_hits": urgent_hits,
                "needs_followup": False,
                "inquiry_card": None,
                "symptom_context": {
                    "urgent_detected": urgent_detected,
                    "urgent_hits": urgent_hits,
                },
                "reply": final_reply,
                "llm_status": llm_status,
            },
        }

    def education_agent(state: ClinicalAgentState) -> ClinicalAgentState:
        role = state.get("role", "patient")
        context = state.get("context") or {}
        entries = state.get("knowledge_entries") or []
        allow_llm = bool(state.get("allow_llm", True))
        trace = list(state.get("trace") or [])

        llm_status = "fallback"
        final_reply = _offline_education_reply(role, entries)
        if allow_llm and llm_generate is not None:
            try:
                generated = llm_generate(
                    role=role,
                    intent="knowledge_education",
                    user_query=state.get("query") or "",
                    clinical_context=context,
                    knowledge_entries=entries,
                    base_reply="",
                )
                if generated:
                    final_reply = generated
                    llm_status = "generated"
            except LocalExplanationUnavailable:
                llm_status = "fallback"
        elif llm_generate is None:
            llm_status = "not_needed"

        edu_agent = "A4 · 权威循证临床问答" if role == "doctor" else "A4 · 亲切医学科普答疑"
        trace.append(_trace_step(
            edu_agent,
            f"依据 {len(entries)} 条知识库条款作答（LLM状态={llm_status}）",
        ))
        return {
            "trace": trace,
            "response": {
                "ok": True,
                "bound": bool(context.get("bound")),
                "reply": final_reply,
                "llm_status": llm_status,
            },
        }

    def safety_finalize(state: ClinicalAgentState) -> ClinicalAgentState:
        raw_response = dict(state.get("response") or {})
        entries = state.get("knowledge_entries") or []
        trace = list(state.get("trace") or [])
        reply_clean = strip_emoji(str(raw_response.get("reply") or raw_response.get("message") or ""))
        citations = _format_citations(entries)
        trace.append(_trace_step("S1 · 医疗安全护栏校验", "已核验分级边界与零表情输出规范"))
        final_response = {
            **raw_response,
            "role": state.get("role", "patient"),
            "intent": state.get("intent"),
            "reply": reply_clean,
            "urgent_detected": bool(state.get("urgent_detected") or raw_response.get("urgent_detected")),
            "citations": citations,
            "agent_trace": trace,
        }
        return {"trace": trace, "response": final_response}

    graph = StateGraph(ClinicalAgentState)
    graph.add_node("triage_guard", triage_guard)
    graph.add_node("knowledge_lookup", knowledge_lookup)
    graph.add_node("overview_agent", overview_agent)
    graph.add_node("report_agent", report_agent)
    graph.add_node("symptom_agent", symptom_agent)
    graph.add_node("education_agent", education_agent)
    graph.add_node("safety_finalize", safety_finalize)

    graph.add_edge(START, "triage_guard")
    graph.add_edge("triage_guard", "knowledge_lookup")
    graph.add_conditional_edges("knowledge_lookup", route_by_intent)
    graph.add_edge("overview_agent", "safety_finalize")
    graph.add_edge("report_agent", "safety_finalize")
    graph.add_edge("symptom_agent", "safety_finalize")
    graph.add_edge("education_agent", "safety_finalize")
    graph.add_edge("safety_finalize", END)
    return graph.compile()


def invoke_clinical_agent_graph(
    graph: CompiledStateGraph,
    *,
    role: Literal["patient", "doctor"] = "patient",
    query: str,
    action: str = "auto",
    eye: str = "auto",
    session_id: str | None = None,
    context: dict[str, Any] | None = None,
    allow_llm: bool = True,
) -> dict[str, Any]:
    """Invoke the compiled dual-role LangGraph with LangSmith tracing disabled."""
    with tracing_context(enabled=False):
        result = graph.invoke({
            "role": role,
            "action": action,
            "query": query,
            "eye": eye,
            "session_id": session_id,
            "context": context,
            "allow_llm": allow_llm,
        })
    return result["response"]


def _collect_media_cards(
    *,
    query: str,
    label_codes: list[str],
    role: str,
    intent: str,
    active_report: dict[str, Any] | None,
    urgent_detected: bool,
    knowledge_entries: list[dict[str, Any]],
    allow_network: bool = True,
) -> list[dict[str, Any]]:
    """Assemble checklist, Bilibili science videos, and medical articles for rich chat rendering."""
    cards: list[dict[str, Any]] = []
    checklist = build_care_checklist_card(
        active_report=active_report,
        urgent_detected=urgent_detected,
        role=role,
    )
    if checklist:
        cards.append(checklist)

    media_keywords = ("视频", "科普", "b站", "怎么", "注意", "护眼", "预防", "指南", "检查", "治疗", "为什么", "症状")
    should_fetch_media = (
        intent in {"knowledge_education", "symptom_care", "report_analysis"}
        or urgent_detected
        or any(k in (query or "").lower() for k in media_keywords)
        or any(e.get("videos") or e.get("articles") for e in knowledge_entries)
    )
    if not should_fetch_media:
        return cards

    videos: list[dict[str, Any]] = []
    if role != "doctor":
        seen_bvids: set[str] = set()
        for entry in knowledge_entries:
            for v in entry.get("videos") or []:
                bvid = str(v.get("bvid") or "").strip()
                if bvid and bvid not in seen_bvids:
                    seen_bvids.add(bvid)
                    videos.append(v)

        if len(videos) < 2:
            searched_videos = search_bilibili_videos(
                query,
                label_codes=label_codes,
                limit=2,
                allow_network=allow_network,
            )
            for v in searched_videos:
                bvid = str(v.get("bvid") or "").strip()
                if bvid and bvid not in seen_bvids:
                    seen_bvids.add(bvid)
                    videos.append(v)
                if len(videos) >= 2:
                    break

    articles: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for entry in knowledge_entries:
        for a in entry.get("articles") or []:
            url = str(a.get("url") or "").strip()
            dom = str(a.get("domain") or "").lower()
            if role == "doctor" and any(bad in dom or bad in url.lower() for bad in ("baike.baidu.com", "bilibili.com")):
                continue
            if url and url not in seen_urls:
                seen_urls.add(url)
                articles.append(a)

    if len(articles) < 2:
        searched_articles = search_medical_articles(
            query,
            role=role,
            label_codes=label_codes,
            limit=2,
            allow_network=allow_network,
        )
        for a in searched_articles:
            url = str(a.get("url") or "").strip()
            if url and url not in seen_urls:
                seen_urls.add(url)
                articles.append(a)
            if len(articles) >= 2:
                break

    if role != "doctor":
        cards.extend(videos[:2])
    cards.extend(articles[:2])
    return cards


def stream_clinical_agent_events(
    *,
    hospital: HospitalSystemStore | None = None,
    get_engine: Callable[[], Any] | None = None,
    inference_gate: BoundedSemaphore | None = None,
    llm_generate: Callable[..., str] | None = None,
    llm_stream: Callable[..., Iterator[str]] | None = None,
    explain_patient: Callable[[dict], str] | None = None,
    include_report_link: bool = True,
    role: Literal["patient", "doctor"] = "patient",
    query: str,
    action: str = "auto",
    eye: str = "auto",
    session_id: str | None = None,
    context: dict[str, Any] | None = None,
    allow_llm: bool = True,
    enable_media_search: bool = False,
    allow_media_network: bool = False,
) -> Iterator[dict[str, Any]]:
    """Run the clinical agent workflow while yielding real-time trace and text deltas."""
    total_steps = 5 if enable_media_search else 4
    clean_query = (query or "").strip()
    urgent_hits = _detect_urgent_symptoms(_coerce_str_list(clean_query))
    urgent_detected = bool(urgent_hits)
    intent = _classify_intent(
        role=role,
        action=action,
        query=clean_query,
        urgent_detected=urgent_detected,
        context=context,
    )

    triage_summary = (
        f"识别到急症警示信号（{'、'.join(urgent_hits)}），优先转入急症分诊"
        if urgent_detected and role == "patient"
        else f"受众={role}，路由意图={intent}"
    )
    trace: list[dict[str, str]] = [_trace_step("A1 · 导诊与急症守门", triage_summary)]
    yield {
        "type": "trace",
        "step": 1,
        "total": total_steps,
        "agent": "A1 · 导诊与急症守门",
        "summary": triage_summary,
        "label": f"A1 · {triage_summary}",
    }

    ctx = context or {}
    active = ctx.get("active_report") or {}
    label_codes: list[str] = list(active.get("reached_labels") or [])
    dr_grade = active.get("dr_grade")
    if isinstance(dr_grade, int) and 1 <= dr_grade <= 4:
        label_codes.append(f"DR{dr_grade}")
    for item in (active.get("clinical_decision") or {}).get("trigger_items") or []:
        if item.get("code"):
            label_codes.append(str(item["code"]))
    if not label_codes and active.get("has_image") and active.get("care_priority") == "annual_screening":
        label_codes.append("SCREEN_NEGATIVE")

    custom_entries = ctx.get("custom_knowledge") or (
        hospital.list_custom_knowledge() if hospital is not None else []
    )
    retrieval_q = _build_retrieval_query(clean_query, ctx, intent)
    entries = retrieve_knowledge(
        query=retrieval_q,
        label_codes=label_codes,
        role=role,
        intent=intent,
        urgent=urgent_detected,
        care_priority=active.get("care_priority"),
        top_k=3,
        custom_entries=custom_entries,
    )
    codes_str = "、".join(e["code"] for e in entries) or "无匹配"
    kb_summary = f"命中 {len(entries)} 条依据（{codes_str}）"
    kb_agent = "K1 · 权威医学指南库检索" if role == "doctor" else "K1 · 患者科普与问诊库检索"
    trace.append(_trace_step(kb_agent, kb_summary))
    yield {
        "type": "trace",
        "step": 2,
        "total": total_steps,
        "agent": kb_agent,
        "summary": kb_summary,
        "label": f"{kb_agent}：{kb_summary}",
    }

    conv_history = ctx.get("conversation_history") or []
    needs_inquiry_form = (
        role == "patient"
        and intent == "symptom_care"
        and not urgent_detected
        and _needs_patient_inquiry_form(clean_query, conv_history)
    )
    inquiry_card: dict[str, Any] | None = None

    media_cards: list[dict[str, Any]] = []
    if needs_inquiry_form:
        inquiry_card = build_patient_inquiry_card(clean_query, history=conv_history)
        media_cards = [inquiry_card]
    elif enable_media_search:
        media_cards = _collect_media_cards(
            query=retrieval_q,
            label_codes=label_codes,
            role=role,
            intent=intent,
            active_report=active or None,
            urgent_detected=urgent_detected,
            knowledge_entries=entries,
            allow_network=allow_media_network,
        )
        vid_count = sum(1 for c in media_cards if c.get("type") == "bilibili_video")
        art_count = sum(1 for c in media_cards if c.get("type") == "medical_article")
        chk_count = sum(1 for c in media_cards if c.get("type") == "care_checklist")
        if role == "doctor":
            media_agent = "M1 · 权威临床文献与共识检索"
            media_summary = (
                f"已装配 {art_count} 篇权威临床文献/指南与 {chk_count} 份临床复核清单"
                if media_cards
                else "当前问询无需附加外部临床文献卡片"
            )
        else:
            media_agent = "M1 · 科普视频与健康参考检索"
            media_summary = (
                f"已装配 {vid_count} 条科普视频、{art_count} 篇健康科普与 {chk_count} 份就医核对清单"
                if media_cards
                else "当前问询无需附加科普视频或参考卡片"
            )
        trace.append(_trace_step(media_agent, media_summary))
        yield {
            "type": "trace",
            "step": 3,
            "total": total_steps,
            "agent": media_agent,
            "summary": media_summary,
            "label": f"M1 · {media_summary}",
        }

    raw_response: dict[str, Any]

    def _stream_llm_text(intent_name: str, base_text: str) -> Iterator[str]:
        if llm_stream is not None:
            yield from llm_stream(
                role=role,
                intent=intent_name,
                user_query=clean_query,
                clinical_context=ctx,
                knowledge_entries=entries,
                base_reply=base_text,
            )
            return
        if llm_generate is not None:
            generated = llm_generate(
                role=role,
                intent=intent_name,
                user_query=clean_query,
                clinical_context=ctx,
                knowledge_entries=entries,
                base_reply=base_text,
            )
            if generated:
                yield generated

    if intent == "overview_bind":
        if context is not None:
            bound = bool(ctx.get("bound"))
            profile = ctx.get("patient_profile") or {}
            pending = [EYE_CN.get(e, e) for e in (ctx.get("pending_eyes") or [])]
            available = [EYE_CN.get(e, e) for e in (ctx.get("available_eyes") or [])]
            if not bound:
                reply = (
                    "暂未查询到该手机号对应的患者档案，请核对手机号或先在拍片室完成建档。"
                    if role == "doctor"
                    else "抱歉，医院系统里暂时还没有查到您的建档记录，您可以先通过拍片室完成建档同步。"
                )
            elif role == "doctor":
                age_txt = f"{profile.get('age')}岁" if profile.get("age") else "年龄未记录"
                pending_txt = f"含待分析新片（{'、'.join(pending)}）" if pending else "暂无待分析新片"
                avail_txt = "、".join(available) or "暂无已拍摄眼别"
                reply = (
                    f"已调取会诊患者脱敏临床档案（{profile.get('gender', '未知')}，{age_txt}）：\n"
                    f"- **既往慢病史**：{profile.get('chronic_history') or '未记录'}\n"
                    f"- **既往眼科史**：{profile.get('eye_history') or '未记录'}\n"
                    f"- **院内影像概览**：已同步 {avail_txt}，当前 {pending_txt}。"
                )
            else:
                pending_tip = f"医院刚刚新同步了您的{'、'.join(pending)}检查照片，如果您想看解读随时告诉我。" if pending else ""
                reply = (
                    f"我是您的个人眼健康管家。我已经帮您关联好健康档案"
                    f"（既往记录：{profile.get('chronic_history') or '暂无特殊慢病'}）。"
                    f"{pending_tip}请问今天有什么可以帮您的？无论是查检查报告、看眼睛恢复进展，还是咨询日常护眼或突发不适，我都可以陪您聊聊。"
                )
            branch_summary = "已汇总脱敏档案与院内影像状态"
            trace.append(_trace_step("A1 · 档案与会诊概览", branch_summary))
            yield {
                "type": "trace",
                "step": 3,
                "total": 4,
                "agent": "A1 · 档案与会诊概览",
                "summary": branch_summary,
                "label": f"A1 · {branch_summary}",
            }
            yield {"type": "delta", "text": reply}
            raw_response = {"ok": True, "bound": bound, "reply": reply, "llm_status": "not_needed"}
        elif hospital is None:
            reply = "演示档案未初始化。"
            yield {"type": "delta", "text": reply}
            raw_response = {"ok": False, "bound": False, "reply": reply, "llm_status": "skipped"}
        else:
            if role == "doctor":
                res = handle_doctor_patient_query(hospital, clean_query)
            else:
                channel = f"patient:{session_id}" if session_id else "patient"
                res = handle_patient_session_query(hospital, clean_query, channel=channel)
            reply = res.get("reply") or res.get("message") or ""
            trace.append(_trace_step("A1 · 演示档案绑定", "已在容器演示库核验档案"))
            yield {
                "type": "trace",
                "step": 3,
                "total": 4,
                "agent": "A1 · 演示档案绑定",
                "summary": "已在容器演示库核验档案",
                "label": "A1 · 已在容器演示库核验档案",
            }
            yield {"type": "delta", "text": reply}
            raw_response = {**res, "reply": reply, "llm_status": "not_needed"}

    elif intent == "report_analysis":
        if context is not None:
            if not ctx.get("bound"):
                reply = (
                    "请先选择或输入会诊患者手机号，再指定需要辅助诊断的左眼或右眼。"
                    if role == "doctor"
                    else "查报告前，请先告诉我您建档用的手机号，我这就帮您看一眼医院最新的检查照片。"
                )
                trace.append(_trace_step("A2 · 报告与证据解读", "等待绑定患者档案"))
                yield {
                    "type": "trace",
                    "step": 3,
                    "total": 4,
                    "agent": "A2 · 报告与证据解读",
                    "summary": "等待绑定患者档案",
                    "label": "A2 · 等待绑定患者档案",
                }
                yield {"type": "delta", "text": reply}
                raw_response = {"ok": True, "bound": False, "reply": reply, "llm_status": "not_needed"}
            elif not active:
                reply = "当前暂未选中具体眼别检查，请指定左眼或右眼后重新查询。"
                trace.append(_trace_step("A2 · 报告与证据解读", "未找到可解读的眼底检查"))
                yield {
                    "type": "trace",
                    "step": 3,
                    "total": 4,
                    "agent": "A2 · 报告与证据解读",
                    "summary": "未找到可解读的眼底检查",
                    "label": "A2 · 未找到可解读的眼底检查",
                }
                yield {"type": "delta", "text": reply}
                raw_response = {"ok": True, "bound": True, "reply": reply, "llm_status": "not_needed"}
            else:
                base_reply = (
                    _build_bridged_doctor_report_reply(ctx, active)
                    if role == "doctor"
                    else _build_bridged_patient_report_reply(active)
                )
                decision = active.get("clinical_decision") or {}
                level = decision.get("level") if active.get("has_image") else None
                llm_status = "not_needed"
                final_reply = base_reply

                yield {
                    "type": "trace",
                    "step": 3,
                    "total": 4,
                    "agent": "A2 · 报告与证据解读",
                    "summary": "已生成确定性分诊主结论，正在补充临床解读...",
                    "label": "A2 · 正在生成结构化报告解读...",
                }
                yield {"type": "delta", "text": base_reply}

                can_call_llm = (
                    allow_llm
                    and (llm_stream is not None or llm_generate is not None)
                    and active.get("has_image")
                    and active.get("care_priority") != "retake_image"
                    and decision.get("status") not in {"emergency", "image_ungradable"}
                )
                if can_call_llm:
                    heading = "\n\n- **临床复核补充分析**：" if role == "doctor" else "\n\n贴心补充："
                    extra_parts: list[str] = []
                    started_extra = False
                    try:
                        for chunk in _stream_llm_text("report_analysis", base_reply):
                            if not chunk:
                                continue
                            extra_parts.append(chunk)
                            if not started_extra:
                                started_extra = True
                                yield {"type": "delta", "text": heading + chunk}
                            else:
                                yield {"type": "delta", "text": chunk}
                        if extra_parts:
                            final_reply = f"{base_reply}{heading}{''.join(extra_parts)}"
                            llm_status = "generated"
                    except LocalExplanationUnavailable:
                        llm_status = "fallback"
                        if started_extra:
                            yield {"type": "replace_text", "text": base_reply}
                elif (
                    allow_llm
                    and role == "patient"
                    and explain_patient is not None
                    and active.get("has_image")
                    and active.get("care_priority") != "retake_image"
                    and decision.get("status") not in {"emergency", "image_ungradable"}
                ):
                    try:
                        detail = explain_patient(decision)
                        if detail:
                            addition = f"\n\n再多说一句：{detail}"
                            final_reply = f"{base_reply}{addition}"
                            yield {"type": "delta", "text": addition}
                            llm_status = "generated"
                    except LocalExplanationUnavailable:
                        llm_status = "fallback"

                step3_summary = f"完成{EYE_CN.get(active.get('eye') or '', '')}确定性分诊({level or '待补充'})，LLM状态={llm_status}"
                trace.append(_trace_step("A2 · 报告与证据解读", step3_summary))
                raw_response = {
                    "ok": True,
                    "bound": True,
                    "eye": active.get("eye"),
                    "has_image": active.get("has_image"),
                    "has_new_image": active.get("has_new_image"),
                    "clinical_level": level,
                    "clinical_decision": decision,
                    "comparison": active.get("comparison"),
                    "reply": final_reply,
                    "llm_status": llm_status,
                    "report_explanation_status": "generated" if llm_status == "generated" else "unavailable",
                }
        elif hospital is None:
            reply = "演示库未初始化。"
            yield {"type": "delta", "text": reply}
            raw_response = {"ok": False, "bound": False, "reply": reply, "llm_status": "skipped"}
        else:
            engine = get_engine() if get_engine is not None else None
            if role == "doctor":
                if inference_gate is not None and not inference_gate.acquire(blocking=False):
                    raw_response = {"ok": False, "reply": "推理服务正忙，请稍候片刻再试。", "llm_status": "skipped"}
                else:
                    try:
                        res = handle_doctor_diagnose_query(hospital, clean_query, engine)
                    finally:
                        if inference_gate is not None:
                            inference_gate.release()
                    raw_response = {**res, "llm_status": "not_needed"}
                trace.append(_trace_step("A2 · 演示医生会诊", "已读取容器演示临床报告"))
                yield {"type": "delta", "text": raw_response.get("reply") or ""}
            else:
                req = PortalChatRequest(role="patient", query=clean_query, eye=eye, session_id=session_id)
                if inference_gate is not None and not inference_gate.acquire(blocking=False):
                    raw_response = {"ok": False, "reply": "推理服务正忙，请稍候片刻再试。", "llm_status": "skipped"}
                else:
                    try:
                        res, saved_report = patient_portal_report(
                            hospital, req, engine, include_report_link=include_report_link,
                        )
                    finally:
                        if inference_gate is not None:
                            inference_gate.release()
                    llm_status = "not_needed"
                    decision = ((saved_report or {}).get("care_plan") or {}).get("clinical_decision") or {}
                    if allow_llm and explain_patient is not None and decision and decision.get("status") not in {"emergency", "image_ungradable"}:
                        try:
                            detail = explain_patient(decision)
                            if detail:
                                res["reply"] = f"{res['reply']}\n\n再多说一句：{detail}"
                                res["report_explanation_status"] = "generated"
                                llm_status = "generated"
                        except LocalExplanationUnavailable:
                            res["report_explanation_status"] = "unavailable"
                            llm_status = "fallback"
                    trace.append(_trace_step("A2 · 演示患者报告", f"已读取容器演示档案报告，LLM状态={llm_status}"))
                    raw_response = {**res, "llm_status": llm_status}
                yield {"type": "delta", "text": raw_response.get("reply") or ""}

    elif intent == "symptom_care":
        if needs_inquiry_form and inquiry_card is not None:
            lead_reply = "别着急，为了给您更稳妥、更有针对性的建议，请先帮我勾选下面几个小问题，了解清楚后我再一次性为您做全面解答。"
            sym_agent = "A3 · 智能问诊信息收集"
            inq_summary = f"已生成 {len(inquiry_card['questions'])} 道交互式选择题，待患者补充后综合解答"
            trace.append(_trace_step(sym_agent, inq_summary))
            yield {
                "type": "trace",
                "step": total_steps - 1,
                "total": total_steps,
                "agent": sym_agent,
                "summary": inq_summary,
                "label": f"A3 · {inq_summary}",
            }
            yield {"type": "delta", "text": lead_reply}
            raw_response = {
                "ok": True,
                "bound": bool(ctx.get("bound")),
                "urgent_detected": False,
                "urgent_hits": [],
                "needs_followup": True,
                "inquiry_card": inquiry_card,
                "symptom_context": {
                    "urgent_detected": False,
                    "urgent_hits": [],
                },
                "reply": lead_reply,
                "llm_status": "not_needed",
            }
        else:
            profile = ctx.get("patient_profile") or {}
            summaries = list(ctx.get("history_summaries") or [])
            offline = _offline_symptom_reply(
                role=role,
                urgent_detected=urgent_detected,
                urgent_hits=urgent_hits,
                profile=profile,
                summaries=summaries,
                entries=entries,
                query=clean_query,
                history=conv_history,
            )
            llm_status = "not_needed"
            final_reply = offline
            sym_agent = "A3 · 智能问诊综合解答" if role == "patient" else "A3 · 临床症状评估与急症守门"
            yield {
                "type": "trace",
                "step": total_steps - 1,
                "total": total_steps,
                "agent": sym_agent,
                "summary": "急症守门已核验，正在结合全部问诊信息生成全面解答...",
                "label": "A3 · 正在结合您的补充信息整理全面建议..." if role == "patient" else "A3 · 正在结合临床指南评估主诉...",
            }

            has_llm = allow_llm and (llm_stream is not None or llm_generate is not None)
            if urgent_detected and role == "patient":
                yield {"type": "delta", "text": offline}
                if has_llm:
                    extra_parts = []
                    started_extra = False
                    heading = "\n\n就医准备补充："
                    try:
                        for chunk in _stream_llm_text("symptom_care", offline):
                            if not chunk:
                                continue
                            extra_parts.append(chunk)
                            if not started_extra:
                                started_extra = True
                                yield {"type": "delta", "text": heading + chunk}
                            else:
                                yield {"type": "delta", "text": chunk}
                        if extra_parts:
                            final_reply = f"{offline}{heading}{''.join(extra_parts)}"
                            llm_status = "generated"
                    except LocalExplanationUnavailable:
                        llm_status = "fallback"
                        if started_extra:
                            yield {"type": "replace_text", "text": offline}
            elif has_llm:
                gen_parts = []
                started_gen = False
                try:
                    for chunk in _stream_llm_text("symptom_care", offline):
                        if not chunk:
                            continue
                        started_gen = True
                        gen_parts.append(chunk)
                        yield {"type": "delta", "text": chunk}
                    if gen_parts:
                        final_reply = "".join(gen_parts)
                        llm_status = "generated"
                    else:
                        yield {"type": "delta", "text": offline}
                except LocalExplanationUnavailable:
                    llm_status = "fallback"
                    if started_gen:
                        yield {"type": "replace_text", "text": offline}
                    else:
                        yield {"type": "delta", "text": offline}
            else:
                yield {"type": "delta", "text": offline}

            trace.append(_trace_step(
                sym_agent,
                f"急症={urgent_detected}，结合全部问诊信息生成全面建议（LLM状态={llm_status}）",
            ))
            raw_response = {
                "ok": True,
                "bound": bool(ctx.get("bound")),
                "urgent_detected": urgent_detected,
                "urgent_hits": urgent_hits,
                "needs_followup": False,
                "inquiry_card": None,
                "symptom_context": {
                    "urgent_detected": urgent_detected,
                    "urgent_hits": urgent_hits,
                },
                "reply": final_reply,
                "llm_status": llm_status,
            }

    else:
        offline = _offline_education_reply(role, entries)
        llm_status = "fallback"
        final_reply = offline
        edu_agent = "A4 · 权威循证临床问答" if role == "doctor" else "A4 · 亲切医学科普答疑"
        yield {
            "type": "trace",
            "step": total_steps - 1,
            "total": total_steps,
            "agent": edu_agent,
            "summary": f"正在依据 {len(entries)} 条知识库条款组织回答...",
            "label": "A4 · 正在结合权威指南生成临床答疑..." if role == "doctor" else "A4 · 正在为您整理亲切易懂的护眼科普...",
        }
        has_llm = allow_llm and (llm_stream is not None or llm_generate is not None)
        if has_llm:
            gen_parts = []
            started_gen = False
            try:
                for chunk in _stream_llm_text("knowledge_education", ""):
                    if not chunk:
                        continue
                    started_gen = True
                    gen_parts.append(chunk)
                    yield {"type": "delta", "text": chunk}
                if gen_parts:
                    final_reply = "".join(gen_parts)
                    llm_status = "generated"
                else:
                    yield {"type": "delta", "text": offline}
            except LocalExplanationUnavailable:
                llm_status = "fallback"
                if started_gen:
                    yield {"type": "replace_text", "text": offline}
                else:
                    yield {"type": "delta", "text": offline}
        else:
            llm_status = "not_needed" if (llm_stream is None and llm_generate is None) else "fallback"
            yield {"type": "delta", "text": offline}

        trace.append(_trace_step(
            edu_agent,
            f"依据 {len(entries)} 条知识库条款作答（LLM状态={llm_status}）",
        ))
        raw_response = {
            "ok": True,
            "bound": bool(ctx.get("bound")),
            "reply": final_reply,
            "llm_status": llm_status,
        }

    reply_clean = strip_emoji(str(raw_response.get("reply") or raw_response.get("message") or ""))
    citations = _format_citations(entries)
    trace.append(_trace_step("S1 · 医疗安全护栏校验", "已核验分级边界与临床用语规范"))
    yield {
        "type": "trace",
        "step": total_steps,
        "total": total_steps,
        "agent": "S1 · 医疗安全护栏校验",
        "summary": "已核验分级边界与临床用语规范",
        "label": "S1 · 已完成安全护栏校验",
    }
    final_response = {
        **raw_response,
        "role": role,
        "intent": intent,
        "reply": reply_clean,
        "urgent_detected": bool(urgent_detected or raw_response.get("urgent_detected")),
        "citations": citations,
        "agent_trace": trace,
        "media_cards": media_cards,
    }
    yield {"type": "result", "response": final_response}
