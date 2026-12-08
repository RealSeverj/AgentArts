"""Dual-audience ophthalmology knowledge retriever with strict patient/doctor isolation."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge_base"
_SECTION_RE = re.compile(r"^##\s+\[(SRC_[A-Z0-9_]+)\]\s*(.+)$")
_META_RE = re.compile(r"^>\s*(适用端|知识类型|权威出处)\s*[：:]\s*(.+)$")
_PATIENT_SUBHEAD_RE = re.compile(r"^###\s*(?:患者暖心提醒|患者通俗说明|患者版)")
_DOCTOR_SUBHEAD_RE = re.compile(r"^###\s*(?:医生权威依据|临床权威依据|医生版)")

_LABEL_TO_CODES: dict[str, tuple[tuple[str, int], ...]] = {
    "DR": (
        ("SRC_DR_GUIDELINE_2024", 9),
        ("SRC_DOC_DR_DME_GUIDELINE", 9),
        ("SRC_POP_DR_DAILY", 9),
        ("SRC_EDU_CHRONIC_CARE", 6),
    ),
    "DR1": (
        ("SRC_DR_GUIDELINE_2024", 9),
        ("SRC_DOC_DR_DME_GUIDELINE", 8),
        ("SRC_POP_DR_DAILY", 9),
        ("SRC_EDU_CHRONIC_CARE", 6),
    ),
    "DR2": (
        ("SRC_DR_GUIDELINE_2024", 9),
        ("SRC_DOC_DR_DME_GUIDELINE", 9),
        ("SRC_POP_DR_DAILY", 9),
        ("SRC_EDU_CHRONIC_CARE", 6),
    ),
    "DR3": (
        ("SRC_DR_GUIDELINE_2024", 10),
        ("SRC_DOC_DR_DME_GUIDELINE", 10),
        ("SRC_POP_DR_DAILY", 9),
        ("SRC_EDU_CHRONIC_CARE", 6),
    ),
    "DR4": (
        ("SRC_DR_GUIDELINE_2024", 10),
        ("SRC_DOC_DR_DME_GUIDELINE", 10),
        ("SRC_POP_DR_DAILY", 9),
        ("SRC_NEI_RD_URGENT", 5),
    ),
    "DR_SEVERE_REVIEW": (
        ("SRC_DR_GUIDELINE_2024", 10),
        ("SRC_DOC_DR_DME_GUIDELINE", 10),
        ("SRC_POP_DR_DAILY", 8),
    ),
    "RVO": (
        ("SRC_RVO_ODE_CONSENSUS", 10),
        ("SRC_DOC_RVO_HYPERTENSIVE_GUIDELINE", 9),
        ("SRC_POP_HYPERTENSION_EYE", 8),
        ("SRC_INQ_BLURRED_VISION", 6),
    ),
    "ODE": (
        ("SRC_RVO_ODE_CONSENSUS", 10),
        ("SRC_DICT_DISC", 9),
        ("SRC_NEI_RD_URGENT", 7),
        ("SRC_INQ_BLURRED_VISION", 5),
    ),
    "GLAUCOMA": (
        ("SRC_GLAUCOMA_SCREEN_2024", 10),
        ("SRC_DOC_GLAUCOMA_GUIDELINE", 10),
        ("SRC_DICT_ODC_GLAUCOMA", 8),
        ("SRC_POP_GLAUCOMA", 10),
        ("SRC_INQ_EYE_PAIN_PRESSURE", 7),
    ),
    "OPTIC_DISC_CUPPING": (
        ("SRC_DICT_ODC_GLAUCOMA", 10),
        ("SRC_DOC_GLAUCOMA_GUIDELINE", 9),
        ("SRC_GLAUCOMA_SCREEN_2024", 8),
        ("SRC_POP_GLAUCOMA", 9),
        ("SRC_EDU_CHECKUP_BENIGN", 7),
    ),
    "DN": (
        ("SRC_DICT_DN_AMD", 10),
        ("SRC_DOC_AMD_MACULA_GUIDELINE", 8),
        ("SRC_POP_CHECKUP_CALM", 9),
        ("SRC_EDU_CHECKUP_BENIGN", 8),
        ("SRC_POP_MACULA_AMD", 6),
    ),
    "AMD": (
        ("SRC_DOC_AMD_MACULA_GUIDELINE", 10),
        ("SRC_DICT_DN_AMD", 9),
        ("SRC_POP_MACULA_AMD", 10),
        ("SRC_INQ_DISTORTION", 8),
        ("SRC_POP_CHECKUP_CALM", 5),
    ),
    "CSR": (
        ("SRC_DICT_MACULA", 10),
        ("SRC_DOC_AMD_MACULA_GUIDELINE", 7),
        ("SRC_INQ_DISTORTION", 9),
        ("SRC_POP_MACULA_AMD", 8),
    ),
    "LS": (
        ("SRC_DICT_LS", 10),
        ("SRC_DOC_DR_DME_GUIDELINE", 5),
        ("SRC_EDU_CHECKUP_BENIGN", 9),
        ("SRC_POP_DR_DAILY", 7),
    ),
    "ODP": (
        ("SRC_DICT_DISC", 10),
        ("SRC_DOC_GLAUCOMA_GUIDELINE", 6),
        ("SRC_POP_GLAUCOMA", 7),
        ("SRC_INQ_BLURRED_VISION", 6),
    ),
    "TSLN": (
        ("SRC_DICT_MYOPIA", 9),
        ("SRC_DOC_HIGH_MYOPIA_GUIDELINE", 8),
        ("SRC_POP_CHECKUP_CALM", 10),
        ("SRC_EDU_CHECKUP_BENIGN", 9),
        ("SRC_POP_HIGH_MYOPIA", 7),
    ),
    "MYOPIC_FUNDUS": (
        ("SRC_DOC_HIGH_MYOPIA_GUIDELINE", 10),
        ("SRC_DICT_MYOPIA", 9),
        ("SRC_POP_HIGH_MYOPIA", 10),
        ("SRC_POP_CHECKUP_CALM", 7),
        ("SRC_EDU_CHECKUP_BENIGN", 6),
    ),
    "SCREEN_NEGATIVE": (
        ("SRC_SCREEN_SCOPE", 9),
        ("SRC_EDU_CHRONIC_CARE", 6),
    ),
    "ABNORMAL": (
        ("SRC_DICT_OVERVIEW", 7),
        ("SRC_SCREEN_SCOPE", 6),
        ("SRC_EDU_NO_IMAGE_TRIAGE", 5),
    ),
}

_KEYWORD_WEIGHTS: tuple[tuple[tuple[str, ...], tuple[tuple[str, int], ...]], ...] = (
    (
        ("青光眼", "眼压", "房水", "视野", "视神经", "房角", "poag", "pacg", "isnt", "ntg", "rnfl"),
        (
            ("SRC_POP_GLAUCOMA", 10),
            ("SRC_INQ_EYE_PAIN_PRESSURE", 7),
            ("SRC_DOC_GLAUCOMA_GUIDELINE", 10),
            ("SRC_GLAUCOMA_SCREEN_2024", 9),
            ("SRC_DICT_ODC_GLAUCOMA", 8),
        ),
    ),
    (
        ("眼胀", "眼痛", "虹视", "彩虹", "头痛恶心", "眼压高", "眼睛胀"),
        (
            ("SRC_INQ_EYE_PAIN_PRESSURE", 11),
            ("SRC_NEI_RD_URGENT", 8),
            ("SRC_POP_GLAUCOMA", 7),
            ("SRC_DOC_GLAUCOMA_GUIDELINE", 9),
        ),
    ),
    (
        ("糖网", "糖尿病", "血糖", "微血管", "糖化", "hba1c", "4-2-1", "dme", "npdr", "pdr", "irma", "微动脉瘤", "渗出", "抗vegf"),
        (
            ("SRC_DOC_DR_DME_GUIDELINE", 10),
            ("SRC_DR_GUIDELINE_2024", 10),
            ("SRC_POP_DR_DAILY", 10),
            ("SRC_EDU_CHRONIC_CARE", 8),
        ),
    ),
    (
        ("高血压", "血压", "慢病", "keith", "动脉硬化", "交叉压迫"),
        (
            ("SRC_POP_HYPERTENSION_EYE", 10),
            ("SRC_EDU_CHRONIC_CARE", 8),
            ("SRC_DOC_RVO_HYPERTENSIVE_GUIDELINE", 10),
            ("SRC_RVO_ODE_CONSENSUS", 6),
        ),
    ),
    (
        ("豹纹", "tsln"),
        (
            ("SRC_POP_CHECKUP_CALM", 10),
            ("SRC_EDU_CHECKUP_BENIGN", 9),
            ("SRC_POP_HIGH_MYOPIA", 6),
            ("SRC_DICT_MYOPIA", 9),
            ("SRC_DOC_HIGH_MYOPIA_GUIDELINE", 8),
        ),
    ),
    (
        ("玻璃膜疣", "drusen", "dn", "beckman"),
        (
            ("SRC_DICT_DN_AMD", 10),
            ("SRC_DOC_AMD_MACULA_GUIDELINE", 9),
            ("SRC_POP_CHECKUP_CALM", 10),
            ("SRC_EDU_CHECKUP_BENIGN", 8),
            ("SRC_POP_MACULA_AMD", 6),
        ),
    ),
    (
        ("黄斑", "amd", "pcv", "变形", "发弯", "扭曲", "暗点", "阿姆斯勒", "方格表", "amsler"),
        (
            ("SRC_DOC_AMD_MACULA_GUIDELINE", 10),
            ("SRC_DICT_DN_AMD", 8),
            ("SRC_DICT_MACULA", 7),
            ("SRC_POP_MACULA_AMD", 10),
            ("SRC_INQ_DISTORTION", 10),
        ),
    ),
    (
        ("中浆", "csr", "csc", "积液", "激素"),
        (
            ("SRC_DICT_MACULA", 11),
            ("SRC_DOC_AMD_MACULA_GUIDELINE", 7),
            ("SRC_INQ_DISTORTION", 9),
            ("SRC_POP_MACULA_AMD", 8),
        ),
    ),
    (
        ("飞蚊", "黑影", "闪光", "幕帘", "黑幕", "遮挡", "骤降", "急诊", "脱离", "裂孔"),
        (
            ("SRC_NEI_RD_URGENT", 11),
            ("SRC_INQ_FLOATERS_FLASH", 10),
            ("SRC_POP_FLOATERS", 10),
            ("SRC_EDU_NO_IMAGE_TRIAGE", 5),
        ),
    ),
    (
        ("模糊", "看不清", "视力下降", "发糊", "雾蒙蒙", "重影", "视物不清"),
        (
            ("SRC_INQ_BLURRED_VISION", 11),
            ("SRC_POP_CATARACT", 6),
            ("SRC_DOC_CATARACT_MEDIA_GUIDELINE", 7),
            ("SRC_DOC_DR_DME_GUIDELINE", 5),
        ),
    ),
    (
        ("干眼", "眼干", "干涩", "眼痒", "发痒", "红血丝", "眼红", "视疲劳", "迎风流泪", "异物感", "睑板腺", "osdi", "热敷", "人工泪液", "隐形眼镜", "fbut", "mgd"),
        (
            ("SRC_POP_DRY_EYE", 11),
            ("SRC_INQ_DRY_RED_FATIGUE", 11),
            ("SRC_DOC_DRY_EYE_ANTERIOR_GUIDELINE", 11),
        ),
    ),
    (
        ("白内障", "晶状体", "浑浊", "混浊", "屈光介质", "locs", "眼药水治白内障", "换晶体"),
        (
            ("SRC_POP_CATARACT", 11),
            ("SRC_DOC_CATARACT_MEDIA_GUIDELINE", 11),
            ("SRC_INQ_BLURRED_VISION", 6),
        ),
    ),
    (
        ("视盘", "水肿", "苍白", "凹陷", "杯盘", "odc", "ode", "odp", "vcdr", "drance"),
        (
            ("SRC_DICT_DISC", 9),
            ("SRC_DICT_ODC_GLAUCOMA", 9),
            ("SRC_DOC_GLAUCOMA_GUIDELINE", 8),
            ("SRC_RVO_ODE_CONSENSUS", 8),
            ("SRC_EDU_CHECKUP_BENIGN", 7),
            ("SRC_POP_GLAUCOMA", 7),
        ),
    ),
    (
        ("激光", "光凝", "瘢痕", "prp", "ls"),
        (
            ("SRC_DICT_LS", 11),
            ("SRC_EDU_CHECKUP_BENIGN", 8),
            ("SRC_POP_DR_DAILY", 7),
            ("SRC_DOC_DR_DME_GUIDELINE", 5),
        ),
    ),
    (
        ("高度近视", "病理性近视", "近视", "度数", "屈光", "meta-pm", "眼轴", "葡萄肿", "mcnv"),
        (
            ("SRC_DOC_HIGH_MYOPIA_GUIDELINE", 11),
            ("SRC_DICT_MYOPIA", 9),
            ("SRC_POP_HIGH_MYOPIA", 11),
            ("SRC_POP_CHECKUP_CALM", 7),
        ),
    ),
    (
        ("静脉阻塞", "rvo", "brvo", "crvo", "血栓", "缺血型"),
        (
            ("SRC_DOC_RVO_HYPERTENSIVE_GUIDELINE", 11),
            ("SRC_RVO_ODE_CONSENSUS", 10),
            ("SRC_POP_HYPERTENSION_EYE", 8),
            ("SRC_INQ_BLURRED_VISION", 6),
        ),
    ),
    (
        ("散瞳", "oct", "查眼底", "检查前", "能不能开车"),
        (
            ("SRC_POP_DILATION_PREP", 11),
            ("SRC_EDU_CAREGIVER_GUIDE", 7),
            ("SRC_SCREEN_SCOPE", 6),
            ("SRC_DOC_DR_DME_GUIDELINE", 5),
        ),
    ),
    (
        ("陪诊", "家属", "老人", "父母", "带什么", "准备"),
        (
            ("SRC_EDU_CAREGIVER_GUIDE", 10),
            ("SRC_POP_DILATION_PREP", 7),
            ("SRC_SCREEN_SCOPE", 6),
        ),
    ),
    (
        ("体检", "缩写", "名词", "正常", "没查出", "报告写着"),
        (
            ("SRC_EDU_CHECKUP_BENIGN", 8),
            ("SRC_POP_CHECKUP_CALM", 8),
            ("SRC_SCREEN_SCOPE", 7),
            ("SRC_DICT_OVERVIEW", 7),
            ("SRC_EDU_NO_IMAGE_TRIAGE", 6),
        ),
    ),
    (
        ("重拍", "反光", "质控", "reject", "usable"),
        (("SRC_QC_RETAKE", 11),),
    ),
    (
        ("复查", "多久", "随访", "分期", "转诊"),
        (
            ("SRC_DR_GUIDELINE_2024", 7),
            ("SRC_DOC_DR_DME_GUIDELINE", 7),
            ("SRC_SCREEN_SCOPE", 6),
            ("SRC_EDU_CHRONIC_CARE", 6),
        ),
    ),
    (
        ("护眼", "饮食", "墨镜", "预防", "日常注意", "怎么办", "不舒服"),
        (
            ("SRC_EDU_CHRONIC_CARE", 6),
            ("SRC_EDU_NO_IMAGE_TRIAGE", 5),
        ),
    ),
)


def _default_audience(code: str, doc: str) -> str:
    if code in {"SRC_NEI_RD_URGENT", "SRC_QC_RETAKE", "SRC_SCREEN_SCOPE", "SRC_EDU_AUDIENCE_MODES"}:
        return "both"
    if code.startswith(("SRC_POP_", "SRC_INQ_", "SRC_EDU_")) or "患者" in doc:
        return "patient"
    return "doctor"


def _default_knowledge_type(code: str, audience: str) -> str:
    if code == "SRC_NEI_RD_URGENT":
        return "急诊红线"
    if code in {"SRC_QC_RETAKE", "SRC_SCREEN_SCOPE", "SRC_EDU_AUDIENCE_MODES"}:
        return "安全边界"
    if code.startswith("SRC_INQ_") or code == "SRC_EDU_NO_IMAGE_TRIAGE":
        return "智能问诊"
    if code.startswith(("SRC_POP_", "SRC_EDU_")) or audience == "patient":
        return "医学科普"
    if code.startswith("SRC_DICT_"):
        return "体征鉴别"
    if "CONSENSUS" in code:
        return "专家共识"
    return "权威指南"


def _parse_section_body(
    lines: list[str],
    *,
    code: str,
    doc: str,
) -> tuple[str, str, str, str, str, str]:
    """Extract metadata and dual-role sub-sections from a markdown section."""
    audience = ""
    knowledge_type = ""
    authority = ""

    general_lines: list[str] = []
    patient_lines: list[str] = []
    doctor_lines: list[str] = []
    bucket = "general"

    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped == "---":
            continue
        meta_m = _META_RE.match(stripped)
        if meta_m:
            key, val = meta_m.group(1), meta_m.group(2).strip()
            if key == "适用端":
                v = val.lower()
                if v in {"patient", "doctor", "both"}:
                    audience = v
            elif key == "知识类型":
                knowledge_type = val
            elif key == "权威出处":
                authority = val
            continue
        if _PATIENT_SUBHEAD_RE.match(stripped):
            bucket = "patient"
            continue
        if _DOCTOR_SUBHEAD_RE.match(stripped):
            bucket = "doctor"
            continue

        if bucket == "patient":
            patient_lines.append(stripped)
        elif bucket == "doctor":
            doctor_lines.append(stripped)
        else:
            general_lines.append(stripped)

    audience = audience or _default_audience(code, doc)
    knowledge_type = knowledge_type or _default_knowledge_type(code, audience)

    general_text = "\n".join(general_lines).strip()
    patient_sub = "\n".join(patient_lines).strip()
    doctor_sub = "\n".join(doctor_lines).strip()

    if patient_sub or doctor_sub:
        prefix = f"{general_text}\n" if general_text else ""
        patient_content = f"{prefix}{patient_sub or doctor_sub}".strip()
        clinical_content = f"{prefix}{doctor_sub or patient_sub}".strip()
        combined = "\n".join(part for part in (general_text, patient_sub, doctor_sub) if part).strip()
    else:
        patient_content = general_text
        clinical_content = general_text
        combined = general_text

    return audience, knowledge_type, authority, patient_content, clinical_content, combined


@lru_cache(maxsize=1)
def load_knowledge_entries() -> tuple[dict[str, str], ...]:
    """Load and parse all structured [SRC_*] sections from knowledge_base/0*.md."""
    if not KNOWLEDGE_DIR.is_dir():
        return ()
    entries: list[dict[str, str]] = []
    for md_path in sorted(KNOWLEDGE_DIR.glob("0*.md")):
        current_code: str | None = None
        current_title = ""
        lines: list[str] = []

        def _flush() -> None:
            if not current_code:
                return
            audience, ktype, authority, p_text, c_text, full_text = _parse_section_body(
                lines, code=current_code, doc=md_path.name
            )
            entries.append(
                {
                    "code": current_code,
                    "title": current_title.strip(),
                    "doc": md_path.name,
                    "audience": audience,
                    "knowledge_type": ktype,
                    "authority": authority,
                    "patient_content": p_text,
                    "clinical_content": c_text,
                    "content": full_text,
                }
            )

        for raw in md_path.read_text(encoding="utf-8").splitlines():
            match = _SECTION_RE.match(raw.strip())
            if match:
                _flush()
                current_code = match.group(1)
                current_title = match.group(2)
                lines = []
            elif current_code is not None:
                lines.append(raw)
        _flush()
    return tuple(entries)


def _clean_excerpt(text: str, limit: int = 680) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def infer_entry_category(code: str, doc: str, title: str, content: str) -> str:
    """Classify a knowledge item into unified ophthalmology categories."""
    blob = f"{code} {doc} {title} {content[:180]}".lower()
    if any(k in blob for k in ("急症", "urgent", "red_line", "静脉阻塞", "rvo", "脱离", "红线", "rd_urgent")):
        return "urgent"
    if any(k in blob for k in ("青光眼", "glaucoma", "glc", "杯盘比", "眼压", "视神经", "虹视")):
        return "glaucoma"
    if any(k in blob for k in ("黄斑", "amd", "dme", "amsler", "中心凹", "水肿", "macula", "csr", "distortion", "发弯")):
        return "macula"
    if any(k in blob for k in ("糖网", "糖尿病", "dr_", "dr1", "dr2", "dr3", "dr4", "微动脉瘤", "渗出", "增殖", "激光瘢痕", "dict_ls")):
        return "dr"
    if any(k in blob for k in ("白内障", "cataract", "晶状体", "屈光介质")):
        return "cataract"
    if any(k in blob for k in ("高度近视", "近视", "myo", "豹纹", "飞蚊", "floaters")):
        return "myopia"
    if any(k in blob for k in ("干眼", "眼干", "osdi", "眼表", "泪", "角膜", "睑板腺", "红血丝", "dry_eye", "dry_red", "anterior")):
        return "anterior"
    return "general"


def _normalize_custom_entry(raw: dict) -> dict:
    patient_text = str(raw.get("patient_content") or "").strip()
    clinical_text = str(raw.get("clinical_content") or "").strip()
    keywords = [str(k).strip() for k in (raw.get("keywords") or []) if str(k).strip()]
    code = str(raw.get("code") or "").strip()
    title = str(raw.get("title") or "").strip()
    category = str(raw.get("category") or "").strip().lower() or infer_entry_category(
        code, "Agent 临床智库", title, f"{patient_text} {clinical_text}"
    )
    meta = dict(raw.get("source_meta") or {})
    authority = str(meta.get("authority") or "Agent 自主采集 · 医患双视角编撰").strip()
    return {
        "code": code,
        "title": title,
        "doc": "Agent 临床智库 · 自主整理",
        "audience": "both",
        "knowledge_type": str(meta.get("knowledge_type") or "临床与科普"),
        "authority": authority,
        "category": category,
        "keywords": keywords,
        "patient_content": patient_text or clinical_text,
        "clinical_content": clinical_text or patient_text,
        "content": f"{patient_text}\n{clinical_text}\n{' '.join(keywords)}".strip(),
        "videos": list(raw.get("videos") or []),
        "articles": list(raw.get("articles") or []),
        "source_meta": meta,
        "updated_utc": str(raw.get("updated_utc") or ""),
        "is_custom": True,
    }


def list_all_knowledge_items(
    custom_entries: list[dict] | None = None,
    *,
    category: str = "all",
    query: str = "",
    role: str = "all",
    knowledge_type: str = "all",
) -> list[dict]:
    """Return unified built-in markdown items and SQLite Agent-curated knowledge items."""
    unified: list[dict] = []
    seen_codes: set[str] = set()

    for raw in custom_entries or ():
        norm = _normalize_custom_entry(raw)
        if not norm["code"] or norm["code"] in seen_codes:
            continue
        seen_codes.add(norm["code"])
        unified.append(norm)

    for item in load_knowledge_entries():
        code = item["code"]
        if code in seen_codes:
            continue
        seen_codes.add(code)
        cat = infer_entry_category(code, item["doc"], item["title"], item["content"])
        unified.append(
            {
                "code": code,
                "title": item["title"],
                "doc": item["doc"],
                "audience": item["audience"],
                "knowledge_type": item["knowledge_type"],
                "authority": item["authority"],
                "category": cat,
                "keywords": [],
                "patient_content": item["patient_content"],
                "clinical_content": item["clinical_content"],
                "content": item["content"],
                "videos": [],
                "articles": [],
                "source_meta": {"origin": "builtin_markdown", "audience": item["audience"]},
                "updated_utc": "",
                "is_custom": False,
            }
        )

    target_cat = (category or "all").strip().lower()
    target_q = (query or "").strip().lower()
    target_role = (role or "all").strip().lower()
    target_ktype = (knowledge_type or "all").strip().lower()

    filtered: list[dict] = []
    for item in unified:
        if target_role in {"patient", "doctor"} and not item["is_custom"]:
            if item["audience"] not in {target_role, "both"}:
                continue
        if target_cat != "all" and item["category"] != target_cat:
            continue
        if target_ktype != "all" and item["knowledge_type"].lower() != target_ktype:
            continue
        if target_q:
            haystack = (
                f"{item['code']} {item['title']} {item['doc']} {item['knowledge_type']} {item['authority']} "
                f"{item['patient_content']} {item['clinical_content']} {' '.join(item['keywords'])}"
            ).lower()
            if target_q not in haystack:
                continue
        filtered.append(item)
    return filtered


def _is_entry_allowed_for_role(entry: dict, role: str) -> bool:
    if entry.get("is_custom"):
        return True
    audience = str(entry.get("audience") or "both").lower()
    if role == "doctor":
        return audience in {"doctor", "both"}
    return audience in {"patient", "both"}


def retrieve_knowledge(
    *,
    query: str = "",
    label_codes: list[str] | None = None,
    role: str = "patient",
    intent: str = "education",
    urgent: bool = False,
    care_priority: str | None = None,
    top_k: int = 3,
    custom_entries: list[dict] | None = None,
) -> list[dict]:
    """Return top-k role-isolated knowledge base sections with [SRC_*] codes."""
    role_norm = "doctor" if str(role or "").strip().lower() == "doctor" else "patient"
    builtin_entries = load_knowledge_entries()
    entries: list[dict] = [
        dict(e, is_custom=False)
        for e in builtin_entries
        if _is_entry_allowed_for_role(e, role_norm)
    ]
    seen_codes = {e["code"] for e in entries}
    for raw in custom_entries or ():
        norm = _normalize_custom_entry(raw)
        if norm["code"] and norm["code"] not in seen_codes:
            seen_codes.add(norm["code"])
            entries.append(norm)
    if not entries:
        return []

    scores: dict[str, int] = {entry["code"]: 0 for entry in entries}

    if urgent:
        if "SRC_NEI_RD_URGENT" in scores:
            scores["SRC_NEI_RD_URGENT"] += 15
        if role_norm == "patient":
            if "SRC_INQ_FLOATERS_FLASH" in scores:
                scores["SRC_INQ_FLOATERS_FLASH"] += 8
            if "SRC_POP_FLOATERS" in scores:
                scores["SRC_POP_FLOATERS"] += 7

    if care_priority == "retake_image" and "SRC_QC_RETAKE" in scores:
        scores["SRC_QC_RETAKE"] += 13

    for raw_code in label_codes or ():
        norm = str(raw_code).strip().upper()
        for target_code, weight in _LABEL_TO_CODES.get(norm, ()):
            if target_code in scores:
                scores[target_code] += weight

    q_lower = (query or "").lower()
    for keywords, targets in _KEYWORD_WEIGHTS:
        if any(kw in q_lower for kw in keywords):
            for target_code, weight in targets:
                if target_code in scores:
                    scores[target_code] += weight

    # Exact [SRC_*] code mentions & lexical matching across all eligible entries
    norm_label_lowers = [str(c).strip().lower() for c in (label_codes or ()) if str(c).strip()]
    for entry in entries:
        code = entry["code"]
        if code.lower() in q_lower:
            scores[code] += 18
        if entry.get("is_custom"):
            title_l = entry["title"].lower()
            if title_l and (
                title_l in q_lower
                or any(tok in q_lower for tok in re.findall(r"[\w\u4e00-\u9fff]{2,}", title_l))
            ):
                scores[code] += 9
            for kw in entry.get("keywords") or ():
                kw_l = kw.lower()
                if kw_l and kw_l in q_lower:
                    scores[code] += 10
                elif kw_l and any(kw_l in lc or lc in kw_l for lc in norm_label_lowers):
                    scores[code] += 7
        elif q_lower:
            title_tokens = [
                tok
                for tok in re.findall(r"[\u4e00-\u9fff]{2,}|[a-z0-9]{2,}", entry["title"].lower())
                if tok not in {"怎么", "什么", "为什么", "平时", "注意", "智能", "问诊", "指引", "指南", "共识", "临床", "评估", "常见"}
            ]
            hits = sum(1 for tok in title_tokens if tok in q_lower)
            if hits:
                scores[code] += min(6, hits * 3)

    # Role & intent alignment boosts (within already role-isolated pool)
    if role_norm == "patient":
        for entry in entries:
            code = entry["code"]
            if scores[code] <= 0:
                continue
            if intent == "symptom_care":
                if code.startswith("SRC_INQ_"):
                    scores[code] += 5
            else:
                if code.startswith(("SRC_POP_", "SRC_EDU_")):
                    scores[code] += 3
    else:
        for entry in entries:
            code = entry["code"]
            if scores[code] <= 0:
                continue
            if code.startswith("SRC_DOC_"):
                scores[code] += 3
            elif code.startswith("SRC_DICT_") or code in {
                "SRC_DR_GUIDELINE_2024",
                "SRC_RVO_ODE_CONSENSUS",
                "SRC_GLAUCOMA_SCREEN_2024",
            }:
                scores[code] += 2

    if max(scores.values(), default=0) == 0:
        if role_norm == "patient":
            defaults = (
                ("SRC_INQ_BLURRED_VISION", "SRC_EDU_NO_IMAGE_TRIAGE", "SRC_NEI_RD_URGENT")
                if intent == "symptom_care"
                else ("SRC_EDU_CHRONIC_CARE", "SRC_EDU_CHECKUP_BENIGN", "SRC_SCREEN_SCOPE")
            )
        else:
            defaults = ("SRC_DICT_OVERVIEW", "SRC_DOC_DR_DME_GUIDELINE", "SRC_SCREEN_SCOPE")
        for idx, code in enumerate(defaults):
            if code in scores:
                scores[code] += max(1, 5 - idx)

    if (
        intent == "report_analysis"
        and role_norm == "doctor"
        and "SRC_DICT_OVERVIEW" in scores
        and scores["SRC_DICT_OVERVIEW"] == 0
    ):
        scores["SRC_DICT_OVERVIEW"] += 2

    ranked = sorted(entries, key=lambda item: (-scores[item["code"]], item["code"]))
    selected = [item for item in ranked if scores[item["code"]] > 0][: max(1, top_k)]
    out: list[dict] = []
    for item in selected:
        body_text = item["clinical_content"] if role_norm == "doctor" else item["patient_content"]
        out.append(
            {
                "code": item["code"],
                "title": item["title"],
                "doc": item["doc"],
                "audience": item.get("audience") or "both",
                "knowledge_type": item.get("knowledge_type") or "",
                "authority": item.get("authority") or "",
                "excerpt": _clean_excerpt(body_text),
                "videos": [] if role_norm == "doctor" else list(item.get("videos") or []),
                "articles": list(item.get("articles") or []),
            }
        )
    return out
