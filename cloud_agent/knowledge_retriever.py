"""Lightweight local retriever over the structured ophthalmology knowledge base."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge_base"
_SECTION_RE = re.compile(r"^##\s+\[(SRC_[A-Z0-9_]+)\]\s*(.+)$")

_LABEL_TO_CODES: dict[str, tuple[tuple[str, int], ...]] = {
    "DR": (("SRC_DR_GUIDELINE_2024", 8), ("SRC_POP_DR_DAILY", 6)),
    "DR1": (("SRC_DR_GUIDELINE_2024", 8), ("SRC_POP_DR_DAILY", 6)),
    "DR2": (("SRC_DR_GUIDELINE_2024", 8), ("SRC_POP_DR_DAILY", 6)),
    "DR3": (("SRC_DR_GUIDELINE_2024", 9), ("SRC_POP_DR_DAILY", 6)),
    "DR4": (("SRC_DR_GUIDELINE_2024", 9), ("SRC_POP_DR_DAILY", 6)),
    "DR_SEVERE_REVIEW": (("SRC_DR_GUIDELINE_2024", 9), ("SRC_POP_DR_DAILY", 5)),
    "RVO": (("SRC_RVO_ODE_CONSENSUS", 9), ("SRC_DICT_OVERVIEW", 3)),
    "ODE": (("SRC_RVO_ODE_CONSENSUS", 9), ("SRC_DICT_DISC", 8)),
    "GLAUCOMA": (("SRC_GLAUCOMA_SCREEN_2024", 9), ("SRC_DICT_ODC_GLAUCOMA", 8), ("SRC_POP_GLAUCOMA", 6)),
    "OPTIC_DISC_CUPPING": (("SRC_DICT_ODC_GLAUCOMA", 9), ("SRC_GLAUCOMA_SCREEN_2024", 7), ("SRC_POP_GLAUCOMA", 6)),
    "DN": (("SRC_DICT_DN_AMD", 9), ("SRC_POP_CHECKUP_CALM", 7), ("SRC_EDU_CHECKUP_BENIGN", 5)),
    "AMD": (("SRC_DICT_DN_AMD", 9), ("SRC_POP_CHECKUP_CALM", 5)),
    "CSR": (("SRC_DICT_MACULA", 9),),
    "LS": (("SRC_DICT_LS", 9), ("SRC_EDU_CHECKUP_BENIGN", 5)),
    "ODP": (("SRC_DICT_DISC", 9),),
    "TSLN": (("SRC_DICT_MYOPIA", 8), ("SRC_POP_CHECKUP_CALM", 8), ("SRC_EDU_CHECKUP_BENIGN", 7)),
    "MYOPIC_FUNDUS": (("SRC_DICT_MYOPIA", 9), ("SRC_POP_CHECKUP_CALM", 6), ("SRC_EDU_CHECKUP_BENIGN", 5)),
    "SCREEN_NEGATIVE": (("SRC_SCREEN_SCOPE", 9),),
    "ABNORMAL": (("SRC_DICT_OVERVIEW", 6), ("SRC_SCREEN_SCOPE", 5)),
}

_KEYWORD_WEIGHTS: tuple[tuple[tuple[str, ...], tuple[tuple[str, int], ...]], ...] = (
    (("青光眼", "眼压", "房水", "视野", "视神经"), (("SRC_POP_GLAUCOMA", 8), ("SRC_GLAUCOMA_SCREEN_2024", 7), ("SRC_DICT_ODC_GLAUCOMA", 7))),
    (("糖网", "糖尿病", "血糖", "微血管", "糖化"), (("SRC_DR_GUIDELINE_2024", 8), ("SRC_POP_DR_DAILY", 8), ("SRC_EDU_CHRONIC_CARE", 6))),
    (("高血压", "血压", "慢病", "控制"), (("SRC_EDU_CHRONIC_CARE", 7), ("SRC_RVO_ODE_CONSENSUS", 4))),
    (("豹纹", "tsln"), (("SRC_POP_CHECKUP_CALM", 9), ("SRC_EDU_CHECKUP_BENIGN", 8), ("SRC_DICT_MYOPIA", 7))),
    (("玻璃膜疣", "drusen", "dn"), (("SRC_DICT_DN_AMD", 9), ("SRC_POP_CHECKUP_CALM", 8), ("SRC_EDU_CHECKUP_BENIGN", 6))),
    (("黄斑", "amd", "变形", "发弯", "阿姆斯勒"), (("SRC_DICT_DN_AMD", 7), ("SRC_DICT_MACULA", 6))),
    (("中浆", "csr", "积液"), (("SRC_DICT_MACULA", 9),)),
    (("飞蚊", "黑影", "闪光", "幕帘", "遮挡", "骤降", "眼痛", "急诊"), (("SRC_NEI_RD_URGENT", 10), ("SRC_POP_FLOATERS", 9), ("SRC_EDU_NO_IMAGE_TRIAGE", 5))),
    (("视盘", "水肿", "苍白", "凹陷", "杯盘", "odc", "ode", "odp"), (("SRC_DICT_DISC", 8), ("SRC_DICT_ODC_GLAUCOMA", 7), ("SRC_RVO_ODE_CONSENSUS", 6))),
    (("激光", "光凝", "瘢痕", "ls"), (("SRC_DICT_LS", 9), ("SRC_EDU_CHECKUP_BENIGN", 6))),
    (("近视", "度数", "屈光"), (("SRC_DICT_MYOPIA", 8), ("SRC_POP_CHECKUP_CALM", 6))),
    (("静脉阻塞", "rvo", "血栓"), (("SRC_RVO_ODE_CONSENSUS", 9),)),
    (("陪诊", "家属", "老人", "带什么", "准备"), (("SRC_EDU_CAREGIVER_GUIDE", 9), ("SRC_SCREEN_SCOPE", 5))),
    (("体检", "缩写", "名词", "正常", "没查出"), (("SRC_EDU_CHECKUP_BENIGN", 7), ("SRC_POP_CHECKUP_CALM", 7), ("SRC_SCREEN_SCOPE", 6), ("SRC_DICT_OVERVIEW", 5))),
    (("重拍", "模糊", "反光", "质控", "reject", "usable"), (("SRC_QC_RETAKE", 10),)),
    (("复查", "多久", "随访", "分期"), (("SRC_DR_GUIDELINE_2024", 6), ("SRC_SCREEN_SCOPE", 5))),
    (("白内障", "护眼", "饮食", "墨镜"), (("SRC_EDU_CHRONIC_CARE", 6), ("SRC_EDU_NO_IMAGE_TRIAGE", 5))),
)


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
            body = "\n".join(line.strip() for line in lines if line.strip() and line.strip() != "---")
            entries.append({
                "code": current_code,
                "title": current_title.strip(),
                "doc": md_path.name,
                "content": body,
            })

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


def _clean_excerpt(text: str, limit: int = 460) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def infer_entry_category(code: str, doc: str, title: str, content: str) -> str:
    """Classify a knowledge item into unified ophthalmology categories."""
    blob = f"{code} {doc} {title} {content[:160]}".lower()
    if any(k in blob for k in ("急症", "urgent", "red_line", "阻塞", "脱离", "红线", "rd_urgent")):
        return "urgent"
    if any(k in blob for k in ("青光眼", "glaucoma", "glc", "杯盘比", "眼压", "视神经")):
        return "glaucoma"
    if any(k in blob for k in ("黄斑", "amd", "dme", "amsler", "中心凹", "水肿", "macula", "csr")):
        return "macula"
    if any(k in blob for k in ("糖网", "糖尿病", "dr_", "dr1", "dr2", "dr3", "dr4", "微动脉瘤", "渗出", "增殖")):
        return "dr"
    if any(k in blob for k in ("近视", "myo", "豹纹", "飞蚊", "floaters")):
        return "myopia"
    if any(k in blob for k in ("干眼", "osdi", "眼表", "泪", "角膜", "anterior")):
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
    return {
        "code": code,
        "title": title,
        "doc": "Agent 临床智库 · 自主整理",
        "category": category,
        "keywords": keywords,
        "patient_content": patient_text or clinical_text,
        "clinical_content": clinical_text or patient_text,
        "content": f"{patient_text}\n{clinical_text}\n{' '.join(keywords)}".strip(),
        "videos": list(raw.get("videos") or []),
        "articles": list(raw.get("articles") or []),
        "source_meta": dict(raw.get("source_meta") or {}),
        "updated_utc": str(raw.get("updated_utc") or ""),
        "is_custom": True,
    }


def list_all_knowledge_items(
    custom_entries: list[dict] | None = None,
    *,
    category: str = "all",
    query: str = "",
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
                "category": cat,
                "keywords": [],
                "patient_content": item["content"],
                "clinical_content": item["content"],
                "content": item["content"],
                "videos": [],
                "articles": [],
                "source_meta": {"origin": "builtin_markdown"},
                "updated_utc": "",
                "is_custom": False,
            }
        )

    target_cat = (category or "all").strip().lower()
    target_q = (query or "").strip().lower()
    filtered: list[dict] = []
    for item in unified:
        if target_cat != "all" and item["category"] != target_cat:
            continue
        if target_q:
            haystack = (
                f"{item['code']} {item['title']} {item['doc']} "
                f"{item['patient_content']} {item['clinical_content']} {' '.join(item['keywords'])}"
            ).lower()
            if target_q not in haystack:
                continue
        filtered.append(item)
    return filtered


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
    """Return top-k relevant knowledge base sections with [SRC_*] codes."""
    builtin_entries = load_knowledge_entries()
    entries: list[dict] = [dict(e, is_custom=False) for e in builtin_entries]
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
        scores["SRC_NEI_RD_URGENT"] = scores.get("SRC_NEI_RD_URGENT", 0) + 12
        if role == "patient":
            scores["SRC_POP_FLOATERS"] = scores.get("SRC_POP_FLOATERS", 0) + 8

    if care_priority == "retake_image":
        scores["SRC_QC_RETAKE"] = scores.get("SRC_QC_RETAKE", 0) + 12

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

    norm_label_lowers = [str(c).strip().lower() for c in (label_codes or ()) if str(c).strip()]
    for entry in entries:
        if not entry.get("is_custom"):
            continue
        code = entry["code"]
        if code.lower() in q_lower:
            scores[code] += 10
        title_l = entry["title"].lower()
        if title_l and (title_l in q_lower or any(tok in q_lower for tok in re.findall(r"[\w\u4e00-\u9fff]{2,}", title_l))):
            scores[code] += 8
        for kw in entry.get("keywords") or ():
            kw_l = kw.lower()
            if kw_l and kw_l in q_lower:
                scores[code] += 9
            elif kw_l and any(kw_l in lc or lc in kw_l for lc in norm_label_lowers):
                scores[code] += 7

    if role == "patient":
        for entry in entries:
            code = entry["code"]
            if code.startswith(("SRC_POP_", "SRC_EDU_")) and scores[code] > 0:
                scores[code] += 2
    else:
        for entry in entries:
            code = entry["code"]
            if (code.startswith("SRC_DICT_") or code in {
                "SRC_DR_GUIDELINE_2024", "SRC_RVO_ODE_CONSENSUS", "SRC_GLAUCOMA_SCREEN_2024"
            }) and scores[code] > 0:
                scores[code] += 2

    if max(scores.values(), default=0) == 0:
        defaults = (
            ("SRC_EDU_CHRONIC_CARE", "SRC_EDU_CHECKUP_BENIGN", "SRC_SCREEN_SCOPE")
            if role == "patient"
            else ("SRC_DICT_OVERVIEW", "SRC_DR_GUIDELINE_2024", "SRC_SCREEN_SCOPE")
        )
        for idx, code in enumerate(defaults):
            if code in scores:
                scores[code] += max(1, 5 - idx)

    if intent == "report_analysis" and role == "doctor" and "SRC_DICT_OVERVIEW" in scores and scores["SRC_DICT_OVERVIEW"] == 0:
        scores["SRC_DICT_OVERVIEW"] += 2

    ranked = sorted(entries, key=lambda item: (-scores[item["code"]], item["code"]))
    selected = [item for item in ranked if scores[item["code"]] > 0][: max(1, top_k)]
    out: list[dict] = []
    for item in selected:
        if item.get("is_custom"):
            body_text = item["clinical_content"] if role == "doctor" else item["patient_content"]
        else:
            body_text = item["content"]
        out.append(
            {
                "code": item["code"],
                "title": item["title"],
                "doc": item["doc"],
                "excerpt": _clean_excerpt(body_text),
                "videos": list(item.get("videos") or []),
                "articles": list(item.get("articles") or []),
            }
        )
    return out
