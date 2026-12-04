"""Lightweight local retriever over the structured ophthalmology knowledge base."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_DIR = ROOT / "knowledge_base"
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


def retrieve_knowledge(
    *,
    query: str = "",
    label_codes: list[str] | None = None,
    role: str = "patient",
    intent: str = "education",
    urgent: bool = False,
    care_priority: str | None = None,
    top_k: int = 3,
) -> list[dict[str, str]]:
    """Return top-k relevant knowledge base sections with [SRC_*] codes."""
    entries = load_knowledge_entries()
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
    return [
        {
            "code": item["code"],
            "title": item["title"],
            "doc": item["doc"],
            "excerpt": _clean_excerpt(item["content"]),
        }
        for item in selected
    ]
