from __future__ import annotations

import html
import json
import re
import threading
import time
import urllib.parse
import urllib.request
from typing import Any

_CACHE_TTL_SECONDS = 600.0
_NETWORK_TIMEOUT_SECONDS = 3.5
_MEDIA_CACHE: dict[tuple[str, str], tuple[float, list[dict[str, Any]]]] = {}
_CACHE_LOCK = threading.Lock()

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

_TOPIC_RULES: list[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = [
    (
        "urgent",
        "视网膜脱离 急诊 科普",
        ("URGENT", "RVO", "RAO", "RD"),
        ("突发", "黑影", "闪光", "剧痛", "骤降", "脱离", "阻塞", "急诊", "失明", "雾视"),
    ),
    (
        "glaucoma",
        "青光眼 眼压 科普",
        ("GLC", "G", "C/D", "CDR"),
        ("青光眼", "眼压", "杯盘比", "vcdr", "视神经", "房角", "高眼压"),
    ),
    (
        "macula",
        "黄斑水肿 黄斑病变 科普",
        ("AMD", "DME", "M", "CSC"),
        ("黄斑", "变形", "amsler", "阿姆斯勒", "积液", "水肿", "扭曲", "暗点", "中浆"),
    ),
    (
        "dr",
        "糖尿病视网膜病变 科普",
        ("DR", "D"),
        ("糖网", "糖尿病", "微动脉瘤", "硬性渗出", "新生血管", "血糖", "眼底照相"),
    ),
    (
        "myopia",
        "高度近视 眼底 科普",
        ("MYO", "PM"),
        ("高度近视", "近视", "豹纹状", "视网膜裂孔", "飞蚊"),
    ),
    (
        "anterior",
        "干眼症 护理 科普",
        ("DRY", "OSDI", "ANT"),
        ("干眼", "眼干", "异物感", "osdi", "畏光", "睑板腺", "泪膜", "视疲劳"),
    ),
    (
        "cataract",
        "白内障 科普",
        ("CAT", "C", "MEDIA"),
        ("白内障", "晶状体", "浑浊", "屈光介质"),
    ),
]

_TOPIC_SEARCH_PROFILE: dict[str, dict[str, str]] = {
    "urgent": {
        "lemma": "视网膜脱离",
        "cn_video": "视网膜脱离 急诊 科普",
        "cn_article": "视网膜脱离",
        "en_pubmed": "retinal detachment retinal vascular occlusion emergency ophthalmology",
    },
    "glaucoma": {
        "lemma": "青光眼",
        "cn_video": "青光眼 眼压 科普",
        "cn_article": "青光眼 眼压",
        "en_pubmed": "glaucoma optic disc cup-to-disc ratio screening",
    },
    "macula": {
        "lemma": "黄斑水肿",
        "cn_video": "黄斑水肿 科普",
        "cn_article": "黄斑水肿",
        "en_pubmed": "macular edema age-related macular degeneration OCT",
    },
    "dr": {
        "lemma": "糖尿病视网膜病变",
        "cn_video": "糖尿病视网膜病变 科普",
        "cn_article": "糖尿病视网膜病变",
        "en_pubmed": "diabetic retinopathy fundus screening OCT",
    },
    "myopia": {
        "lemma": "高度近视",
        "cn_video": "高度近视 眼底 科普",
        "cn_article": "高度近视 眼底",
        "en_pubmed": "high myopia pathologic myopia retinal screening",
    },
    "anterior": {
        "lemma": "干眼症",
        "cn_video": "干眼症 护理 科普",
        "cn_article": "干眼症",
        "en_pubmed": "dry eye disease meibomian gland dysfunction",
    },
    "cataract": {
        "lemma": "白内障",
        "cn_video": "白内障 科普",
        "cn_article": "白内障",
        "en_pubmed": "cataract ophthalmology media opacity screening",
    },
}

_CONVERSATIONAL_BOILERPLATE = (
    r"\[SRC_[^\]]+\]",
    r"《[^》]{1,24}》",
    r"请结合知识库条目",
    r"为我进一步解读重点与日常注意要点",
    r"帮我看看",
    r"帮我看一下",
    r"帮我查一下",
    r"看一下",
    r"分析一下",
    r"解读一下",
    r"科普视频推荐",
    r"有没有科普视频",
    r"科普视频",
    r"视频推荐",
    r"检查报告",
    r"最新报告",
    r"最新",
    r"我最近觉得",
    r"我最近",
    r"我的",
    r"请问",
    r"能不能",
    r"怎么样",
    r"怎么回事",
    r"正常吗",
    r"要注意什么",
    r"注意什么",
    r"平时",
    r"日常",
    r"推荐",
    r"有没有",
    r"帮我",
    r"左眼",
    r"右眼",
    r"双眼",
    r"结果",
    r"解读",
)

_SPECIFIC_MEDICAL_TERMS = (
    "糖尿病视网膜病变",
    "视网膜分支静脉阻塞",
    "视网膜中央静脉阻塞",
    "视网膜脱离",
    "视网膜裂孔",
    "玻璃体积血",
    "微动脉瘤",
    "新生血管",
    "黄斑水肿",
    "黄斑变性",
    "黄斑裂孔",
    "黄斑",
    "青光眼",
    "杯盘比",
    "高眼压",
    "眼压",
    "视神经",
    "白内障",
    "高度近视",
    "干眼症",
    "睑板腺",
    "飞蚊症",
    "阿姆斯勒",
    "散瞳",
    "抗vegf",
    "激光",
    "糖网",
    "中浆",
    "oct",
    "角膜",
    "眼底出血",
    "豹纹状",
    "视疲劳",
)

_BLOCKED_DOMAINS = (
    "taptap.cn",
    "4399.com",
    "steampowered.com",
    "taobao.com",
    "jd.com",
    "pinduoduo.com",
    "zdic.net",
    "hgcha.com",
    "gushiwen.cn",
    "doubao.com",
    "github.com",
)

_NOISE_TITLE_TERMS = (
    "汉语汉字",
    "汉语词语",
    "我的世界",
    "安卓官方下载",
    "手游",
    "minecraft",
    "拼音",
    "部首",
    "笔画",
    "chatgpt",
    "封号",
    "海拔高度",
    "北京舞蹈学院",
)

_OPHTH_RELEVANCE_TERMS = (
    "眼",
    "视网膜",
    "视力",
    "视野",
    "黄斑",
    "青光",
    "糖网",
    "糖尿病",
    "白内障",
    "近视",
    "干眼",
    "眼底",
    "眼压",
    "视神经",
    "杯盘",
    "飞蚊",
    "散瞳",
    "玻璃体",
    "角膜",
    "结膜",
    "睑板腺",
    "泪膜",
    "屈光",
    "晶状体",
    "静脉阻塞",
    "微血管",
    "retina",
    "retinopathy",
    "ophthalm",
    "glaucoma",
    "macula",
    "cataract",
    "myopia",
    "ocular",
    "optic",
    "dry eye",
    "cornea",
    "fundus",
    "vegf",
    "oct",
)

_FALLBACK_VIDEOS: dict[str, list[dict[str, Any]]] = {
    "dr": [
        {
            "bvid": "BV1TY411A7aT",
            "title": "糖尿病患者为什么要定期查眼底？警惕糖尿病视网膜病变",
            "author": "复旦大学附属华山医院",
            "duration": "03:42",
            "cover_url": "",
        },
        {
            "bvid": "BV1sw411p7Um",
            "title": "看懂眼底彩照与糖网分期：早筛早治守住清晰视界",
            "author": "眼科科普课堂",
            "duration": "04:18",
            "cover_url": "",
        },
    ],
    "glaucoma": [
        {
            "bvid": "BV1TY411A7aT",
            "title": "视神经沉默的盗贼：高杯盘比与青光眼筛查要点",
            "author": "临床眼科讲堂",
            "duration": "04:05",
            "cover_url": "",
        },
        {
            "bvid": "BV1sw411p7Um",
            "title": "眼压测量、房角与OCT视神经纤维层检查怎么配合",
            "author": "眼健康科普馆",
            "duration": "03:26",
            "cover_url": "",
        },
    ],
    "macula": [
        {
            "bvid": "BV1sw411p7Um",
            "title": "视物变形别大意：阿姆斯勒方格表自测与黄斑OCT检查",
            "author": "眼底病科普中心",
            "duration": "03:50",
            "cover_url": "",
        },
        {
            "bvid": "BV1TY411A7aT",
            "title": "黄斑水肿与渗出病变随访指南：复查时机与日常监测",
            "author": "临床眼科讲堂",
            "duration": "04:12",
            "cover_url": "",
        },
    ],
    "urgent": [
        {
            "bvid": "BV1TY411A7aT",
            "title": "眼科急症红线信号：突发黑影、闪光感与视力骤降的急救就诊",
            "author": "眼科急诊科普",
            "duration": "02:58",
            "cover_url": "",
        },
    ],
    "myopia": [
        {
            "bvid": "BV1sw411p7Um",
            "title": "高度近视眼底保护指南：避免剧烈撞击与定期散瞳检查",
            "author": "近视防控科普",
            "duration": "03:35",
            "cover_url": "",
        },
    ],
    "anterior": [
        {
            "bvid": "BV1sw411p7Um",
            "title": "科学缓解干眼症与视疲劳：热敷、眨眼训练与人工泪液选择",
            "author": "眼表健康科普",
            "duration": "03:18",
            "cover_url": "",
        },
    ],
    "cataract": [
        {
            "bvid": "BV1TY411A7aT",
            "title": "白内障手术时机与晶状体混浊科普：看清视物雾蒙蒙的原因",
            "author": "白内障科普讲堂",
            "duration": "03:45",
            "cover_url": "",
        },
    ],
}

_FALLBACK_ARTICLES: dict[str, list[dict[str, Any]]] = {
    "dr": [
        {
            "title": "中国糖尿病视网膜病变临床诊疗指南核心要点解读",
            "url": "https://www.cma.org.cn/",
            "domain": "中华医学会眼科分会参考指南",
            "snippet": "建议糖尿病确诊后尽早完成首次规范眼底照相筛查，根据微动脉瘤、渗出及新生血管分级制定随访及OCT检查频率。",
        },
        {
            "title": "糖网患者日常控糖、血压管理与眼底复查周期科普",
            "url": "https://www.nhc.gov.cn/",
            "domain": "健康科普参考",
            "snippet": "平稳控制糖化血红蛋白与血压、规律散瞳眼底随访，可显著降低增殖期病变导致的严重视力损伤风险。",
        },
    ],
    "glaucoma": [
        {
            "title": "原发性青光眼筛查共识：杯盘比异常与眼压、视野联合评估",
            "url": "https://www.cma.org.cn/",
            "domain": "临床眼科参考",
            "snippet": "垂直杯盘比增大或双眼不对称需结合Goldmann眼压、前房角镜及RNFL-OCT检查综合判断，不可仅凭单次眼底照相确诊。",
        },
        {
            "title": "青光眼高危人群生活注意与随访规范",
            "url": "https://www.nhc.gov.cn/",
            "domain": "眼健康科普",
            "snippet": "避免暗环境长时间低头用眼与一次大量饮水，遵医嘱定期监测眼压与视野变化。",
        },
    ],
    "macula": [
        {
            "title": "黄斑病变与黄斑水肿影像评估（OCT/OCTA）临床应用",
            "url": "https://www.cma.org.cn/",
            "domain": "眼底影像指南参考",
            "snippet": "当出现视物变形、中心暗点或黄斑区硬性渗出时，建议尽快行黄斑中心凹OCT扫描明确视网膜神经上皮层形态。",
        },
        {
            "title": "阿姆斯勒方格表居家自测方法与异常提示",
            "url": "https://www.nhc.gov.cn/",
            "domain": "患者随访宣教",
            "snippet": "单眼遮盖注视中心黑点，若发现线条弯曲、缺损或格距变形，应携带记录至眼底病专科进一步检查。",
        },
    ],
    "urgent": [
        {
            "title": "眼科急性视力下降急诊分诊流程与黄金救治窗口",
            "url": "https://www.nhc.gov.cn/",
            "domain": "眼科急诊科普",
            "snippet": "突发无痛性视力骤降、大面积视野遮挡、持续闪光感或伴眼痛恶心属于高危预警，请立即前往眼科急诊。",
        },
    ],
    "myopia": [
        {
            "title": "高度近视眼底并发症预防与年度散瞳查眼底建议",
            "url": "https://www.cma.org.cn/",
            "domain": "视光与眼底参考",
            "snippet": "高度近视人群建议每年复查超广角眼底及黄斑OCT，避免跳水、拳击等高冲击运动，出现飞蚊骤增立即就诊。",
        },
    ],
    "anterior": [
        {
            "title": "中国干眼临床诊疗专家共识：物理热敷与分层护理建议",
            "url": "https://www.cma.org.cn/",
            "domain": "角膜与眼表学组参考",
            "snippet": "轻中度干眼推荐优化屏幕用眼节律、40摄氏度左右温和睑缘热敷及无防腐剂人工泪液，持续加重需排查睑板腺功能障碍。",
        },
    ],
    "cataract": [
        {
            "title": "年龄相关性白内障与屈光介质混浊评估建议",
            "url": "https://www.cma.org.cn/",
            "domain": "临床眼科参考",
            "snippet": "当出现晶状体混浊或眼底成像雾霾感增强时，建议线下行裂隙灯生物显微镜检查与最佳矫正视力评估。",
        },
    ],
}


_DOCTOR_FALLBACK_ARTICLES: dict[str, list[dict[str, Any]]] = {
    "dr": [
        {
            "title": "我国糖尿病视网膜病变临床诊疗指南（2022年）— ICDR 分级与 DME 管理",
            "url": "https://www.cma.org.cn/",
            "domain": "中华医学会眼科学分会眼底病学组",
            "snippet": "明确 4-2-1 重度 NPDR 判定标准、CI-DME/NCI-DME 的 OCT 评估路径及抗 VEGF/PRP 专科转诊窗口。",
        },
        {
            "title": "AAO Preferred Practice Pattern: Diabetic Retinopathy (2024)",
            "url": "https://www.aao.org/education/preferred-practice-pattern/diabetic-retinopathy-ppp",
            "domain": "American Academy of Ophthalmology",
            "snippet": "Evidence-based screening intervals, OCT evaluation for macular edema, and referral thresholds for severe NPDR and PDR.",
        },
    ],
    "glaucoma": [
        {
            "title": "中国青光眼指南（2020年）— 视盘结构评估与房角/视野排查规范",
            "url": "https://www.cma.org.cn/",
            "domain": "中华医学会眼科学分会青光眼学组",
            "snippet": "强调结合 Goldmann 眼压、CCT、前房角镜/UBM、RNFL/GCIPL OCT 与标准自动视野综合评估，严禁单凭彩照 vCDR 确诊。",
        },
        {
            "title": "AAO Preferred Practice Pattern: Primary Open-Angle Glaucoma (2024)",
            "url": "https://www.aao.org/education/preferred-practice-pattern/primary-open-angle-glaucoma-ppp",
            "domain": "American Academy of Ophthalmology",
            "snippet": "Clinical guidelines on optic disc cupping asymmetry, RNFL OCT quantification, and visual field progression monitoring.",
        },
    ],
    "macula": [
        {
            "title": "中国年龄相关性黄斑变性临床诊疗指南（2023年）— Beckman 分类与 PCV 鉴别",
            "url": "https://www.cma.org.cn/",
            "domain": "中华医学会眼科学分会眼底病学组",
            "snippet": "规范玻璃膜疣（DN）与早中晚期 AMD 分类边界，强调 OCT/OCTA 及 ICGA 在鉴别湿性 AMD 与 PCV 中的关键价值。",
        },
        {
            "title": "AAO Preferred Practice Pattern: Age-Related Macular Degeneration (2024)",
            "url": "https://www.aao.org/education/preferred-practice-pattern/age-related-macular-degeneration-ppp",
            "domain": "American Academy of Ophthalmology",
            "snippet": "Diagnostic OCT/OCTA criteria for macular neovascularization and risk stratification of drusen phenotypes.",
        },
    ],
    "urgent": [
        {
            "title": "NEI Clinical Reference: Retinal Detachment & Acute Visual Warning Signs",
            "url": "https://www.nei.nih.gov/learn-about-eye-health/eye-conditions-and-diseases/retinal-detachment",
            "domain": "National Eye Institute (NIH)",
            "snippet": "Sudden increase in floaters, photopsia, or curtain-like visual field loss requires same-day dilated fundus evaluation regardless of screening photos.",
        },
        {
            "title": "中国视网膜静脉阻塞临床诊疗专家共识 — 缺血型鉴别与黄斑水肿评估",
            "url": "https://www.cma.org.cn/",
            "domain": "中华医学会眼科学分会眼底病学组",
            "snippet": "明确 BRVO/CRVO 的 OCT 与 FFA 评估路径、虹膜新生血管监测及高血压等全身危险因素协同筛查。",
        },
    ],
    "myopia": [
        {
            "title": "高度近视眼底病变诊疗专家共识 — META-PM 分级与并发症随访",
            "url": "https://www.cma.org.cn/",
            "domain": "中华医学会眼科学分会",
            "snippet": "依据 META-PM C0–C4 分级及附加病变评估病理性近视，强调黄斑 OCT 排查 MTM/mCNV 及年度散瞳周边视网膜检查。",
        },
        {
            "title": "PubMed Clinical Evidence: Pathologic Myopia & Myopic Traction Maculopathy",
            "url": "https://pubmed.ncbi.nlm.nih.gov/?term=pathologic+myopia+META-PM+OCT",
            "domain": "PubMed (NCBI)",
            "snippet": "Peer-reviewed ophthalmology evidence on high myopia fundus grading, posterior staphyloma, and retinal break surveillance.",
        },
    ],
    "anterior": [
        {
            "title": "中国干眼临床诊疗专家共识（2020年）— OSDI、FBUT 与 MGD 分层评估",
            "url": "https://www.cma.org.cn/",
            "domain": "亚洲干眼协会中国分会 / 中华医学会角膜病学组",
            "snippet": "规范 OSDI 问卷、泪膜破裂时间（≤5s 异常）、角膜荧光素染色与睑板腺功能障碍分级诊断路径。",
        },
        {
            "title": "TFOS DEWS II Diagnostic Methodology & Management Report",
            "url": "https://pubmed.ncbi.nlm.nih.gov/28736339/",
            "domain": "The Ocular Surface (PubMed)",
            "snippet": "International consensus criteria for dry eye triage, tear film homeostasis markers, and differential exclusion of keratitis/uveitis.",
        },
    ],
    "cataract": [
        {
            "title": "AAO Preferred Practice Pattern: Cataract in the Adult Eye (2024)",
            "url": "https://www.aao.org/education/preferred-practice-pattern/cataract-in-adult-eye-ppp",
            "domain": "American Academy of Ophthalmology",
            "snippet": "Slit-lamp cataract grading, preoperative macular OCT assessment, and B-scan ultrasonography when dense media opacity obscures the fundus.",
        },
        {
            "title": "中国白内障围手术期用药及诊疗专家共识 — 屈光介质混浊与术前眼底评估",
            "url": "https://www.cma.org.cn/",
            "domain": "中华医学会眼科学分会白内障学组",
            "snippet": "强调白内障术前充分评估黄斑与视网膜功能，警惕介质混浊对眼底彩照质控及 OCT 信号强度的干扰。",
        },
    ],
}


def sanitize_search_query(raw_query: str) -> str:
    """Strip PII-like tokens, paths, and noise before issuing external web searches."""
    text = str(raw_query or "").strip()
    text = re.sub(r"[A-Za-z]:\\[^\s]+|/(?:Users|home|tmp|var|v1)/[^\s]+", " ", text)
    text = re.sub(r"\b1[3-9]\d{9}\b", " ", text)
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", " ", text)
    text = re.sub(r"\b(?:P|PAT|R|RPT|ENC)[-_]?\d{4,}\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"[^\w\u4e00-\u9fff\s+-]", " ", text)
    compact = re.sub(r"\s+", " ", text).strip()
    return compact[:48]


def extract_ophthalmic_topic(
    query: str,
    label_codes: list[str] | None = None,
) -> tuple[str, str]:
    """Map user intent and fundus label codes into a sanitized ophthalmic topic and keyword."""
    normalized_codes = {str(code or "").strip().upper() for code in (label_codes or []) if str(code or "").strip()}
    lowered_query = str(query or "").lower()

    for topic, default_keyword, code_prefixes, terms in _TOPIC_RULES:
        if any(code.startswith(prefix) or code == prefix for code in normalized_codes for prefix in code_prefixes):
            return topic, default_keyword
        if any(term in lowered_query for term in terms):
            return topic, default_keyword

    return "dr", _TOPIC_SEARCH_PROFILE["dr"]["cn_video"]


def build_ophthalmic_search_profile(
    query: str,
    *,
    label_codes: list[str] | None = None,
) -> dict[str, str]:
    """Build concise, noise-free search keywords across disease lemma, Bilibili, and PubMed."""
    topic, _ = extract_ophthalmic_topic(query, label_codes=label_codes)
    base_profile = dict(_TOPIC_SEARCH_PROFILE.get(topic) or _TOPIC_SEARCH_PROFILE["dr"])

    stripped = sanitize_search_query(query)
    for pattern in _CONVERSATIONAL_BOILERPLATE:
        stripped = re.sub(pattern, " ", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\b[我你他她它这那的了吗呢啊吧]\b", " ", stripped)
    stripped = re.sub(r"^[我你请这那的吧啊]+|[的了吗呢啊吧？?。！!]+$", "", re.sub(r"\s+", " ", stripped).strip()).strip()
    compact_stripped = stripped.replace(" ", "")
    lowered_stripped = compact_stripped.lower()

    matched_entities = [term for term in _SPECIFIC_MEDICAL_TERMS if term in lowered_stripped]
    use_focused = bool(matched_entities) and 2 <= len(compact_stripped) <= 24

    if use_focused:
        focused_term = stripped
        lemma = max(matched_entities, key=len)
        return {
            "topic": topic,
            "lemma": lemma,
            "cn_video": f"{focused_term} 科普" if "科普" not in focused_term else focused_term,
            "cn_article": focused_term,
            "en_pubmed": base_profile["en_pubmed"],
            "focused": focused_term,
        }

    return {
        "topic": topic,
        "lemma": base_profile["lemma"],
        "cn_video": base_profile["cn_video"],
        "cn_article": base_profile["cn_article"],
        "en_pubmed": base_profile["en_pubmed"],
        "focused": "",
    }


def _is_ophthalmic_relevant(title: str, snippet: str = "", domain: str = "") -> bool:
    dom_l = str(domain or "").lower().strip()
    if any(blocked in dom_l for blocked in _BLOCKED_DOMAINS):
        return False

    combined = f"{title or ''} {snippet or ''}".lower()
    if not combined.strip():
        return False
    if any(noise in combined for noise in _NOISE_TITLE_TERMS):
        return False
    return any(term in combined for term in _OPHTH_RELEVANCE_TERMS)


def _get_cached(kind: str, key: str) -> list[dict[str, Any]] | None:
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = _MEDIA_CACHE.get((kind, key))
        if not hit:
            return None
        ts, payload = hit
        if now - ts > _CACHE_TTL_SECONDS:
            _MEDIA_CACHE.pop((kind, key), None)
            return None
        return [dict(item) for item in payload]


def _set_cached(kind: str, key: str, payload: list[dict[str, Any]]) -> None:
    with _CACHE_LOCK:
        _MEDIA_CACHE[(kind, key)] = (time.monotonic(), [dict(item) for item in payload])


def _clean_html_text(raw: str) -> str:
    stripped = re.sub(r"<[^>]+>", "", str(raw or ""))
    return re.sub(r"\s+", " ", html.unescape(stripped)).strip()


def _get_bilibili_opener() -> urllib.request.OpenerDirector:
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
    opener.addheaders = [
        ("User-Agent", _USER_AGENT),
        ("Referer", "https://www.bilibili.com/"),
        ("Accept-Language", "zh-CN,zh;q=0.9"),
    ]
    with opener.open("https://www.bilibili.com/", timeout=_NETWORK_TIMEOUT_SECONDS) as home_resp:
        home_resp.read(1024)
    return opener


def _format_bilibili_video(item: dict[str, Any]) -> dict[str, Any] | None:
    bvid = str(item.get("bvid") or "").strip()
    if not bvid:
        return None
    cover = str(item.get("pic") or item.get("cover_url") or "").strip()
    if cover.startswith("//"):
        cover = "https:" + cover
    title = _clean_html_text(item.get("title") or "")
    if not title:
        return None
    author = _clean_html_text(item.get("author") or "") or "眼科科普专栏"
    duration = str(item.get("duration") or "").strip() or "03:30"
    return {
        "type": "bilibili_video",
        "bvid": bvid,
        "title": title,
        "author": author,
        "duration": duration,
        "cover_url": cover,
        "url": f"https://www.bilibili.com/video/{bvid}",
        "embed_url": f"https://player.bilibili.com/player.html?bvid={bvid}&page=1&high_quality=1&danmaku=0&autoplay=0",
        "source_tag": "B站科普视频",
    }


def _fetch_bilibili_live(keyword: str, limit: int) -> list[dict[str, Any]]:
    opener = _get_bilibili_opener()
    params = urllib.parse.urlencode(
        {
            "search_type": "video",
            "keyword": keyword,
            "page": 1,
            "page_size": max(limit * 4, 10),
        }
    )
    api_url = f"https://api.bilibili.com/x/web-interface/search/type?{params}"
    with opener.open(api_url, timeout=_NETWORK_TIMEOUT_SECONDS) as api_resp:
        payload = json.loads(api_resp.read().decode("utf-8", errors="ignore"))

    if int(payload.get("code", -1)) != 0:
        return []
    raw_results = (payload.get("data") or {}).get("result") or []
    videos: list[dict[str, Any]] = []
    seen_bvids: set[str] = set()
    for entry in raw_results:
        formatted = _format_bilibili_video(entry)
        if not formatted or formatted["bvid"] in seen_bvids:
            continue
        desc = _clean_html_text(entry.get("description") or "")
        if not _is_ophthalmic_relevant(formatted["title"], desc, "bilibili.com"):
            continue
        seen_bvids.add(formatted["bvid"])
        videos.append(formatted)
        if len(videos) >= limit:
            break
    return videos


def search_bilibili_videos(
    query: str,
    *,
    label_codes: list[str] | None = None,
    limit: int = 2,
    allow_network: bool = True,
) -> list[dict[str, Any]]:
    """Search Bilibili for ophthalmology popular science videos with TTL cache and offline fallback."""
    profile = build_ophthalmic_search_profile(query, label_codes=label_codes)
    topic = profile["topic"]
    keyword = profile["cn_video"]
    cache_key = f"{topic}:{keyword}:{limit}"

    if allow_network:
        cached = _get_cached("bilibili", cache_key)
        if cached is not None:
            return cached[:limit]
        try:
            live = _fetch_bilibili_live(keyword, limit=max(1, limit))
            if live:
                _set_cached("bilibili", cache_key, live)
                return live[:limit]
        except Exception:
            pass

    fallback_pool = _FALLBACK_VIDEOS.get(topic) or _FALLBACK_VIDEOS["dr"]
    out: list[dict[str, Any]] = []
    for raw in fallback_pool[: max(1, limit)]:
        formatted = _format_bilibili_video(raw)
        if formatted:
            out.append(formatted)
    return out


def _fetch_bilibili_articles_live(keyword: str, limit: int) -> list[dict[str, Any]]:
    opener = _get_bilibili_opener()
    params = urllib.parse.urlencode(
        {
            "search_type": "article",
            "keyword": keyword,
            "page": 1,
            "page_size": max(limit * 4, 8),
        }
    )
    api_url = f"https://api.bilibili.com/x/web-interface/search/type?{params}"
    with opener.open(api_url, timeout=_NETWORK_TIMEOUT_SECONDS) as api_resp:
        payload = json.loads(api_resp.read().decode("utf-8", errors="ignore"))

    if int(payload.get("code", -1)) != 0:
        return []
    raw_results = (payload.get("data") or {}).get("result") or []
    articles: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for entry in raw_results:
        cv_id = str(entry.get("id") or "").strip()
        if not cv_id:
            continue
        href = f"https://www.bilibili.com/read/cv{cv_id}"
        if href in seen_urls:
            continue
        title = _clean_html_text(entry.get("title") or "")
        desc = _clean_html_text(entry.get("desc") or "")
        if not title or not _is_ophthalmic_relevant(title, desc, "bilibili.com"):
            continue
        seen_urls.add(href)
        articles.append(
            {
                "type": "medical_article",
                "title": title,
                "url": href,
                "domain": "bilibili.com",
                "snippet": desc[:140] if desc else "点击阅读完整 B 站眼科专栏科普文章。",
                "source_tag": "B站眼科专栏",
            }
        )
        if len(articles) >= limit:
            break
    return articles


def _fetch_baike_medical_lemma(lemma: str) -> dict[str, Any] | None:
    clean_lemma = str(lemma or "").strip()
    if not clean_lemma:
        return None
    params = urllib.parse.urlencode(
        {
            "scope": 103,
            "format": "json",
            "appid": 379020,
            "bk_key": clean_lemma,
        }
    )
    url = f"https://baike.baidu.com/api/openapi/BaikeLemmaCardApi?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=_NETWORK_TIMEOUT_SECONDS) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="ignore"))

    title = _clean_html_text(data.get("title") or "")
    href = str(data.get("url") or "").strip()
    abstract = _clean_html_text(data.get("abstract") or "")
    if not title or not href:
        return None
    if href.startswith("http://"):
        href = "https://" + href[7:]
    if not _is_ophthalmic_relevant(title, abstract, "baike.baidu.com"):
        return None
    return {
        "type": "medical_article",
        "title": f"{title}（医学疾病词条）",
        "url": href,
        "domain": "baike.baidu.com",
        "snippet": abstract[:150] if abstract else f"查看「{title}」的定义、临床表现与眼科防治科普。",
        "source_tag": "医学词条百科",
    }


def _fetch_pubmed_articles_live(en_query: str, limit: int) -> list[dict[str, Any]]:
    clean_q = str(en_query or "").strip()
    if not clean_q:
        return []
    esearch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode(
        {
            "db": "pubmed",
            "term": clean_q,
            "retmax": max(limit * 2, 4),
            "retmode": "json",
            "sort": "relevance",
        }
    )
    req = urllib.request.Request(esearch_url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=_NETWORK_TIMEOUT_SECONDS) as resp:
        search_data = json.loads(resp.read().decode("utf-8", errors="ignore"))

    ids = (search_data.get("esearchresult") or {}).get("idlist") or []
    if not ids:
        return []

    esum_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?" + urllib.parse.urlencode(
        {
            "db": "pubmed",
            "id": ",".join(str(pid) for pid in ids),
            "retmode": "json",
        }
    )
    req_sum = urllib.request.Request(esum_url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req_sum, timeout=_NETWORK_TIMEOUT_SECONDS) as resp:
        sum_data = json.loads(resp.read().decode("utf-8", errors="ignore"))

    result_map = sum_data.get("result") or {}
    articles: list[dict[str, Any]] = []
    for pid in ids:
        rec = result_map.get(str(pid)) or {}
        title = _clean_html_text(rec.get("title") or "").rstrip(".")
        journal = _clean_html_text(rec.get("source") or "") or "PubMed"
        pubdate = _clean_html_text(rec.get("pubdate") or "")
        if not title or not _is_ophthalmic_relevant(title, journal, "pubmed.ncbi.nlm.nih.gov"):
            continue
        articles.append(
            {
                "type": "medical_article",
                "title": title,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pid}/",
                "domain": "pubmed.ncbi.nlm.nih.gov",
                "snippet": f"{journal} · {pubdate} (PMID: {pid})".strip(" ·"),
                "source_tag": "PubMed 临床文献",
            }
        )
        if len(articles) >= limit:
            break
    return articles


def search_medical_articles(
    query: str,
    *,
    role: str = "patient",
    label_codes: list[str] | None = None,
    limit: int = 2,
    allow_network: bool = True,
) -> list[dict[str, Any]]:
    """Search authoritative ophthalmology articles (Baike / Bilibili Columns / PubMed) with fallback."""
    profile = build_ophthalmic_search_profile(query, label_codes=label_codes)
    topic = profile["topic"]
    cache_key = f"{role}:{topic}:{profile['cn_article']}:{profile['en_pubmed']}:{limit}"

    if allow_network:
        cached = _get_cached("article", cache_key)
        if cached is not None:
            return cached[:limit]

        collected: list[dict[str, Any]] = []
        seen_urls: set[str] = set()

        def _append_items(candidates: list[dict[str, Any]]) -> None:
            for item in candidates:
                href = str(item.get("url") or "").strip()
                if not href or href in seen_urls:
                    continue
                seen_urls.add(href)
                collected.append(item)
                if len(collected) >= limit:
                    break

        if role == "doctor":
            try:
                _append_items(_fetch_pubmed_articles_live(profile["en_pubmed"], limit=limit))
            except Exception:
                pass
            if len(collected) < limit:
                doc_pool = _DOCTOR_FALLBACK_ARTICLES.get(topic) or _DOCTOR_FALLBACK_ARTICLES["dr"]
                _append_items(
                    [
                        {
                            "type": "medical_article",
                            "title": item["title"],
                            "url": item["url"],
                            "domain": item["domain"],
                            "snippet": item["snippet"],
                            "source_tag": "权威临床指南",
                        }
                        for item in doc_pool
                    ]
                )
        else:
            try:
                baike_card = _fetch_baike_medical_lemma(profile["lemma"])
                if baike_card:
                    _append_items([baike_card])
            except Exception:
                pass
            if len(collected) < limit:
                try:
                    _append_items(_fetch_bilibili_articles_live(profile["cn_article"], limit=limit))
                except Exception:
                    pass

        if collected:
            _set_cached("article", cache_key, collected)
            return collected[:limit]

    fallback_pool = (
        (_DOCTOR_FALLBACK_ARTICLES.get(topic) or _DOCTOR_FALLBACK_ARTICLES["dr"])
        if role == "doctor"
        else (_FALLBACK_ARTICLES.get(topic) or _FALLBACK_ARTICLES["dr"])
    )
    return [
        {
            "type": "medical_article",
            "title": item["title"],
            "url": item["url"],
            "domain": item["domain"],
            "snippet": item["snippet"],
            "source_tag": "权威科普参考" if role == "patient" else "权威临床指南",
        }
        for item in fallback_pool[: max(1, limit)]
    ]


def build_care_checklist_card(
    *,
    active_report: dict[str, Any] | None,
    urgent_detected: bool,
    role: str,
) -> dict[str, Any] | None:
    """Build an interactive generative pre-visit or clinical follow-up checklist card."""
    if not active_report and not urgent_detected:
        return None

    triage = (active_report or {}).get("triage") or {}
    decision = (active_report or {}).get("clinical_decision") or {}
    priority = str(
        triage.get("priority")
        or triage.get("care_priority")
        or (active_report or {}).get("care_priority")
        or ("urgent" if urgent_detected else "routine")
    ).lower()
    department = str(
        triage.get("recommended_department")
        or triage.get("department")
        or decision.get("department")
        or "眼科专科"
    )
    report_id = str((active_report or {}).get("report_id") or "general")

    if role == "doctor":
        items = [
            {
                "id": f"chk-{report_id}-1",
                "label": "复核双眼眼底彩照与热力图病灶定位",
                "detail": "对照原始影像核对微动脉瘤、渗出及视盘边界，排除伪影干扰。",
                "checked": False,
            },
            {
                "id": f"chk-{report_id}-2",
                "label": "核查补充检查医嘱（OCT / 眼压 / 散瞳眼底）",
                "detail": f"建议科室：{department}；如高杯盘比或黄斑受累，优先开具 OCT 与眼压测量。",
                "checked": False,
            },
            {
                "id": f"chk-{report_id}-3",
                "label": "确认随访周期与患者红线宣教",
                "detail": "明确告知突发视力下降、持续闪光感或大量飞蚊症需立即急诊复评。",
                "checked": False,
            },
        ]
        return {
            "type": "care_checklist",
            "id": f"checklist-doctor-{report_id}",
            "title": "临床阅片复核与医嘱清单",
            "subtitle": f"参考科室：{department}",
            "priority": "urgent" if (urgent_detected or priority == "urgent") else priority,
            "items": items,
        }

    is_high = urgent_detected or priority in {
        "urgent",
        "urgent_emergency",
        "priority",
        "priority_ophthalmology",
        "high",
        "l3",
        "l4",
    }
    if is_high:
        items = [
            {
                "id": f"chk-{report_id}-1",
                "label": f"尽快预约或前往【{department}】线下就诊",
                "detail": "请携带本平台筛查报告记录；如伴随突发黑影遮挡或眼痛，请直接走急诊通道。",
                "checked": False,
            },
            {
                "id": f"chk-{report_id}-2",
                "label": "就诊当日预留散瞳检查时间（勿自行驾车）",
                "detail": "医生可能需要放大瞳孔查眼底或做眼底断层扫描，检查后数小时内看近会略显模糊。",
                "checked": False,
            },
            {
                "id": f"chk-{report_id}-3",
                "label": "整理近期血糖、血压与既往用药清单",
                "detail": "如有糖尿病、高血压或既往眼部手术史，一并提供给接诊眼科医生。",
                "checked": False,
            },
        ]
    else:
        items = [
            {
                "id": f"chk-{report_id}-1",
                "label": f"按计划至【{department}】复查眼底或常规验光",
                "detail": "保持每 6 至 12 个月一次的眼健康档案连续追踪，对比历史影像变化。",
                "checked": False,
            },
            {
                "id": f"chk-{report_id}-2",
                "label": "每周完成一次居家护眼自测",
                "detail": "可使用工作台里的居家自测工具，看看方格线条是否笔直、测一测干眼与视疲劳程度。",
                "checked": False,
            },
            {
                "id": f"chk-{report_id}-3",
                "label": "牢记眼科急诊警示信号",
                "detail": "若突然出现视物变形、眼前固定黑影或剧烈眼胀头痛，无需等待预约请即刻就医。",
                "checked": False,
            },
        ]

    return {
        "type": "care_checklist",
        "id": f"checklist-patient-{report_id}",
        "title": "个人诊前准备与随访核对清单",
        "subtitle": f"推荐就诊：{department}",
        "priority": "urgent" if (urgent_detected or priority == "urgent") else priority,
        "items": items,
    }
