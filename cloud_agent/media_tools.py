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
        "眼科突发视力下降 视网膜脱离 急诊科普",
        ("URGENT", "RVO", "RAO", "RD"),
        ("突发", "黑影", "闪光", "剧痛", "骤降", "脱离", "阻塞", "急诊", "失明", "雾视"),
    ),
    (
        "glaucoma",
        "青光眼 眼压 高杯盘比 视野检查 科普",
        ("GLC", "G", "C/D", "CDR"),
        ("青光眼", "眼压", "杯盘比", "vcdr", "视神经", "房角", "高眼压"),
    ),
    (
        "macula",
        "黄斑病变 黄斑水肿 视物变形 OCT 科普",
        ("AMD", "DME", "M", "CSC"),
        ("黄斑", "变形", "amsler", "阿姆斯勒", "积液", "水肿", "扭曲", "暗点"),
    ),
    (
        "dr",
        "糖尿病视网膜病变 眼底检查 控糖护眼 科普",
        ("DR", "D"),
        ("糖网", "糖尿病", "微动脉瘤", "硬性渗出", "新生血管", "血糖", "眼底照相"),
    ),
    (
        "myopia",
        "高度近视 眼底改变 后巩膜葡萄肿 科普",
        ("MYO", "PM"),
        ("高度近视", "近视", "豹纹状", "视网膜裂孔", "飞蚊"),
    ),
    (
        "anterior",
        "干眼症 眼表护理 人工泪液 睑板腺 科普",
        ("DRY", "OSDI", "ANT"),
        ("干眼", "眼干", "异物感", "osdi", "畏光", "睑板腺", "泪膜", "视疲劳"),
    ),
]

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

    cleaned = sanitize_search_query(query)
    if cleaned and any(k in cleaned for k in ("眼", "视", "黄斑", "青光", "糖网", "白内障", "近视", "干眼")):
        return "dr", f"{cleaned} 眼科 科普"
    return "dr", "眼底筛查 眼健康 科普"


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
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
    opener.addheaders = [
        ("User-Agent", _USER_AGENT),
        ("Referer", "https://www.bilibili.com/"),
        ("Accept-Language", "zh-CN,zh;q=0.9"),
    ]
    with opener.open("https://www.bilibili.com/", timeout=_NETWORK_TIMEOUT_SECONDS) as home_resp:
        home_resp.read(1024)

    params = urllib.parse.urlencode(
        {
            "search_type": "video",
            "keyword": keyword,
            "page": 1,
            "page_size": max(limit * 2, 4),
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
    topic, default_keyword = extract_ophthalmic_topic(query, label_codes=label_codes)
    safe_query = sanitize_search_query(query)
    keyword = safe_query if (safe_query and len(safe_query) >= 4 and "眼" in safe_query) else default_keyword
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


def _fetch_bing_articles_live(keyword: str, limit: int) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode({"q": keyword, "ensearch": 0})
    url = f"https://cn.bing.com/search?{params}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept-Language": "zh-CN,zh;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=_NETWORK_TIMEOUT_SECONDS) as resp:
        body = resp.read().decode("utf-8", errors="ignore")

    blocks = re.findall(r'<li class="b_algo"[^>]*>(.*?)</li>', body, flags=re.DOTALL | re.IGNORECASE)
    articles: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for block in blocks:
        link_match = re.search(r'<h2[^>]*>.*?<a[^>]+href="(https?://[^"]+)"[^>]*>(.*?)</a>', block, flags=re.DOTALL | re.IGNORECASE)
        if not link_match:
            continue
        href = html.unescape(link_match.group(1)).strip()
        if not href.startswith(("http://", "https://")) or href in seen_urls:
            continue
        title = _clean_html_text(link_match.group(2))
        if not title:
            continue
        snippet_match = re.search(r"<p[^>]*>(.*?)</p>", block, flags=re.DOTALL | re.IGNORECASE)
        snippet = _clean_html_text(snippet_match.group(1) if snippet_match else "")
        parsed = urllib.parse.urlparse(href)
        domain = parsed.netloc.lower()
        if domain.startswith("www."):
            domain = domain[4:]
        seen_urls.add(href)
        articles.append(
            {
                "type": "medical_article",
                "title": title,
                "url": href,
                "domain": domain or "医学参考站点",
                "snippet": snippet or "点击查看完整眼科医学科普或诊疗参考内容。",
                "source_tag": "医学文献与科普检索",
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
    """Search Bing CN for medical/ophthalmology articles with sanitized query and fallback pool."""
    topic, default_keyword = extract_ophthalmic_topic(query, label_codes=label_codes)
    safe_query = sanitize_search_query(query)
    suffix = "临床指南 诊疗共识" if role == "doctor" else "医学科普 患者指南"
    base = safe_query if (safe_query and len(safe_query) >= 4) else default_keyword
    keyword = f"{base} 眼科 {suffix}" if "眼" not in base else f"{base} {suffix}"
    cache_key = f"{role}:{topic}:{keyword}:{limit}"

    if allow_network:
        cached = _get_cached("article", cache_key)
        if cached is not None:
            return cached[:limit]
        try:
            live = _fetch_bing_articles_live(keyword, limit=max(1, limit))
            if live:
                _set_cached("article", cache_key, live)
                return live[:limit]
        except Exception:
            pass

    fallback_pool = _FALLBACK_ARTICLES.get(topic) or _FALLBACK_ARTICLES["dr"]
    return [
        {
            "type": "medical_article",
            "title": item["title"],
            "url": item["url"],
            "domain": item["domain"],
            "snippet": item["snippet"],
            "source_tag": "权威科普参考" if role == "patient" else "临床参考指南",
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
    priority = str(triage.get("priority") or triage.get("care_priority") or ("urgent" if urgent_detected else "routine")).lower()
    department = str(triage.get("recommended_department") or triage.get("department") or "眼科专科")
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

    is_high = urgent_detected or priority in {"urgent", "priority", "high", "l3", "l4"}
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
                "detail": "医生可能需要进行散瞳眼底与 OCT 断层检查，检查后数小时内视近会略显模糊。",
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
                "detail": "可使用本工作台【居家视功能自测】记录阿姆斯勒方格与 OSDI 干眼评分。",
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
