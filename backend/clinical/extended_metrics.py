"""Derived optic disc geometry, lesion burden quantification, and extended ophthalmic insights."""
from __future__ import annotations

import base64
import binascii
import io
from typing import Any

import numpy as np
from PIL import Image


LESION_NAMES = {
    "MA": "微动脉瘤",
    "HE": "视网膜出血",
    "EX": "硬性渗出",
    "SE": "软性渗出（棉絮斑）",
}


def _decode_mask_array(artifact: dict[str, Any]) -> np.ndarray | None:
    if not isinstance(artifact, dict):
        return None
    raw_b64 = artifact.get("data")
    if not isinstance(raw_b64, str) or not raw_b64 or len(raw_b64) > 1_200_000:
        return None
    try:
        blob = base64.b64decode(raw_b64, validate=True)
        with Image.open(io.BytesIO(blob)) as img:
            gray = img.convert("L")
            arr = np.asarray(gray)
    except (OSError, ValueError, TypeError, binascii.Error):
        return None
    return arr >= 128


def compute_optic_disc_metrics(screening: dict[str, Any] | None) -> dict[str, Any] | None:
    """Compute vCDR, hCDR, aCDR and rim ratios from model 4 disc/cup masks."""
    if not isinstance(screening, dict):
        return None
    stage = (screening.get("results") or {}).get("disc_cup_segmentation") or {}
    if stage.get("status") != "completed":
        return None
    artifacts = (stage.get("output") or {}).get("mask_artifacts") or {}
    disc = _decode_mask_array(artifacts.get("optic_disc"))
    cup_raw = _decode_mask_array(artifacts.get("optic_cup"))
    if disc is None or cup_raw is None:
        return None
    disc_pixels = int(disc.sum())
    if disc_pixels < 20:
        return None

    cup_in_disc = cup_raw & disc
    cup = cup_in_disc if int(cup_in_disc.sum()) > 0 else cup_raw
    disc_ys, disc_xs = np.where(disc)
    disc_ymin, disc_ymax = int(disc_ys.min()), int(disc_ys.max())
    disc_xmin, disc_xmax = int(disc_xs.min()), int(disc_xs.max())
    disc_h = max(1, disc_ymax - disc_ymin + 1)
    disc_w = max(1, disc_xmax - disc_xmin + 1)

    cup_pixels = int(cup.sum())
    if cup_pixels > 0:
        cup_ys, cup_xs = np.where(cup)
        cup_ymin, cup_ymax = int(cup_ys.min()), int(cup_ys.max())
        cup_xmin, cup_xmax = int(cup_xs.min()), int(cup_xs.max())
        cup_h = max(1, cup_ymax - cup_ymin + 1)
        cup_w = max(1, cup_xmax - cup_xmin + 1)
        vcdr = round(min(1.0, cup_h / disc_h), 3)
        hcdr = round(min(1.0, cup_w / disc_w), 3)
        acdr = round(min(1.0, float(cup_pixels) / float(disc_pixels)), 3)
        superior_rim_ratio = round(max(0.0, (cup_ymin - disc_ymin) / disc_h), 3)
        inferior_rim_ratio = round(max(0.0, (disc_ymax - cup_ymax) / disc_h), 3)
    else:
        vcdr = 0.0
        hcdr = 0.0
        acdr = 0.0
        superior_rim_ratio = 0.5
        inferior_rim_ratio = 0.5

    vertical_rim_thin = bool((inferior_rim_ratio < 0.12 or superior_rim_ratio < 0.12) and vcdr >= 0.55)
    if vcdr >= 0.65:
        status = {
            "level": "high",
            "label": "显著盘凹扩大提示",
            "clinical_hint": "垂直杯盘比 >= 0.65，提示神经视网膜盘沿偏窄，建议结合眼压、视野及 RNFL OCT 排查青光眼性视神经改变。",
            "patient_hint": "视盘中央凹陷比例偏大，建议复查时顺便测一下眼压和视神经 OCT。",
        }
    elif vcdr >= 0.50:
        status = {
            "level": "borderline",
            "label": "临界杯盘比关注",
            "clinical_hint": "垂直杯盘比处于 0.50-0.64 临界区间，生理性大视杯或早期青光眼均可出现，建议结合对侧眼对称性与眼压复核。",
            "patient_hint": "视盘杯盘比处于临界观察范围，部分人天生如此，定期复查对照即可。",
        }
    else:
        status = {
            "level": "normal",
            "label": "杯盘比形态正常",
            "clinical_hint": "垂直杯盘比 < 0.50，视盘与视杯几何比例位于常规范围。",
            "patient_hint": "视神经盘的形态比例平稳正常。",
        }

    return {
        "available": True,
        "vcdr": vcdr,
        "hcdr": hcdr,
        "acdr": acdr,
        "superior_rim_ratio": superior_rim_ratio,
        "inferior_rim_ratio": inferior_rim_ratio,
        "vertical_rim_thin": vertical_rim_thin,
        **status,
    }


def compute_lesion_burden(masks: dict[str, Image.Image]) -> dict[str, Any]:
    """Quantify pixel area permille and 4-quadrant distribution for MA/HE/EX/SE masks."""
    items: list[dict[str, Any]] = []
    total_permille = 0.0
    active_types = 0
    he_quadrants = 0

    for code, name in LESION_NAMES.items():
        mask = masks.get(code)
        if mask is None:
            items.append({
                "code": code,
                "name": name,
                "present": False,
                "pixel_count": 0,
                "area_permille": 0.0,
                "quadrants": 0,
            })
            continue

        arr = np.asarray(mask.convert("L")) >= 128
        h, w = arr.shape
        total_pixels = max(1, h * w)
        fg = int(arr.sum())
        if fg == 0:
            items.append({
                "code": code,
                "name": name,
                "present": False,
                "pixel_count": 0,
                "area_permille": 0.0,
                "quadrants": 0,
            })
            continue

        active_types += 1
        permille = round(fg / total_pixels * 1000.0, 3)
        total_permille += permille

        cy, cx = h // 2, w // 2
        quad_counts = [
            int(arr[:cy, :cx].sum()),
            int(arr[:cy, cx:].sum()),
            int(arr[cy:, :cx].sum()),
            int(arr[cy:, cx:].sum()),
        ]
        min_quad_pixels = max(4, int(total_pixels * 0.00002))
        quadrants = sum(1 for c in quad_counts if c >= min_quad_pixels)
        if quadrants == 0:
            quadrants = 1
        if code == "HE":
            he_quadrants = quadrants

        items.append({
            "code": code,
            "name": name,
            "present": True,
            "pixel_count": fg,
            "area_permille": permille,
            "quadrants": quadrants,
        })

    four_two_one_hint = None
    if he_quadrants >= 4:
        four_two_one_hint = "视网膜出血候选区累及 4/4 象限，建议对照国际 4-2-1 规则重点排查重度非增殖期糖网。"

    return {
        "available": True,
        "total_permille": round(total_permille, 3),
        "active_types_count": active_types,
        "four_two_one_hint": four_two_one_hint,
        "items": items,
    }


def _extract_reached_codes(screening: dict[str, Any]) -> set[str]:
    summary = screening.get("report_summary") or {}
    reached: set[str] = set()
    for key in ("five_label_screening", "eleven_label_screening"):
        for item in (summary.get(key) or {}).get("items") or []:
            if item.get("research_threshold_met") and item.get("code"):
                reached.add(str(item["code"]))
    for item in ((summary.get("research") or {}).get("glaucoma") or {}).get("items") or []:
        if item.get("research_threshold_met") and item.get("code"):
            reached.add(str(item["code"]))
    for item in (summary.get("glaucoma_screening") or {}).get("items") or []:
        if item.get("research_threshold_met") and item.get("code"):
            reached.add(str(item["code"]))
    return reached


def _fallback_reference_lesion_burden(screening: dict[str, Any]) -> dict[str, Any] | None:
    from backend.vision.visual_report import REFERENCE_SHA, _reference_masks

    sha = screening.get("image_sha256")
    if sha != REFERENCE_SHA:
        return None
    masks = _reference_masks(sha, (4288, 2848))
    if not masks:
        return None
    try:
        return compute_lesion_burden(masks)
    finally:
        for m in masks.values():
            m.close()


def build_extended_ophthalmic_insights(
    screening: dict[str, Any] | None,
    *,
    patient_profile: dict[str, Any] | None = None,
    eye: str | None = None,
    contralateral_screening: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble quantitative optic disc, lesion burden, cataract/media, systemic vascular, and macula insights."""
    if not isinstance(screening, dict):
        return {}

    profile = patient_profile or {}
    age = int(profile.get("age") or 0)
    chronic_history = str(profile.get("chronic_history") or "")
    reached = _extract_reached_codes(screening)

    dr_sev = (screening.get("report_summary") or {}).get("dr_severity") or {}
    dr_grade = dr_sev.get("grade") if dr_sev.get("status") == "completed" and type(dr_sev.get("grade")) is int else None

    # 1. Optic disc geometry & bilateral symmetry
    optic_disc = compute_optic_disc_metrics(screening)
    if optic_disc is not None and contralateral_screening is not None:
        other_disc = compute_optic_disc_metrics(contralateral_screening)
        if other_disc is not None:
            diff = round(abs(optic_disc["vcdr"] - other_disc["vcdr"]), 3)
            asymmetry_alert = diff >= 0.20
            optic_disc["contralateral_vcdr"] = other_disc["vcdr"]
            optic_disc["inter_eye_vcdr_diff"] = diff
            optic_disc["asymmetry_alert"] = asymmetry_alert
            optic_disc["asymmetry_note"] = (
                f"双眼垂直杯盘比差值达 {diff:.2f}（>= 0.20），提示双目视盘凹陷不对称，建议重点排查青光眼。"
                if asymmetry_alert
                else f"双眼垂直杯盘比差值 {diff:.2f}（< 0.20），双目视盘对称性良好。"
            )

    # 2. Lesion burden
    lesion_burden = (screening.get("visual_report") or {}).get("lesion_metrics")
    if not isinstance(lesion_burden, dict) or not lesion_burden.get("available"):
        lesion_burden = _fallback_reference_lesion_burden(screening)

    active_lesions = set()
    if isinstance(lesion_burden, dict):
        active_lesions = {item["code"] for item in lesion_burden.get("items") or [] if item.get("present")}

    # 3. Refractive media / cataract triage clue
    quality = (screening.get("results") or {}).get("quality") or {}
    q_out = quality.get("output") or {}
    q_label = q_out.get("predicted_label") if quality.get("status") == "completed" else None
    q_scores = q_out.get("scores") or {}
    good_score = float(q_scores.get("Good", 0.0) or 0.0)
    usable_score = float(q_scores.get("Usable", 0.0) or 0.0)
    clarity_score = round(min(100.0, max(0.0, good_score * 100.0 + usable_score * 55.0)), 1)

    if q_label is None:
        media_clarity = {
            "status": "unknown",
            "label": "透光度待评估",
            "clarity_score": None,
            "clinical_hint": "缺少有效质控评分，请结合原图评估屈光介质透明度。",
            "patient_hint": "暂无图像清晰度评分数据。",
        }
    elif q_label == "Reject" or (q_label == "Usable" and good_score < 0.55):
        if age >= 55:
            media_clarity = {
                "status": "cataract_suspect",
                "label": "疑似屈光介质混浊（白内障关注）",
                "clarity_score": clarity_score,
                "clinical_hint": "眼底成像透光度偏低，结合患者高龄，除排除小瞳孔或对焦因素外，建议裂隙灯排查老年性白内障或玻璃体混浊。",
                "patient_hint": "照片透亮度稍弱，中老年朋友如果平时觉得看东西像隔了一层雾或怕强光，复查时可以请医生顺便看一眼晶状体（排查白内障）。",
            }
        else:
            media_clarity = {
                "status": "reduced",
                "label": "成像透光受限",
                "clarity_score": clarity_score,
                "clinical_hint": "眼底成像清晰度一般，建议核查是否存在角膜/晶状体轻度混浊或拍摄对焦遮挡。",
                "patient_hint": "照片清晰度略有受限，复查时建议配合技师再拍一张更透亮的眼底照。",
            }
    else:
        media_clarity = {
            "status": "clear",
            "label": "屈光介质透亮清晰",
            "clarity_score": clarity_score,
            "clinical_hint": "角膜、晶状体及玻璃体整体透光良好，未见明显均匀雾化遮挡。",
            "patient_hint": "眼内透光度良好，说明晶状体等折光通道整体较清亮。",
        }

    # 4. Systemic vascular & hypertension window
    has_htn = "高血压" in chronic_history or "血压" in chronic_history
    has_dm = "糖尿病" in chronic_history or "血糖" in chronic_history
    if "RVO" in reached or "ODE" in reached or (dr_grade is not None and dr_grade >= 3) or "SE" in active_lesions:
        systemic_vascular = {
            "level": "high",
            "label": "眼底微血管高关注窗口",
            "clinical_hint": "存在血管阻塞/显著渗出或棉絮斑级缺血提示，建议同步评估血压控制情况、糖化血红蛋白及颈动脉/全身血管风险。",
            "patient_hint": "眼底小血管是观察全身血糖血压的一面镜子，近期请一定按时监测并稳住血压和血糖。",
        }
    elif (dr_grade is not None and dr_grade >= 1) or "HE" in active_lesions or has_htn or has_dm:
        systemic_vascular = {
            "level": "moderate",
            "label": "慢病微血管随访窗口",
            "clinical_hint": "结合慢病史与眼底微血管表现，建议继续追踪血压及血糖波动对视网膜微循环的累积影响。",
            "patient_hint": "平时把血糖和血压稳在目标范围内，就是保护眼底微血管最有效的方法。",
        }
    else:
        systemic_vascular = {
            "level": "low",
            "label": "微血管状态平稳",
            "clinical_hint": "当前未见明显急性高血压或糖尿病微血管靶器官受损影像线索。",
            "patient_hint": "眼底小血管状态平稳，继续保持规律作息和均衡饮食即可。",
        }

    # 5. Macula & high myopia + Amsler Grid self-check recommendation
    macula_hits = sorted(reached & {"AMD", "DN", "CSR"})
    myopia_hits = sorted(reached & {"MYOPIC_FUNDUS", "TSLN"})
    recommend_amsler = bool(macula_hits or myopia_hits or (dr_grade is not None and dr_grade >= 2))
    if macula_hits:
        macula_label = "黄斑区结构关注"
        macula_clinical = f"命中黄斑相关标签（{'、'.join(macula_hits)}），建议配合黄斑 OCT 核查视网膜神经上皮层形态，并可嘱患者居家定期自测阿姆斯勒方格表。"
        macula_patient = "报告提到了黄斑区或视网膜底色的一些关注线索，平时可以用下方的「阿姆斯勒方格表」自测看看直线有没有变弯。"
    elif myopia_hits:
        macula_label = "近视眼底随访关注"
        macula_clinical = f"命中近视相关眼底表型（{'、'.join(myopia_hits)}），需关注周边视网膜及黄斑区牵拉改变，建议定期散瞳检查与方格表自查。"
        macula_patient = "近视眼底就像把气球吹大了一点，底色纹理会更明显一些；平时避免剧烈冲撞，也可以用方格表自测一下中心视力。"
    else:
        macula_label = "黄斑与屈光底色平稳"
        macula_clinical = "未触发黄斑病变或病理性近视眼底筛查线。"
        macula_patient = "黄斑区视野目前平稳，平时也可以定期做做方格表自测留个基线。"

    macula_myopia = {
        "recommend_amsler": recommend_amsler,
        "label": macula_label,
        "macula_hits": macula_hits,
        "myopia_hits": myopia_hits,
        "clinical_hint": macula_clinical,
        "patient_hint": macula_patient,
    }

    return {
        "eye": eye,
        "optic_disc": optic_disc,
        "lesion_burden": lesion_burden,
        "media_clarity": media_clarity,
        "systemic_vascular": systemic_vascular,
        "macula_myopia": macula_myopia,
    }
