"""Unit tests for derived optic disc geometry, lesion burden, and extended ophthalmic insights."""
from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app import create_app
from backend.clinical.extended_metrics import (
    build_extended_ophthalmic_insights,
    compute_lesion_burden,
    compute_optic_disc_metrics,
)
from backend.hospital_system import CLOUD_DEMO_PHONE
from backend.settings import Settings
from backend.tests.test_clinical_workflow import SequencedEngine


def _encode_mask(draw_fn) -> dict:
    img = Image.new("L", (512, 512), 0)
    draw = ImageDraw.Draw(img)
    draw_fn(draw)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    payload = buf.getvalue()
    return {
        "encoding": "base64",
        "media_type": "image/png",
        "width": 512,
        "height": 512,
        "foreground_value": 255,
        "background_value": 0,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "data": base64.b64encode(payload).decode("ascii"),
    }


def _make_disc_screening(*, cup_radius: int, quality_label: str = "Good", good_score: float = 0.92, dr_grade: int = 0) -> dict:
    disc_art = _encode_mask(lambda d: d.ellipse((156, 156, 355, 355), fill=255))  # diameter=200
    cup_art = _encode_mask(lambda d: d.ellipse((256 - cup_radius, 256 - cup_radius, 255 + cup_radius, 255 + cup_radius), fill=255))
    return {
        "results": {
            "quality": {
                "status": "completed",
                "output": {
                    "predicted_label": quality_label,
                    "scores": {"Good": good_score, "Usable": max(0.0, 1.0 - good_score), "Reject": 0.0},
                },
            },
            "disc_cup_segmentation": {
                "status": "completed",
                "output": {
                    "mask_artifacts": {
                        "optic_disc": disc_art,
                        "optic_cup": cup_art,
                    }
                },
            },
        },
        "report_summary": {
            "dr_severity": {"status": "completed", "grade": dr_grade},
            "five_label_screening": {"items": []},
            "eleven_label_screening": {"items": []},
            "glaucoma_screening": {"items": []},
        },
    }


class ExtendedMetricsTests(unittest.TestCase):
    def test_optic_disc_geometry_and_bilateral_asymmetry(self):
        left_scr = _make_disc_screening(cup_radius=70)   # 140 / 200 = 0.70
        right_scr = _make_disc_screening(cup_radius=40)  # 80 / 200 = 0.40

        left_disc = compute_optic_disc_metrics(left_scr)
        self.assertIsNotNone(left_disc)
        self.assertAlmostEqual(left_disc["vcdr"], 0.70, delta=0.02)
        self.assertAlmostEqual(left_disc["hcdr"], 0.70, delta=0.02)
        self.assertEqual(left_disc["level"], "high")

        insights = build_extended_ophthalmic_insights(
            left_scr,
            patient_profile={"age": 65, "chronic_history": "高血压5年"},
            eye="left",
            contralateral_screening=right_scr,
        )
        self.assertTrue(insights["optic_disc"]["asymmetry_alert"])
        self.assertGreaterEqual(insights["optic_disc"]["inter_eye_vcdr_diff"], 0.25)
        self.assertEqual(insights["systemic_vascular"]["level"], "moderate")

    def test_lesion_burden_quadrant_counting_and_421_hint(self):
        size = (400, 400)
        he_mask = Image.new("L", size, 0)
        draw = ImageDraw.Draw(he_mask)
        # Draw significant lesions in all 4 quadrants
        for cx, cy in ((80, 80), (300, 80), (80, 300), (300, 300)):
            draw.rectangle((cx - 10, cy - 10, cx + 10, cy + 10), fill=255)
        ex_mask = Image.new("L", size, 0)
        ImageDraw.Draw(ex_mask).rectangle((20, 20, 40, 40), fill=255)
        empty = Image.new("L", size, 0)

        burden = compute_lesion_burden({"MA": empty, "HE": he_mask, "EX": ex_mask, "SE": empty})
        self.assertTrue(burden["available"])
        self.assertEqual(burden["active_types_count"], 2)
        items = {it["code"]: it for it in burden["items"]}
        self.assertEqual(items["HE"]["quadrants"], 4)
        self.assertEqual(items["EX"]["quadrants"], 1)
        self.assertIsNotNone(burden["four_two_one_hint"])

    def test_cataract_suspect_for_older_patient_with_low_media_clarity(self):
        scr = _make_disc_screening(cup_radius=40, quality_label="Usable", good_score=0.30, dr_grade=0)
        insights = build_extended_ophthalmic_insights(
            scr,
            patient_profile={"age": 68, "chronic_history": "无"},
            eye="right",
        )
        self.assertEqual(insights["media_clarity"]["status"], "cataract_suspect")
        self.assertIsNotNone(insights["media_clarity"]["clarity_score"])

    def test_report_detail_endpoint_exposes_extended_findings(self):
        with TemporaryDirectory() as tmp:
            settings = Settings(api_key="test-ext-metrics-secret-key-32bytes", hospital_root=Path(tmp) / "hospital")
            app = create_app(settings, engine=SequencedEngine())
            with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as client:
                ov = client.get(f"/v1/his/patients/{CLOUD_DEMO_PHONE}").json()
                reports = ov.get("reports") or []
                self.assertTrue(reports)
                rep_id = reports[0]["report_id"]
                det = client.get(f"/v1/his/reports/{rep_id}")
                self.assertEqual(det.status_code, 200)
                report_obj = det.json()["report"]
                self.assertIn("extended_findings", report_obj)
                ext = report_obj["extended_findings"]
                self.assertIn("media_clarity", ext)
                self.assertIn("systemic_vascular", ext)
                self.assertIn("macula_myopia", ext)


if __name__ == "__main__":
    unittest.main()
