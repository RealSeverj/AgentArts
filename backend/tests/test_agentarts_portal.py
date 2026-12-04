"""Verify local-to-cloud sanitized bridge, dual-role routing, and AgentArts client behavior."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.agentarts_client import AgentArtsPortalClient
from backend.app import create_app
from backend.hospital_system import CLOUD_DEMO_PHONE
from backend.settings import Settings
from backend.vision.visual_report import LESIONS
from PIL import Image
from backend.tests.test_clinical_workflow import SequencedEngine


def _dummy_masks(image: Image.Image) -> dict:
    masks = {code: Image.new("L", image.size) for code in LESIONS}
    masks["HE"].paste(255, (10, 10, 24, 24))
    return {"masks": masks, "source_label": "测试病灶定位"}


class AgentArtsPortalTests(unittest.TestCase):
    def setUp(self):
        storage = TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        cloud = AgentArtsPortalClient(
            "https://test.cn-southwest-2.huaweicloud-agentarts.com",
            "example-agent",
            lambda **request: request["headers"],
        )
        settings = Settings(api_key="test-agentarts-portal-secret-key-32bytes", hospital_root=Path(storage.name) / "hospital")
        app = create_app(settings, engine=SequencedEngine(), cloud_chat=cloud)
        self.client = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))
        self.path = "/v1/his/portal/chat"
        self.body = {"role": "patient", "backend": "cloud", "session_id": "test-cloud"}

    def test_cloud_bridge_strips_pii_and_merges_local_reports_for_both_roles(self):
        cloud_responses = [
            (200, {
                "ok": True, "mode": "bridged", "demo": False, "bound": True,
                "intent": "overview_bind",
                "reply": "我是您的个人眼健康管家，已经帮您核对好健康档案。",
                "agent_trace": [{"agent": "A1 · 导诊与急症守门", "status": "done", "summary": "ok"}],
                "citations": [{"code": "SRC_EDU_CHRONIC_CARE", "title": "慢病护眼", "doc": "04.md"}],
                "urgent_detected": False,
                "llm_status": "not_needed",
            }),
            (200, {
                "ok": True, "mode": "bridged", "demo": False, "bound": True, "eye": "left",
                "intent": "report_analysis",
                "reply": "这次帮您看了左眼，整体需要关注。",
                "agent_trace": [{"agent": "A2 · 报告与证据解读", "status": "done", "summary": "done"}],
                "citations": [{"code": "SRC_DR_GUIDELINE_2024", "title": "糖网指南", "doc": "02.md"}],
                "urgent_detected": False,
                "llm_status": "generated",
                "report_explanation_status": "generated",
            }),
            (200, {
                "ok": True, "mode": "bridged", "demo": False, "bound": True, "eye": "left",
                "intent": "report_analysis",
                "reply": "已为您调阅最新归档临床辅助报告 — 左眼（OS）。",
                "agent_trace": [{"agent": "A2 · 报告与证据解读", "status": "done", "summary": "doctor"}],
                "citations": [{"code": "SRC_DR_GUIDELINE_2024", "title": "糖网指南", "doc": "02.md"}],
                "urgent_detected": False,
                "llm_status": "generated",
            }),
        ]
        with self.client as client, patch("backend.agentarts_client._http_json", side_effect=cloud_responses) as send, patch("backend.vision.visual_report._predict_masks", side_effect=_dummy_masks):
            cfg = client.get("/v1/his/portal/config", headers={"Origin": "http://127.0.0.1:5173"})
            self.assertEqual(cfg.status_code, 200)
            self.assertTrue(cfg.json()["cloud_available"])
            self.assertEqual(cfg.json()["default_backend"], "cloud")
            root_page = client.get("/")
            if root_page.status_code == 200:
                self.assertIn('<div id="app"></div>', root_page.text)
                for spa_path in ("/patient", "/doctor", "/imaging"):
                    self.assertEqual(client.get(spa_path).status_code, 200)

            ov = client.get(f"/v1/his/patients/{CLOUD_DEMO_PHONE}").json()
            if ov.get("reports"):
                rep_id = ov["reports"][0]["report_id"]
                det = client.get(f"/v1/his/reports/{rep_id}")
                self.assertEqual(det.status_code, 200)
                self.assertEqual(det.json()["report"]["report_id"], rep_id)

            bound = client.post(
                self.path,
                json={**self.body, "action": "bind", "query": f"张建国 {CLOUD_DEMO_PHONE}"},
            )
            self.assertEqual(bound.status_code, 200)
            b_json = bound.json()
            self.assertTrue(b_json["bound"])
            self.assertEqual(b_json["backend"], "cloud")
            self.assertIn("张建国", b_json["reply"])
            self.assertIsNotNone(b_json["overview"])

            report = client.post(
                self.path,
                json={
                    **self.body,
                    "action": "report_or_diagnose",
                    "eye": "left",
                    "phone": CLOUD_DEMO_PHONE,
                    "query": "张建国想看左眼最新报告",
                },
            )
            self.assertEqual(report.status_code, 200)
            r_json = report.json()
            self.assertEqual(r_json["report_explanation_status"], "generated")
            self.assertEqual(r_json["backend"], "cloud")
            self.assertTrue(r_json["patient_report_url"])
            self.assertIn(r_json["patient_report_url"], r_json["reply"])
            self.assertTrue(r_json["citations"])
            self.assertTrue(r_json["agent_trace"])

            doctor = client.post(
                self.path,
                json={
                    "role": "doctor",
                    "backend": "cloud",
                    "session_id": "test-doc",
                    "phone": CLOUD_DEMO_PHONE,
                    "action": "report_or_diagnose",
                    "eye": "left",
                    "query": f"请辅助分析张建国（{CLOUD_DEMO_PHONE}）左眼结果",
                },
                headers={"Origin": "http://localhost:5173"},
            )
            self.assertEqual(doctor.status_code, 200)
            d_json = doctor.json()
            self.assertEqual(d_json["role"], "doctor")
            self.assertEqual(d_json["backend"], "cloud")
            self.assertIn("张建国", d_json["reply"])
            self.assertTrue(d_json["doctor_report_url"])
            self.assertIn(d_json["doctor_report_url"], d_json["reply"])

            # Verify zero PII leaked in any outbound cloud payload
            for call in send.call_args_list:
                serialized = json.dumps(call.kwargs["payload"], ensure_ascii=False)
                self.assertNotIn("张建国", serialized)
                self.assertNotIn(CLOUD_DEMO_PHONE, serialized)
                self.assertNotIn("http://", serialized)
                self.assertIn("context", call.kwargs["payload"])

    def test_cloud_denies_nonlocal_requests_and_reports_upstream_failure(self):
        with self.client as client, patch("backend.agentarts_client._http_json", return_value=(503, {})) as send:
            bind = {**self.body, "action": "bind", "query": CLOUD_DEMO_PHONE}
            denied = client.post(self.path, json=bind, headers={"Origin": "https://example.com"})
            self.assertEqual(denied.status_code, 503)
            send.assert_not_called()

            unavailable = client.post(self.path, json=bind)
            self.assertEqual(unavailable.status_code, 502)
            self.assertIn("AgentArts", unavailable.json()["reply"])
            send.assert_called_once()

    def test_stream_endpoint_emits_trace_delta_and_done_events(self):
        with self.client as client:
            resp = client.post(
                "/v1/his/portal/chat/stream",
                json={
                    "role": "patient",
                    "backend": "local",
                    "session_id": "test-stream",
                    "phone": CLOUD_DEMO_PHONE,
                    "action": "education",
                    "query": "青光眼怎么发生的",
                },
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn("text/event-stream", resp.headers.get("content-type", ""))
            body = resp.text
            self.assertIn("event: trace", body)
            self.assertIn("event: delta", body)
            self.assertIn("event: done", body)
            self.assertIn("眼压", body)

class StreamingPortalTests(unittest.TestCase):
    def test_stream_endpoint_forwards_incremental_llm_chunks(self):
        class StreamingExplainer:
            def is_available(self):
                return True

            def stream_agent_reply(self, **_kwargs):
                yield "第一段"
                yield "实时增量"
                yield "科普内容。"

            def generate_agent_reply(self, **_kwargs):
                raise AssertionError("Should prefer stream_agent_reply when streaming")

            def explain_patient(self, _decision):
                return ""

        with TemporaryDirectory() as tmp:
            settings = Settings(api_key="test-stream-secret-key-32bytes-ok", hospital_root=Path(tmp) / "hospital")
            stream_app = create_app(settings, engine=SequencedEngine(), report_explainer=StreamingExplainer())
            with TestClient(stream_app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as client:
                resp = client.post(
                    "/v1/his/portal/chat/stream",
                    json={
                        "role": "patient",
                        "backend": "local",
                        "session_id": "test-token-stream",
                        "phone": CLOUD_DEMO_PHONE,
                        "action": "education",
                        "query": "豹纹状眼底是什么意思",
                    },
                )
                self.assertEqual(resp.status_code, 200)
                deltas = []
                for block in resp.text.split("\n\n"):
                    if "event: delta" in block:
                        for line in block.splitlines():
                            if line.startswith("data:"):
                                deltas.append(json.loads(line[5:].strip())["text"])
                self.assertGreaterEqual(len(deltas), 3)
                self.assertTrue(any("第一段" in d for d in deltas))
                self.assertIn("实时增量", deltas)
                self.assertIn("科普内容。", deltas)


if __name__ == "__main__":
    unittest.main()
