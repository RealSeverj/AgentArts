"""Verify patient portal routing and the minimal AgentArts demo request."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from inference.agentarts_client import AgentArtsPortalClient
from inference.app import create_app
from inference.hospital_system import CLOUD_DEMO_PHONE
from inference.settings import Settings


class AgentArtsPortalTests(unittest.TestCase):
    def setUp(self):
        storage = TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        cloud = AgentArtsPortalClient(
            "https://test.cn-southwest-2.huaweicloud-agentarts.com", "example-agent",
            lambda **request: request["headers"],
        )
        settings = Settings(hospital_root=Path(storage.name) / "hospital")
        app = create_app(settings, cloud_chat=cloud)
        self.client = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))
        self.path = "/v1/his/portal/chat"
        self.body = {"role": "patient", "backend": "cloud", "session_id": "test-cloud"}

    def test_cloud_bind_and_report_only_send_demo_commands(self):
        cloud_responses = [
            (200, {"ok": True, "demo": True, "bound": True, "message": "已绑定演示档案。"}),
            (200, {"ok": True, "demo": True, "bound": True, "eye": "left",
                   "reply": "云端报告解读。", "report_explanation_status": "generated"}),
        ]
        with self.client as client, patch("inference.agentarts_client._http_json", side_effect=cloud_responses) as send:
            portal = client.get("/v1/demo").text
            self.assertIn('<option value="local">本地</option>', portal)
            self.assertIn('<option value="cloud">云端演示</option>', portal)
            bound = client.post(self.path, json={
                **self.body, "action": "bind", "query": f"测试姓名 {CLOUD_DEMO_PHONE}",
            })
            self.assertEqual(bound.status_code, 200)
            self.assertTrue(bound.json()["bound"])
            report = client.post(self.path, json={
                **self.body, "action": "report_or_diagnose", "eye": "left",
                "phone": "13900139010", "query": "请查看报告。测试姓名和病史。",
            })
            self.assertEqual(report.status_code, 200)
            self.assertEqual(report.json()["report_explanation_status"], "generated")
            self.assertEqual(report.json()["backend"], "cloud")
            self.assertNotIn("overview", report.json())
            self.assertNotIn("patient_report_url", report.json())
            self.assertEqual(
                [call.kwargs["payload"] for call in send.call_args_list],
                [{"message": CLOUD_DEMO_PHONE}, {"message": "帮我看左眼最新报告"}],
            )
            self.assertEqual(
                [call.kwargs["headers"]["x-hw-agentarts-session-id"] for call in send.call_args_list],
                ["test-cloud", "test-cloud"],
            )
            local = client.post(self.path, json={"role": "patient", "action": "bind", "session_id": "test-local"})
            self.assertFalse(local.json()["bound"])
            self.assertEqual(send.call_count, 2)

    def test_cloud_denies_nonlocal_requests_and_reports_upstream_failure(self):
        with self.client as client, patch("inference.agentarts_client._http_json", return_value=(503, {})) as send:
            bind = {**self.body, "action": "bind", "query": CLOUD_DEMO_PHONE}
            denied = client.post(self.path, json=bind, headers={"Origin": "https://example.com"})
            self.assertEqual(denied.status_code, 503)
            invalid = client.post(self.path, json={**bind, "query": "13900139010"})
            self.assertEqual(invalid.status_code, 422)
            doctor = client.post(self.path, json={**bind, "role": "doctor"})
            self.assertEqual(doctor.status_code, 422)
            send.assert_not_called()

            unavailable = client.post(self.path, json=bind)
            self.assertEqual(unavailable.status_code, 502)
            self.assertIn("云端演示", unavailable.json()["reply"])
            send.assert_called_once()


if __name__ == "__main__":
    unittest.main()
