"""Unit & integration tests for rich-media search, agent knowledge curation, and live Knowledge Hub APIs."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.settings import Settings
from backend.tests.test_clinical_workflow import SequencedEngine
from cloud_agent.knowledge_retriever import retrieve_knowledge
from cloud_agent.media_tools import (
    _is_ophthalmic_relevant,
    build_care_checklist_card,
    build_ophthalmic_search_profile,
    extract_ophthalmic_topic,
    sanitize_search_query,
    search_bilibili_videos,
    search_medical_articles,
)


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.split("\n\n"):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for ln in lines:
            if ln.startswith("event:"):
                ev_name = ln[6:].strip()
            elif ln.startswith("data:"):
                data_lines.append(ln[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


class KnowledgeAndMediaTests(unittest.TestCase):
    def test_sanitize_and_topic_extraction(self):
        cleaned = sanitize_search_query("张敏 13800138001 糖网 /v1/his/reports/R1 请科普一下")
        self.assertNotIn("13800138001", cleaned)
        self.assertNotIn("/v1/his/", cleaned)

        topic_glc, kw_glc = extract_ophthalmic_topic("杯盘比有点高怎么办", label_codes=["GLC"])
        self.assertEqual(topic_glc, "glaucoma")
        self.assertIn("青光眼", kw_glc)

        topic_dry, _ = extract_ophthalmic_topic("总是眼干发痒", label_codes=[])
        self.assertEqual(topic_dry, "anterior")

    def test_conversational_search_profile_and_relevance_guard(self):
        p_dr = build_ophthalmic_search_profile("帮我看一下我左眼的最新检查报告", label_codes=["DR2"])
        self.assertEqual(p_dr["topic"], "dr")
        self.assertEqual(p_dr["lemma"], "糖尿病视网膜病变")
        self.assertNotIn("帮我看一下", p_dr["cn_article"])
        self.assertNotIn("帮我看一下", p_dr["cn_video"])

        p_glc = build_ophthalmic_search_profile("我最近觉得眼睛不太舒服", label_codes=["GLC"])
        self.assertEqual(p_glc["topic"], "glaucoma")
        self.assertEqual(p_glc["lemma"], "青光眼")
        self.assertNotIn("我最近", p_glc["cn_article"])

        p_focused = build_ophthalmic_search_profile("视网膜分支静脉阻塞抗VEGF随访", label_codes=[])
        self.assertIn("视网膜分支静脉阻塞", p_focused["cn_article"])

        self.assertFalse(_is_ophthalmic_relevant("我（汉语汉字）_百度百科", "第一人称使用", "baike.baidu.com"))
        self.assertFalse(_is_ophthalmic_relevant("我的世界：移动版 - 安卓官方下载 - TapTap", "3D沙盒游戏", "taptap.cn"))
        self.assertTrue(_is_ophthalmic_relevant("糖尿病视网膜病变OCT影像评估进展", "Ophthalmology", "pubmed.ncbi.nlm.nih.gov"))
        self.assertTrue(_is_ophthalmic_relevant("High myopia fundus screening with OCT", "Retina", "pubmed.ncbi.nlm.nih.gov"))

    def test_offline_media_tools_and_checklist(self):
        videos = search_bilibili_videos("糖尿病视网膜病变怎么注意", label_codes=["DR2"], limit=2, allow_network=False)
        self.assertEqual(len(videos), 2)
        self.assertEqual(videos[0]["type"], "bilibili_video")
        self.assertTrue(videos[0]["bvid"].startswith("BV"))
        self.assertTrue(videos[0]["embed_url"].startswith("https://player.bilibili.com/"))

        articles = search_medical_articles("高杯盘比青光眼筛查", role="doctor", label_codes=["GLC"], limit=2, allow_network=False)
        self.assertTrue(len(articles) >= 1)
        self.assertEqual(articles[0]["type"], "medical_article")
        self.assertTrue(articles[0]["url"].startswith("https://"))

        patient_chk = build_care_checklist_card(
            active_report={"report_id": "R-TEST", "triage": {"priority": "urgent", "recommended_department": "眼科急诊"}},
            urgent_detected=True,
            role="patient",
        )
        self.assertIsNotNone(patient_chk)
        self.assertEqual(patient_chk["type"], "care_checklist")
        self.assertEqual(patient_chk["priority"], "urgent")
        self.assertTrue(len(patient_chk["items"]) >= 3)

        doctor_chk = build_care_checklist_card(
            active_report={"report_id": "R-DOC", "triage": {"priority": "routine", "recommended_department": "眼底病专科"}},
            urgent_detected=False,
            role="doctor",
        )
        self.assertIsNotNone(doctor_chk)
        self.assertEqual(doctor_chk["type"], "care_checklist")

    def test_knowledge_hub_curation_publish_retrieval_and_delete(self):
        with TemporaryDirectory() as tmp:
            settings = Settings(api_key="test-kb-secret-key-32bytes-length", hospital_root=Path(tmp) / "hospital")
            app = create_app(settings, engine=SequencedEngine())

            # Non-loopback host must be blocked from writing/curating custom entries
            with TestClient(app, base_url="http://example.com") as remote_client:
                res_forbidden = remote_client.post(
                    "/v1/his/knowledge",
                    json={"title": "非法写入", "patient_content": "test"},
                )
                self.assertEqual(res_forbidden.status_code, 403)

            with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
                initial = client.get("/v1/his/knowledge")
                self.assertEqual(initial.status_code, 200)
                init_data = initial.json()
                self.assertEqual(init_data["custom_count"], 0)
                self.assertGreaterEqual(init_data["total"], 15)

                # Stream autonomous agent curation (offline deterministic mode)
                curate_resp = client.post(
                    "/v1/his/knowledge/curate/stream",
                    json={"topic": "视网膜分支静脉阻塞激光与抗VEGF随访", "category": "auto", "allow_network": False},
                )
                self.assertEqual(curate_resp.status_code, 200)
                sse_events = _parse_sse_events(curate_resp.text)
                trace_steps = [payload for name, payload in sse_events if name == "trace"]
                self.assertEqual(len(trace_steps), 4)
                done_payloads = [payload for name, payload in sse_events if name == "done"]
                self.assertEqual(len(done_payloads), 1)
                draft = done_payloads[0]["draft"]
                self.assertTrue(draft["code"].startswith("SRC_AGENT_"))
                self.assertTrue(draft["patient_content"])
                self.assertTrue(draft["clinical_content"])
                self.assertTrue(draft["videos"])
                self.assertTrue(draft["articles"])

                # Save published entry
                draft["keywords"] = ["分支静脉阻塞", "抗VEGF随访"]
                save_resp = client.post("/v1/his/knowledge", json=draft)
                self.assertEqual(save_resp.status_code, 200)
                saved_entry = save_resp.json()["entry"]
                saved_code = saved_entry["code"]

                # Confirm listing updates & search hits it
                after = client.get("/v1/his/knowledge?q=分支静脉阻塞").json()
                self.assertEqual(after["custom_count"], 1)
                self.assertTrue(any(it["code"] == saved_code for it in after["items"]))

                # Confirm retriever picks custom entry for patient & doctor roles
                custom_entries = [it for it in after["items"] if it["is_custom"]]
                hits = retrieve_knowledge(query="分支静脉阻塞怎么随访", role="doctor", custom_entries=custom_entries)
                self.assertTrue(any(h["code"] == saved_code for h in hits))

                # Confirm streaming chat cites the newly published SRC_AGENT_* entry & emits media_cards
                chat_resp = client.post(
                    "/v1/his/portal/chat/stream",
                    json={
                        "role": "patient",
                        "backend": "local",
                        "query": "分支静脉阻塞与抗VEGF随访要注意什么？",
                    },
                )
                self.assertEqual(chat_resp.status_code, 200)
                chat_events = _parse_sse_events(chat_resp.text)
                done_chat = [payload for name, payload in chat_events if name == "done"][-1]
                citation_codes = {c["code"] for c in done_chat.get("citations") or []}
                self.assertIn(saved_code, citation_codes)
                self.assertTrue(done_chat.get("media_cards"))

                # Built-in entries cannot be deleted
                del_builtin = client.delete("/v1/his/knowledge/SRC_DR_GUIDELINE_2024")
                self.assertEqual(del_builtin.status_code, 400)

                # Custom entry deletes cleanly
                del_custom = client.delete(f"/v1/his/knowledge/{saved_code}")
                self.assertEqual(del_custom.status_code, 200)
                self.assertTrue(del_custom.json()["deleted"])


if __name__ == "__main__":
    unittest.main()
