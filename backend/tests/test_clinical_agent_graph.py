"""Verify knowledge retriever, dual-role clinical LangGraph, and runtime compatibility."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cloud_agent.graph import build_clinical_agent_graph, invoke_clinical_agent_graph
from backend.hospital_system import CLOUD_DEMO_PHONE, HospitalSystemStore
from cloud_agent.knowledge_retriever import load_knowledge_entries, retrieve_knowledge


class KnowledgeAndGraphTests(unittest.TestCase):
    def test_knowledge_retriever_loads_all_sections_and_ranks_relevant_entries(self):
        entries = load_knowledge_entries()
        self.assertGreaterEqual(len(entries), 21)
        codes = {e["code"] for e in entries}
        self.assertIn("SRC_NEI_RD_URGENT", codes)
        self.assertIn("SRC_POP_GLAUCOMA", codes)
        self.assertIn("SRC_DICT_LS", codes)

        urgent = retrieve_knowledge(query="突然眼前黑影和闪光", role="patient", urgent=True, top_k=3)
        self.assertEqual(urgent[0]["code"], "SRC_NEI_RD_URGENT")

        glaucoma = retrieve_knowledge(query="青光眼怎么发生的", role="patient", intent="knowledge_education", top_k=2)
        self.assertEqual(glaucoma[0]["code"], "SRC_POP_GLAUCOMA")

        ls_doc = retrieve_knowledge(query="激光瘢痕怎么解释", label_codes=["LS"], role="doctor", top_k=2)
        self.assertEqual(ls_doc[0]["code"], "SRC_DICT_LS")

    def test_dual_role_graph_routes_urgent_symptoms_reports_and_education(self):
        with TemporaryDirectory() as tmp:
            store = HospitalSystemStore(Path(tmp) / "hospital", seed_pending_images=False)
            try:
                calls: list[dict] = []

                def fake_llm(**kwargs):
                    calls.append(kwargs)
                    if kwargs["intent"] == "symptom_care":
                        return "就诊时请带上既往糖尿病用药和眼底历史记录，便于急诊大夫对照排查。"
                    if kwargs["intent"] == "knowledge_education":
                        return "豹纹状眼底主要是眼轴较长或脉络膜纹理透见，不是发炎，每年定期检查即可 [SRC_POP_CHECKUP_CALM]。"
                    return "结合病史，请于面诊时一并核对糖化血红蛋白控制情况。"

                graph = build_clinical_agent_graph(store, llm_generate=fake_llm, include_report_link=False)

                # 1. Standalone demo compatibility (no context)
                bind_demo = invoke_clinical_agent_graph(
                    graph, role="patient", query=CLOUD_DEMO_PHONE, session_id="s1", context=None,
                )
                self.assertTrue(bind_demo["bound"])
                self.assertGreaterEqual(len(bind_demo["agent_trace"]), 3)

                rep_demo = invoke_clinical_agent_graph(
                    graph, role="patient", query="帮我看左眼最新报告", session_id="s1", context=None,
                )
                self.assertTrue(rep_demo["bound"])
                self.assertEqual(rep_demo["eye"], "left")
                self.assertEqual(rep_demo["intent"], "report_analysis")

                # 2. Bridged context: urgent symptom overrides other cues
                urgent = invoke_clinical_agent_graph(
                    graph,
                    role="patient",
                    query="我突然眼前有很多黑影飘还有闪光感，帮我看报告",
                    context={
                        "bound": True,
                        "patient_profile": {"age": 62, "gender": "男", "chronic_history": "2型糖尿病8年", "eye_history": ""},
                        "history_summaries": ["左眼最近记录(2026-11-01)：糖网2级"],
                    },
                )
                self.assertTrue(urgent["urgent_detected"])
                self.assertEqual(urgent["intent"], "symptom_care")
                self.assertIn("急诊", urgent["reply"])
                self.assertEqual(urgent["citations"][0]["code"], "SRC_NEI_RD_URGENT")

                # 3. Education query uses knowledge base + LLM
                edu = invoke_clinical_agent_graph(
                    graph,
                    role="patient",
                    query="体检报告写了豹纹状眼底是什么意思",
                    context={"bound": True, "patient_profile": {"age": 35, "gender": "女", "chronic_history": "", "eye_history": ""}},
                )
                self.assertEqual(edu["intent"], "knowledge_education")
                self.assertIn("豹纹状眼底", edu["reply"])
                self.assertEqual(edu["llm_status"], "generated")

                # 4. Doctor bridged report analysis
                doc_rep = invoke_clinical_agent_graph(
                    graph,
                    role="doctor",
                    query="辅助分析左眼",
                    context={
                        "bound": True,
                        "patient_profile": {"age": 62, "gender": "男", "chronic_history": "2型糖尿病8年", "eye_history": ""},
                        "active_report": {
                            "eye": "left",
                            "has_image": True,
                            "has_new_image": False,
                            "dr_grade": 2,
                            "reached_labels": ["DR"],
                            "lesion_names": ["硬性渗出"],
                            "care_priority": "scheduled_ophthalmology",
                            "priority_label": "限期专科复核",
                            "followup_time": "2 周至 1 个月内复核",
                            "clinical_decision": {"level": "L3", "title": "限期专科复核", "trigger_items": [{"code": "DR2", "name": "中度非增殖性糖网"}]},
                            "clinical_review_primary": "中度非增殖性糖网线索。",
                            "references": ["SRC_DR_GUIDELINE_2024"],
                        },
                    },
                )
                self.assertEqual(doc_rep["role"], "doctor")
                self.assertEqual(doc_rep["clinical_level"], "L3")
                self.assertIn("DR 2 级", doc_rep["reply"])
                self.assertIn("临床复核补充分析", doc_rep["reply"])
                self.assertTrue(calls)
            finally:
                store.close()

    def test_strict_role_isolation_and_dual_view_shared_entries(self):
        # Patient science/inquiry never receives doctor-only entries
        pat_glc = retrieve_knowledge(query="青光眼怎么发生", role="patient", intent="knowledge_education", top_k=5)
        self.assertTrue(pat_glc)
        self.assertTrue(all(e["audience"] in {"patient", "both"} for e in pat_glc))
        self.assertEqual(pat_glc[0]["code"], "SRC_POP_GLAUCOMA")

        pat_cat = retrieve_knowledge(query="白内障滴眼药水能治好吗", role="patient", intent="knowledge_education", top_k=3)
        self.assertEqual(pat_cat[0]["code"], "SRC_POP_CATARACT")

        # Doctor authoritative Q&A never receives patient-only pop-science or inquiry entries
        doc_glc = retrieve_knowledge(query="青光眼高杯盘比如何鉴别，规范检查组合是什么", role="doctor", intent="knowledge_education", top_k=5)
        self.assertTrue(doc_glc)
        self.assertTrue(all(e["audience"] in {"doctor", "both"} for e in doc_glc))
        self.assertFalse(any(e["code"].startswith(("SRC_POP_", "SRC_INQ_")) for e in doc_glc))
        self.assertTrue(any(e["code"] == "SRC_DOC_GLAUCOMA_GUIDELINE" and e["authority"] for e in doc_glc))

        doc_dr = retrieve_knowledge(query="重度NPDR 4-2-1规则与DME的OCT评估", role="doctor", intent="knowledge_education", top_k=3)
        self.assertTrue(any(e["code"] == "SRC_DOC_DR_DME_GUIDELINE" for e in doc_dr))

        doc_dry = retrieve_knowledge(query="干眼症OSDI与FBUT诊断标准", role="doctor", intent="knowledge_education", top_k=3)
        self.assertEqual(doc_dry[0]["code"], "SRC_DOC_DRY_EYE_ANTERIOR_GUIDELINE")

        # Shared safety red-line entry renders role-specific content
        pat_urgent = retrieve_knowledge(query="突发黑影闪光", role="patient", urgent=True, top_k=2)[0]
        doc_urgent = retrieve_knowledge(query="突发黑影闪光", role="doctor", urgent=True, top_k=2)[0]
        self.assertEqual(pat_urgent["code"], "SRC_NEI_RD_URGENT")
        self.assertEqual(doc_urgent["code"], "SRC_NEI_RD_URGENT")
        self.assertNotEqual(pat_urgent["excerpt"], doc_urgent["excerpt"])
        self.assertIn("家人", pat_urgent["excerpt"])
        self.assertIn("RRD", doc_urgent["excerpt"])

    def test_patient_multi_turn_smart_inquiry_and_doctor_authoritative_qa(self):
        with TemporaryDirectory() as tmp:
            store = HospitalSystemStore(Path(tmp) / "hospital", seed_pending_images=False)
            try:
                graph = build_clinical_agent_graph(store, llm_generate=None, include_report_link=False)

                # Turn 1: initial non-urgent distortion complaint -> returns interactive inquiry card WITHOUT premature conclusion
                turn1 = invoke_clinical_agent_graph(
                    graph,
                    role="patient",
                    query="我最近看门框和直线觉得有点发弯，需要去医院查什么呀？",
                    context={"bound": True, "patient_profile": {"age": 56, "gender": "女", "chronic_history": "高血压5年", "eye_history": ""}},
                )
                self.assertEqual(turn1["intent"], "symptom_care")
                self.assertFalse(turn1["urgent_detected"])
                self.assertTrue(turn1.get("needs_followup"))
                card = turn1.get("inquiry_card")
                self.assertIsNotNone(card)
                self.assertEqual(card["type"], "inquiry_card")
                self.assertEqual(card["topic"], "distortion")
                self.assertEqual(len(card["questions"]), 3)
                self.assertNotIn("建议挂号", turn1["reply"])
                self.assertNotIn("眼底病专科", turn1["reply"])
                self.assertNotIn("[SRC_", turn1["reply"])
                self.assertTrue(any(c["code"] == "SRC_INQ_DISTORTION" for c in turn1["citations"]))

                # Turn 2: submitting chosen options -> ONE comprehensive plain-Chinese answer, zero English jargon
                turn2 = invoke_clinical_agent_graph(
                    graph,
                    role="patient",
                    query="已补充问诊信息：受累眼别：右眼；持续时间：一两周左右；近期情况：有糖尿病、高血压或高度近视。",
                    context={
                        "bound": True,
                        "patient_profile": {"age": 56, "gender": "女", "chronic_history": "高血压5年", "eye_history": ""},
                        "conversation_history": [
                            {"role": "user", "content": "我最近看门框和直线觉得有点发弯，需要去医院查什么呀？"},
                            {"role": "assistant", "content": turn1["reply"]},
                        ],
                    },
                )
                self.assertEqual(turn2["intent"], "symptom_care")
                self.assertFalse(turn2.get("needs_followup"))
                self.assertIsNone(turn2.get("inquiry_card"))
                self.assertIn("眼底病专科", turn2["reply"])
                self.assertIn("黄斑断层扫描", turn2["reply"])
                self.assertIn("安全提醒", turn2["reply"])
                for forbidden_en in ("OCT", "BUT", "OSDI", "SRC_", "AI", "ABNORMAL", "OPTIC_DISC_CUPPING", "glaucoma"):
                    self.assertNotIn(forbidden_en, turn2["reply"])
                self.assertTrue(any(c["code"] == "SRC_INQ_DISTORTION" for c in turn2["citations"]))

                # Turn 2 red-flag choice -> immediately overrides with emergency ophthalmology guidance
                turn2_urgent = invoke_clinical_agent_graph(
                    graph,
                    role="patient",
                    query="已补充问诊信息：受累眼别：右眼；近期情况：伴随突然出现大量黑影、闪光或视力骤降。",
                    context={
                        "bound": True,
                        "conversation_history": [
                            {"role": "user", "content": "我最近看门框和直线觉得有点发弯，需要去医院查什么呀？"},
                            {"role": "assistant", "content": turn1["reply"]},
                        ],
                    },
                )
                self.assertTrue(turn2_urgent["urgent_detected"])
                self.assertFalse(turn2_urgent.get("needs_followup"))
                self.assertIn("眼科急诊", turn2_urgent["reply"])

                # Doctor authoritative guideline Q&A while viewing an active report
                doc_qa = invoke_clinical_agent_graph(
                    graph,
                    role="doctor",
                    query="请依据指南说明重度 NPDR 的 4-2-1 判定标准与 DME 的 OCT 评估路径",
                    context={
                        "bound": True,
                        "patient_profile": {"age": 62, "gender": "男", "chronic_history": "2型糖尿病8年", "eye_history": ""},
                        "active_report": {"eye": "left", "has_image": True, "dr_grade": 2},
                    },
                )
                self.assertEqual(doc_qa["intent"], "knowledge_education")
                self.assertIn("SRC_DOC_DR_DME_GUIDELINE", doc_qa["reply"])
                self.assertIn("出处：", doc_qa["reply"])
                self.assertFalse(any(c["code"].startswith(("SRC_POP_", "SRC_INQ_")) for c in doc_qa["citations"]))
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
