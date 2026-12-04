"""Verify knowledge retriever, dual-role clinical LangGraph, and runtime compatibility."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from inference.clinical_agent_graph import build_clinical_agent_graph, invoke_clinical_agent_graph
from inference.hospital_system import CLOUD_DEMO_PHONE, HospitalSystemStore
from inference.knowledge_retriever import load_knowledge_entries, retrieve_knowledge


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


if __name__ == "__main__":
    unittest.main()
