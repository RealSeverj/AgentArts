<script setup>
import { computed, nextTick, onMounted, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";
import {
  Search,
  Trash2,
  ArrowUpRight,
  CheckCircle2,
  Plus,
  Loader2,
  MessageCircleHeart,
  Stethoscope,
  BookOpen,
  ShieldCheck,
  AlertTriangle,
  RotateCcw,
  Sparkles,
  ExternalLink,
} from "lucide-vue-next";
import {
  deleteKnowledgeEntry,
  listKnowledgeEntries,
  saveKnowledgeEntry,
  streamCurateKnowledge,
  streamPortalChat,
} from "../api/portal";
import { appState } from "../composables/useAppState";
import { renderSafeMarkdown } from "../utils/safeMarkdown";
import OpticalLoader from "../components/ui/OpticalLoader.vue";
import AppCheckbox from "../components/ui/AppCheckbox.vue";
import AppSelect from "../components/ui/AppSelect.vue";
import AppButton from "../components/ui/AppButton.vue";
import RichMediaCards from "../components/ui/RichMediaCards.vue";
import InquiryCard from "../components/ui/InquiryCard.vue";
import ThinkingCapsule from "../components/ui/ThinkingCapsule.vue";
import ChatComposer from "../components/ui/ChatComposer.vue";
import EmptyState from "../components/ui/EmptyState.vue";

const route = useRoute();
const router = useRouter();

const initialLoading = ref(true);
const loadingList = ref(false);
const items = ref([]);
const customCount = ref(0);

const perspective = ref("patient"); // patient | doctor
const patientBenchMode = ref("symptom"); // symptom (智能问诊) | education (医学科普)
const activeCategory = ref("all");
const patientSubType = ref("all"); // all | 医学科普 | 智能问诊
const searchQuery = ref("");
const expandedCodes = ref({});
const overflowingCodes = ref({});
const proseRefs = {};
const confirmDeleteCode = ref("");
const deletingCode = ref("");

// Interactive workbench DOM refs
const workbenchRef = ref(null);
const patientChatScrollRef = ref(null);
const doctorChatScrollRef = ref(null);

// Separate interactive chat sessions for patient vs doctor inside Knowledge Hub
function createPatientWelcome() {
  return {
    id: "kb-p-welcome",
    who: "agent",
    text: "您好，眼睛最近有什么不舒服可以直接告诉我，或者点下面常见的问题，我们一步步帮您理清楚。",
    streaming: false,
    liveStep: null,
    liveSteps: [],
    agent_trace: [],
    citations: [],
    media_cards: [],
    urgent_detected: false,
  };
}

function createDoctorWelcome() {
  return {
    id: "kb-d-welcome",
    who: "agent",
    text: "医生您好，可直接就眼科诊疗指南、疾病鉴别、检查路径或随访标准提问。",
    streaming: false,
    liveStep: null,
    liveSteps: [],
    agent_trace: [],
    citations: [],
    media_cards: [],
    urgent_detected: false,
  };
}

const patientMessages = ref([createPatientWelcome()]);
const doctorMessages = ref([createDoctorWelcome()]);
const patientInput = ref("");
const doctorInput = ref("");
const patientSending = ref(false);
const doctorSending = ref(false);

const patientInquiryStarters = [
  { label: "视物模糊 / 看不清", query: "我最近感觉看东西有点发糊，能一步步帮我问诊看看吗？" },
  { label: "眼前黑影 / 闪光感", query: "眼前有时候有黑影飘动，什么情况不用慌，什么情况必须去急诊？" },
  { label: "看直线发弯 / 中心发暗", query: "我最近看门框和直线觉得有点发弯，需要去医院查什么呀？" },
  { label: "眼干发痒 / 红血丝", query: "眼睛总是干涩发痒，看电脑久了还发红流泪，怎么缓解和排查呢？" },
  { label: "眼胀眼痛 / 虹视", query: "最近晚上偶尔觉得眼眶发胀发酸，需要担心眼压高或青光眼吗？" },
];

const patientScienceStarters = [
  { label: "青光眼怎么发生和预防", query: "青光眼一般是怎么发生的呀，平常生活要注意些什么呢？" },
  { label: "白内障滴眼药水管用吗", query: "白内障是怎么回事，滴眼药水能把白内障滴好吗？" },
  { label: "豹纹状眼底与玻璃膜疣", query: "体检报告写了豹纹状眼底和玻璃膜疣，这是不是严重眼病呀？" },
  { label: "高度近视护眼与运动", query: "高度近视为什么要定期查眼底，平时运动和生活要注意什么？" },
  { label: "散瞳和眼底扫描须知", query: "去医院做放大瞳孔查眼底和眼底扫描，前后要注意些什么？" },
  { label: "高血压为什么会伤眼底", query: "高血压为什么也会影响眼睛，平时怎么一起护好血管和眼底？" },
];

const doctorGuidelineStarters = [
  { label: "DR 4-2-1 规则与 DME 评估", query: "请依据国内外指南说明重度 NPDR 的 4-2-1 判定标准与 DME 的 OCT 评估路径。" },
  { label: "青光眼高杯盘比鉴别路径", query: "请依据中国青光眼指南说明高杯盘比与生理性大视杯的鉴别要点及规范五联检查组合。" },
  { label: "AMD Beckman 分类与 PCV 鉴别", query: "请依据 AMD 指南说明玻璃膜疣 DN 的 Beckman 分级边界，以及湿性 AMD 与 PCV、CSR 的鉴别要点。" },
  { label: "RVO 缺血型鉴别与高血压分级", query: "请说明视网膜静脉阻塞（BRVO/CRVO）缺血型与非缺血型的鉴别要点，以及 Keith-Wagener 高血压眼底分级。" },
  { label: "干眼 OSDI / FBUT / MGD 共识", query: "请依据中国干眼临床诊疗专家共识，说明 OSDI、FBUT 与睑板腺功能障碍的规范评估路径及鉴别红线。" },
  { label: "高度近视 META-PM 与裂孔排查", query: "请依据高度近视眼底病变专家共识，说明 META-PM 分类标准及黄斑与周边并发症排查要点。" },
];

// Agent Curation Studio state
const curateOpen = ref(false);
const curateTopic = ref("");
const curateCategory = ref("auto");
const curateAllowNetwork = ref(true);
const curating = ref(false);
const curateSteps = ref([]);
const curateDraft = ref(null);
const curateError = ref("");
const publishing = ref(false);
const statusBanner = ref("");

const patientSubTypeOptions = [
  { value: "all", label: "全部" },
  { value: "医学科普", label: "医学科普" },
  { value: "智能问诊", label: "智能问诊" },
];

const categories = [
  { id: "all", label: "全部" },
  { id: "dr", label: "糖网与微血管" },
  { id: "glaucoma", label: "青光眼与视盘" },
  { id: "macula", label: "黄斑病变" },
  { id: "urgent", label: "急诊红线" },
  { id: "myopia", label: "高度近视" },
  { id: "cataract", label: "白内障与介质" },
  { id: "anterior", label: "干眼与眼表" },
  { id: "general", label: "质控与通则" },
];

const curateCategoryOptions = [
  { value: "auto", label: "自动识别分类" },
  ...categories.slice(1).map((c) => ({ value: c.id, label: c.label })),
];

const topicPresets = [
  "糖尿病视网膜病变控糖与复查指南",
  "高杯盘比与青光眼眼压筛查",
  "黄斑水肿与阿姆斯勒方格居家自测",
  "干眼症物理热敷与睑板腺护理",
  "高度近视视网膜裂孔预防",
];

const categoryLabelMap = computed(() => {
  const map = {};
  for (const c of categories) map[c.id] = c.label;
  return map;
});

const patientTotalCount = computed(() =>
  (items.value || []).filter((it) => it.is_custom || ["patient", "both"].includes((it.audience || "both").toLowerCase())).length
);

const doctorTotalCount = computed(() =>
  (items.value || []).filter((it) => it.is_custom || ["doctor", "both"].includes((it.audience || "both").toLowerCase())).length
);

const visibleItems = computed(() => {
  const q = searchQuery.value.trim().toLowerCase();
  const cat = activeCategory.value;
  const role = perspective.value;
  const subType = patientSubType.value;
  return (items.value || []).filter((it) => {
    const aud = (it.audience || "both").toLowerCase();
    if (!it.is_custom && aud !== "both" && aud !== role) return false;
    if (role === "patient" && subType !== "all" && it.knowledge_type !== subType) return false;
    if (cat !== "all" && it.category !== cat) return false;
    if (!q) return true;
    const blob = `${it.code} ${it.title} ${it.doc} ${it.knowledge_type || ""} ${it.authority || ""} ${it.patient_content} ${it.clinical_content} ${(it.keywords || []).join(" ")}`.toLowerCase();
    return blob.includes(q);
  });
});

function scrollBenchToBottom(role) {
  nextTick(() => {
    const el = role === "doctor" ? doctorChatScrollRef.value : patientChatScrollRef.value;
    if (el) el.scrollTop = el.scrollHeight;
  });
}

function buildHistory(list, welcomeId) {
  return list
    .filter((m) => m.id !== welcomeId && !m.streaming && (m.text || "").trim())
    .slice(-8)
    .map((m) => ({
      role: m.who === "user" ? "user" : "assistant",
      content: String(m.text || "").trim().slice(0, 1000),
    }));
}

function resetBenchChat(role) {
  if (role === "doctor") {
    if (doctorSending.value) return;
    doctorMessages.value = [createDoctorWelcome()];
  } else {
    if (patientSending.value) return;
    patientMessages.value = [createPatientWelcome()];
  }
}

async function sendHubChat({ role, query, action }) {
  const cleanQ = (query || "").trim();
  if (!cleanQ) return;

  const isDoctor = role === "doctor";
  if (isDoctor && doctorSending.value) return;
  if (!isDoctor && patientSending.value) return;

  const msgList = isDoctor ? doctorMessages : patientMessages;
  const welcomeId = isDoctor ? "kb-d-welcome" : "kb-p-welcome";
  const historyPayload = buildHistory(msgList.value, welcomeId);

  msgList.value.push({
    id: `ku-${Date.now()}-${Math.random()}`,
    who: "user",
    text: cleanQ,
  });

  msgList.value.push({
    id: `ka-${Date.now()}-${Math.random()}`,
    who: "agent",
    text: "",
    streaming: true,
    liveStep: {
      step: 1,
      total: 5,
      label: isDoctor ? "正在检索权威眼科指南与共识库..." : "正在为您匹配科普与问诊指引...",
    },
    liveSteps: [
      {
        step: 1,
        agent: isDoctor ? "K1 · 权威指南库检索" : "K1 · 患者科普与问诊库检索",
        label: isDoctor ? "正在检索权威眼科指南与共识库..." : "正在为您匹配科普与问诊指引...",
      },
    ],
    agent_trace: [],
    citations: [],
    media_cards: [],
    inquiry_card: null,
    inquiry_submitted: false,
    urgent_detected: false,
  });
  const msgIdx = msgList.value.length - 1;
  scrollBenchToBottom(role);

  if (isDoctor) doctorSending.value = true;
  else patientSending.value = true;

  try {
    await streamPortalChat(
      {
        role,
        backend: "local",
        session_id: appState.sessionIds[isDoctor ? "doctor_local" : "patient_local"],
        phone: null,
        action: action || (isDoctor ? "education" : patientBenchMode.value),
        eye: "auto",
        query: cleanQ,
        history: historyPayload,
      },
      {
        onTrace: (st) => {
          const item = msgList.value[msgIdx];
          item.liveStep = st;
          item.liveSteps = [...(item.liveSteps || []), st];
        },
        onDelta: (chunk) => {
          const item = msgList.value[msgIdx];
          item.text += chunk;
          scrollBenchToBottom(role);
        },
        onReplace: (fullText) => {
          msgList.value[msgIdx].text = fullText;
          scrollBenchToBottom(role);
        },
        onDone: (data) => {
          const item = msgList.value[msgIdx];
          item.streaming = false;
          if (!item.text && data?.reply) item.text = data.reply;
          item.agent_trace = data?.agent_trace || [];
          item.citations = data?.citations || [];
          item.media_cards = data?.media_cards || [];
          item.inquiry_card =
            data?.inquiry_card ||
            (data?.media_cards || []).find((c) => c?.type === "inquiry_card") ||
            null;
          item.urgent_detected = Boolean(data?.urgent_detected);
          scrollBenchToBottom(role);
        },
        onError: (err) => {
          const item = msgList.value[msgIdx];
          item.streaming = false;
          item.text = err?.reply || "暂时没有收到回复，请确认本地后端服务已启动后重试。";
        },
      }
    );
  } catch {
    const item = msgList.value[msgIdx];
    item.streaming = false;
    item.text = "连接知识问答服务失败，请确认本地后端已启动并重启至最新版本。";
  } finally {
    if (isDoctor) doctorSending.value = false;
    else patientSending.value = false;
  }
}

function submitPatientInput() {
  const q = patientInput.value.trim();
  if (!q || patientSending.value) return;
  patientInput.value = "";
  sendHubChat({ role: "patient", query: q, action: patientBenchMode.value });
}

function submitInquiryAnswers(msg, formattedText) {
  if (patientSending.value || msg.inquiry_submitted) return;
  msg.inquiry_submitted = true;
  sendHubChat({ role: "patient", query: formattedText, action: "symptom" });
}

function submitDoctorInput() {
  const q = doctorInput.value.trim();
  if (!q || doctorSending.value) return;
  doctorInput.value = "";
  sendHubChat({ role: "doctor", query: q, action: "education" });
}

function askCardInHub(item) {
  workbenchRef.value?.scrollIntoView({ behavior: "smooth", block: "start" });
  if (perspective.value === "doctor") {
    const prompt = `请依据权威条款 [${item.code}]《${item.title}》，梳理核心临床结论、指南依据、鉴别诊断与必查辅助检查。`;
    sendHubChat({ role: "doctor", query: prompt, action: "education" });
    return;
  }
  if (item.knowledge_type === "智能问诊") {
    patientBenchMode.value = "symptom";
    const prompt = `我想咨询关于「${item.title}」的眼部情况，可以一步步帮我做温和预问诊吗？`;
    sendHubChat({ role: "patient", query: prompt, action: "symptom" });
  } else {
    patientBenchMode.value = "education";
    const prompt = `能用通俗亲切的话，帮我详细讲讲「${item.title}」以及平时怎么护眼吗？`;
    sendHubChat({ role: "patient", query: prompt, action: "education" });
  }
}

function jumpToWorkspace(item) {
  if (perspective.value === "doctor") {
    const prompt = `请依据权威指南条款 [${item.code}]《${item.title}》，结合当前患者病史梳理复核与鉴别要点。`;
    router.push({ path: "/doctor", query: { q: prompt, action: "education" } });
    return;
  }
  const action = item.knowledge_type === "智能问诊" ? "symptom" : "education";
  const prompt =
    action === "symptom"
      ? `我想咨询关于「${item.title}」的眼部不适，可以结合我的档案帮我问诊吗？`
      : `能结合我的眼健康档案，用亲切通俗的话讲讲「${item.title}」平时要注意什么吗？`;
  router.push({ path: "/patient", query: { q: prompt, action } });
}

function setProseRef(code, el) {
  if (el) proseRefs[code] = el;
  else delete proseRefs[code];
}

async function measureProseOverflow() {
  await nextTick();
  const next = {};
  for (const item of visibleItems.value) {
    const el = proseRefs[item.code];
    if (!el) continue;
    if (expandedCodes.value[item.code]) {
      next[item.code] = true;
    } else {
      next[item.code] = el.scrollHeight > el.clientHeight + 4;
    }
  }
  overflowingCodes.value = next;
}

watch([visibleItems, perspective], () => {
  measureProseOverflow();
});

async function refreshKnowledge({ initial = false } = {}) {
  if (initial) initialLoading.value = true;
  else loadingList.value = true;
  try {
    const res = await listKnowledgeEntries();
    const payload = res?.data ?? res;
    items.value = payload?.items || [];
    customCount.value = payload?.custom_count || 0;
  } catch {
    items.value = [];
  } finally {
    initialLoading.value = false;
    loadingList.value = false;
    measureProseOverflow();
  }
}

async function runAgentCuration() {
  const topic = curateTopic.value.trim();
  if (!topic || curating.value) return;
  curating.value = true;
  curateError.value = "";
  curateDraft.value = null;
  curateSteps.value = [];
  statusBanner.value = "";

  try {
    await streamCurateKnowledge(
      {
        topic,
        category: curateCategory.value,
        allow_network: curateAllowNetwork.value,
      },
      {
        onTrace: (st) => {
          curateSteps.value = [...curateSteps.value, st];
        },
        onDraft: (payload) => {
          if (payload?.draft) curateDraft.value = payload.draft;
        },
        onDone: (payload) => {
          if (payload?.draft) curateDraft.value = payload.draft;
        },
        onError: (err) => {
          curateError.value = err?.message || "采集流程异常，请稍后重试。";
        },
      }
    );
  } catch (err) {
    curateError.value = err?.message || "无法连接知识编撰服务，请确认本地后端已启动。";
  } finally {
    curating.value = false;
  }
}

async function publishDraft() {
  if (!curateDraft.value || publishing.value) return;
  publishing.value = true;
  curateError.value = "";
  try {
    const res = await saveKnowledgeEntry(curateDraft.value);
    const payload = res?.data ?? res;
    if (payload?.entry) {
      statusBanner.value = `已发布「${payload.entry.title}」（${payload.entry.code}），医患双端问答现已即时生效。`;
      curateDraft.value = null;
      curateTopic.value = "";
      curateSteps.value = [];
      curateOpen.value = false;
      await refreshKnowledge();
    }
  } catch (err) {
    curateError.value = err?.message || "发布失败，请检查条目内容。";
  } finally {
    publishing.value = false;
  }
}

async function removeCustomEntry(code) {
  if (confirmDeleteCode.value !== code) {
    confirmDeleteCode.value = code;
    return;
  }
  deletingCode.value = code;
  try {
    await deleteKnowledgeEntry(code);
    confirmDeleteCode.value = "";
    statusBanner.value = `已移除知识条目 ${code}。`;
    await refreshKnowledge();
  } catch (err) {
    statusBanner.value = err?.message || "删除失败。";
  } finally {
    deletingCode.value = "";
  }
}

function toggleExpand(code) {
  expandedCodes.value = {
    ...expandedCodes.value,
    [code]: !expandedCodes.value[code],
  };
}

function entryContent(item) {
  return perspective.value === "doctor" ? item.clinical_content : item.patient_content;
}

function resetFilters() {
  searchQuery.value = "";
  activeCategory.value = "all";
  patientSubType.value = "all";
}

onMounted(async () => {
  const roleParam = typeof route.query.role === "string" ? route.query.role.trim().toLowerCase() : "";
  if (roleParam === "doctor" || roleParam === "patient") {
    perspective.value = roleParam;
  }
  const modeParam = typeof route.query.mode === "string" ? route.query.mode.trim().toLowerCase() : "";
  if (modeParam === "symptom" || modeParam === "education") {
    patientBenchMode.value = modeParam;
  }
  if (typeof route.query.q === "string" && route.query.q.trim()) {
    searchQuery.value = route.query.q.trim();
  }
  await refreshKnowledge({ initial: true });
});
</script>

<template>
  <div class="stable-scroll relative h-full overflow-y-auto bg-surface-pure">
    <OpticalLoader
      :visible="initialLoading"
      label="正在加载双端眼科知识库..."
    />

    <div class="mx-auto max-w-6xl space-y-6 px-5 py-6 pb-20 sm:px-8 md:pb-12">
      <!-- Top Header & Dual-Role Switcher -->
      <header class="space-y-4">
        <div class="flex flex-wrap items-center justify-between gap-3">
          <h1 class="text-title font-bold text-ink-main sm:text-2xl">
            眼科知识库
          </h1>

          <AppButton
            :variant="curateOpen ? 'secondary' : 'primary'"
            size="sm"
            @click="curateOpen = !curateOpen"
          >
            <Plus v-if="!curateOpen" class="h-4 w-4" />
            <span>{{ curateOpen ? "收起采集" : "采集新条目" }}</span>
          </AppButton>
        </div>

        <div role="tablist" aria-label="切换知识库视角" class="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <button
            type="button"
            role="tab"
            :aria-selected="perspective === 'patient'"
            class="m3-pressable flex items-center justify-between gap-3 rounded-card border px-4 py-3.5 text-left transition-all"
            :class="
              perspective === 'patient'
                ? 'border-sage-500 bg-sage-tint/70 shadow-soft ring-2 ring-sage-600/15'
                : 'border-line-subtle bg-oat-low/65 hover:border-sage-300 hover:bg-oat-low'
            "
            @click="perspective = 'patient'"
          >
            <div class="flex items-center gap-3">
              <span
                class="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-block transition-colors"
                :class="perspective === 'patient' ? 'bg-sage-600 text-accent-ink' : 'bg-surface-pure text-sage-700 ring-1 ring-line-subtle'"
              >
                <MessageCircleHeart class="h-4.5 w-4.5" />
              </span>
              <span class="text-title-sm font-semibold text-ink-main">智能问诊与科普</span>
            </div>
            <span class="tabular-nums rounded-full bg-surface-pure px-2.5 py-0.5 text-caption font-semibold text-sage-800 ring-1 ring-sage-200">
              {{ patientTotalCount }} 条
            </span>
          </button>

          <button
            type="button"
            role="tab"
            :aria-selected="perspective === 'doctor'"
            class="m3-pressable flex items-center justify-between gap-3 rounded-card border px-4 py-3.5 text-left transition-all"
            :class="
              perspective === 'doctor'
                ? 'border-apricot-500 bg-apricot-tint/65 shadow-soft ring-2 ring-apricot-600/15'
                : 'border-line-subtle bg-oat-low/65 hover:border-apricot-300 hover:bg-oat-low'
            "
            @click="perspective = 'doctor'"
          >
            <div class="flex items-center gap-3">
              <span
                class="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-block transition-colors"
                :class="perspective === 'doctor' ? 'bg-ink-main text-surface-pure' : 'bg-surface-pure text-apricot-700 ring-1 ring-line-subtle'"
              >
                <Stethoscope class="h-4.5 w-4.5" />
              </span>
              <span class="text-title-sm font-semibold text-ink-main">医学知识问答</span>
            </div>
            <span class="tabular-nums rounded-full bg-surface-pure px-2.5 py-0.5 text-caption font-semibold text-apricot-700 ring-1 ring-apricot-200">
              {{ doctorTotalCount }} 条
            </span>
          </button>
        </div>
      </header>

      <div
        v-if="statusBanner"
        class="flex items-center justify-between gap-3 rounded-block border border-sage-300 bg-sage-tint px-4 py-2.5 text-label font-medium text-sage-800"
      >
        <div class="flex items-center gap-2">
          <CheckCircle2 class="h-4 w-4 shrink-0 text-sage-700" />
          <span>{{ statusBanner }}</span>
        </div>
        <button type="button" class="text-caption font-semibold underline" @click="statusBanner = ''">
          关闭
        </button>
      </div>

      <!-- Expandable Agent Autonomous Curation Studio -->
      <div
        class="grid transition-all duration-300 ease-[cubic-bezier(0.2,0,0,1)]"
        :class="curateOpen ? 'grid-rows-[1fr] opacity-100' : '-mt-5 grid-rows-[0fr] opacity-0'"
        :inert="!curateOpen || undefined"
      >
        <div class="overflow-hidden">
          <section class="space-y-4 rounded-card-compact border border-line-subtle bg-oat-low p-5 sm:p-6">
            <h2 class="text-title-sm font-semibold text-ink-main">Agent 自主采集与医患双视角编撰</h2>

            <div class="flex flex-col gap-2.5 sm:flex-row sm:items-center">
              <div class="flex-1">
                <label for="curateTopicInput" class="sr-only">输入眼科专题</label>
                <input
                  id="curateTopicInput"
                  v-model="curateTopic"
                  type="text"
                  placeholder="输入眼科专题，例如：飞蚊症与视网膜裂孔鉴别..."
                  class="m3-field"
                  :disabled="curating"
                  @keydown.enter.prevent="runAgentCuration"
                />
              </div>
              <div class="sm:w-44">
                <AppSelect
                  id="curateCategorySelect"
                  v-model="curateCategory"
                  :options="curateCategoryOptions"
                  :disabled="curating"
                />
              </div>
              <AppButton
                variant="primary"
                size="lg"
                :disabled="curating || !curateTopic.trim()"
                @click="runAgentCuration"
              >
                <Loader2 v-if="curating" class="h-4 w-4 animate-spin" />
                <Plus v-else class="h-4 w-4" />
                <span>{{ curating ? "采集中..." : "开始采集" }}</span>
              </AppButton>
            </div>

            <div class="flex flex-wrap items-center justify-between gap-3">
              <div class="flex flex-wrap gap-1.5">
                <button
                  v-for="preset in topicPresets"
                  :key="preset"
                  type="button"
                  class="rounded-chip bg-surface-pure px-2.5 py-1 text-caption font-medium text-ink-muted transition hover:text-ink-main"
                  @click="curateTopic = preset"
                >
                  {{ preset }}
                </button>
              </div>
              <AppCheckbox
                id="curateNetToggle"
                v-model="curateAllowNetwork"
                label="联网检索权威文献与科普视频"
              />
            </div>

            <div v-if="curateSteps.length" class="rounded-block bg-oat-low/75 p-4">
              <ol class="relative space-y-2.5 pl-1">
                <li
                  v-for="(st, idx) in curateSteps"
                  :key="idx"
                  class="relative flex items-start gap-3"
                >
                  <span
                    v-if="idx < curateSteps.length - 1"
                    aria-hidden="true"
                    class="absolute top-5 bottom-[-0.75rem] left-2 w-px bg-sage-300"
                  />
                  <span
                    class="relative z-10 mt-1 flex h-4 w-4 shrink-0 items-center justify-center rounded-full"
                    :class="
                      curating && idx === curateSteps.length - 1
                        ? 'bg-sage-600 text-accent-ink ring-4 ring-sage-soft'
                        : 'bg-sage-tint text-sage-700 ring-1 ring-sage-300'
                    "
                  >
                    <span
                      v-if="curating && idx === curateSteps.length - 1"
                      class="h-1.5 w-1.5 animate-pulse rounded-full bg-white"
                    />
                    <CheckCircle2 v-else class="h-3 w-3" />
                  </span>
                  <div class="min-w-0 flex-1 rounded-chip bg-surface-pure px-3 py-2 text-label ring-1 ring-line-subtle">
                    <span class="font-semibold text-sage-800">{{ st.agent }}：</span>
                    <span class="text-ink-muted">{{ st.summary }}</span>
                  </div>
                </li>
              </ol>
            </div>

            <p v-if="curateError" class="rounded-block border border-rose-line bg-rose-soft px-4 py-2.5 text-label font-semibold text-rose-700">
              {{ curateError }}
            </p>

            <div v-if="curateDraft" class="space-y-4 rounded-block border border-sage-300 bg-sage-tint/35 p-4">
              <div class="flex flex-wrap items-center justify-between gap-2">
                <code class="rounded-full bg-surface-pure px-2.5 py-0.5 text-caption font-bold text-sage-800 ring-1 ring-sage-300">
                  {{ curateDraft.code }}
                </code>
                <AppButton
                  variant="primary"
                  size="md"
                  :disabled="publishing"
                  @click="publishDraft"
                >
                  <CheckCircle2 class="h-4 w-4" />
                  <span>{{ publishing ? "发布中..." : "确认发布" }}</span>
                </AppButton>
              </div>

              <div>
                <label for="draftTitleInput" class="mb-1.5 block text-label font-medium text-ink-main">标题</label>
                <input id="draftTitleInput" v-model="curateDraft.title" type="text" class="m3-field m3-field-sm font-semibold" />
              </div>

              <div class="grid grid-cols-1 gap-3 lg:grid-cols-2">
                <div>
                  <label for="draftPatientText" class="mb-1.5 block text-label font-medium text-sage-800">患者端正文</label>
                  <textarea
                    id="draftPatientText"
                    v-model="curateDraft.patient_content"
                    rows="6"
                    class="m3-field"
                  />
                </div>
                <div>
                  <label for="draftDoctorText" class="mb-1.5 block text-label font-medium text-apricot-700">医生端正文</label>
                  <textarea
                    id="draftDoctorText"
                    v-model="curateDraft.clinical_content"
                    rows="6"
                    class="m3-field"
                  />
                </div>
              </div>

              <RichMediaCards
                v-if="(curateDraft.videos?.length || 0) + (curateDraft.articles?.length || 0) > 0"
                :cards="[...(curateDraft.videos || []), ...(curateDraft.articles || [])]"
                :role="perspective"
                compact
              />
            </div>
          </section>
        </div>
      </div>

      <!-- EMBEDDED INTERACTIVE WORKBENCH (PATIENT: 医学科普 + 智能问诊 | DOCTOR: 权威临床问答) -->
      <section
        ref="workbenchRef"
        class="m3-surface overflow-hidden rounded-card border"
        :class="perspective === 'doctor' ? 'border-apricot-200' : 'border-sage-200'"
      >
        <!-- PATIENT MODE WORKBENCH -->
        <template v-if="perspective === 'patient'">
          <div class="flex flex-wrap items-center justify-between gap-3 border-b border-line-subtle bg-sage-tint/45 px-5 py-3.5">
            <div class="flex flex-wrap items-center gap-2.5">
              <span class="inline-flex items-center gap-1.5 text-body-sm font-semibold text-sage-900">
                <Sparkles class="h-4 w-4 text-sage-700" />
                <span>智能问诊</span>
              </span>
              <div role="radiogroup" aria-label="切换模式" class="flex items-center gap-1 rounded-full bg-surface-pure p-0.5 ring-1 ring-sage-200">
                <button
                  type="button"
                  :disabled="patientSending"
                  class="rounded-full px-3 py-1 text-caption font-semibold transition-colors"
                  :class="
                    patientBenchMode === 'symptom'
                      ? 'bg-apricot-tint text-apricot-700'
                      : 'text-ink-muted hover:text-ink-main'
                  "
                  @click="patientBenchMode = 'symptom'"
                >
                  症状问诊
                </button>
                <button
                  type="button"
                  :disabled="patientSending"
                  class="rounded-full px-3 py-1 text-caption font-semibold transition-colors"
                  :class="
                    patientBenchMode === 'education'
                      ? 'bg-sage-soft text-sage-800'
                      : 'text-ink-muted hover:text-ink-main'
                  "
                  @click="patientBenchMode = 'education'"
                >
                  医学科普
                </button>
              </div>
            </div>

            <div class="flex items-center gap-2">
              <button
                v-if="patientMessages.length > 1"
                type="button"
                :disabled="patientSending"
                class="inline-flex items-center gap-1 rounded-chip px-2.5 py-1 text-caption font-medium text-ink-muted transition hover:bg-surface-pure hover:text-ink-main disabled:opacity-40"
                @click="resetBenchChat('patient')"
              >
                <RotateCcw class="h-3.5 w-3.5" />
                <span>重新开始</span>
              </button>
              <button
                type="button"
                class="inline-flex items-center gap-1 rounded-chip bg-surface-pure px-2.5 py-1 text-caption font-medium text-sage-800 ring-1 ring-sage-200 transition hover:bg-sage-soft"
                @click="router.push('/patient')"
              >
                <span>去患者空间</span>
                <ExternalLink class="h-3 w-3" />
              </button>
            </div>
          </div>

          <!-- Quick Starters Strip -->
          <div class="border-b border-line-subtle bg-cream-canvas/70 px-5 py-3">
            <div class="flex flex-wrap gap-1.5">
              <button
                v-for="starter in patientBenchMode === 'symptom' ? patientInquiryStarters : patientScienceStarters"
                :key="starter.label"
                type="button"
                :disabled="patientSending"
                class="m3-pressable rounded-chip border bg-surface-pure px-3 py-1.5 text-caption font-medium transition-colors disabled:opacity-45"
                :class="
                  patientBenchMode === 'symptom'
                    ? 'border-apricot-200 text-ink-main hover:border-apricot-400 hover:bg-apricot-tint/60'
                    : 'border-sage-200 text-ink-main hover:border-sage-400 hover:bg-sage-tint/70'
                "
                @click="sendHubChat({ role: 'patient', query: starter.query, action: patientBenchMode })"
              >
                {{ starter.label }}
              </button>
            </div>
          </div>

          <!-- Live Multi-turn Chat Stream -->
          <div
            ref="patientChatScrollRef"
            aria-live="polite"
            class="stable-scroll max-h-[560px] space-y-5 overflow-y-auto bg-surface-pure px-5 py-5"
          >
            <div
              v-for="msg in patientMessages"
              :key="msg.id"
              class="msg-animate-in flex flex-col"
              :class="msg.who === 'user' ? 'items-end' : 'items-start'"
            >
              <div
                v-if="msg.who === 'user'"
                class="max-w-[82%] rounded-card bg-oat-low px-4 py-2.5 text-body-sm leading-relaxed text-ink-main"
              >
                {{ msg.text }}
              </div>
              <article v-else class="w-full min-w-0 text-body-sm">
                <div
                  v-if="msg.urgent_detected"
                  class="mb-3 flex items-center gap-2 rounded-block bg-rose-soft px-3.5 py-2 text-label font-medium text-rose-700"
                >
                  <AlertTriangle class="h-4 w-4 shrink-0" />
                  <span>识别到眼科急症警示信号，请优先前往医院眼科急诊面诊。</span>
                </div>

                <ThinkingCapsule
                  v-if="msg.streaming && !msg.text"
                  :streaming="true"
                  :has-text="false"
                  :live-step="msg.liveStep"
                  :live-steps="msg.liveSteps"
                  role="patient"
                />

                <div
                  v-if="msg.text"
                  class="md-prose text-body-sm leading-relaxed text-ink-main"
                  :class="msg.streaming ? 'streaming-caret' : ''"
                  v-html="renderSafeMarkdown(msg.text)"
                />

                <InquiryCard
                  v-if="!msg.streaming && msg.inquiry_card"
                  :card="msg.inquiry_card"
                  :disabled="patientSending"
                  :submitted="Boolean(msg.inquiry_submitted)"
                  @submit="(text) => submitInquiryAnswers(msg, text)"
                />

                <RichMediaCards
                  v-if="!msg.streaming && msg.media_cards?.length"
                  :cards="msg.media_cards"
                  role="patient"
                />

                <ThinkingCapsule
                  v-if="msg.id !== 'kb-p-welcome' && (!msg.streaming || msg.text)"
                  :streaming="msg.streaming"
                  :has-text="Boolean(msg.text)"
                  :live-step="msg.liveStep"
                  :live-steps="msg.liveSteps"
                  :agent-trace="msg.agent_trace"
                  :citations="msg.citations"
                  role="patient"
                />
              </article>
            </div>
          </div>

          <ChatComposer
            v-model="patientInput"
            input-id="kbPatientChatInput"
            :disabled="patientSending"
            :placeholder="
              patientBenchMode === 'symptom'
                ? '说说哪里不舒服（比如哪只眼发糊、持续几天了、有没有黑影闪光），我一步步陪您问诊...'
                : '想了解哪种眼病、体检名词或日常护眼小常识都可以直接问我...'
            "
            @submit="submitPatientInput"
          />
        </template>

        <!-- DOCTOR MODE WORKBENCH -->
        <template v-else>
          <div class="flex flex-wrap items-center justify-between gap-3 border-b border-line-subtle bg-oat-low px-5 py-3.5">
            <div class="flex flex-wrap items-center gap-2.5">
              <span class="inline-flex items-center gap-1.5 text-body-sm font-semibold text-ink-main">
                <ShieldCheck class="h-4 w-4 text-apricot-700" />
                <span>医学知识问答</span>
              </span>
            </div>

            <div class="flex items-center gap-2">
              <button
                v-if="doctorMessages.length > 1"
                type="button"
                :disabled="doctorSending"
                class="inline-flex items-center gap-1 rounded-chip px-2.5 py-1 text-caption font-medium text-ink-muted transition hover:bg-surface-pure hover:text-ink-main disabled:opacity-40"
                @click="resetBenchChat('doctor')"
              >
                <RotateCcw class="h-3.5 w-3.5" />
                <span>清空问答</span>
              </button>
              <button
                type="button"
                class="inline-flex items-center gap-1 rounded-chip bg-surface-pure px-2.5 py-1 text-caption font-medium text-ink-main ring-1 ring-line-subtle transition hover:bg-oat-surface"
                @click="router.push('/doctor')"
              >
                <span>去医生工作站</span>
                <ExternalLink class="h-3 w-3" />
              </button>
            </div>
          </div>

          <div class="border-b border-line-subtle bg-cream-canvas/70 px-5 py-3">
            <div class="flex flex-wrap gap-1.5">
              <button
                v-for="starter in doctorGuidelineStarters"
                :key="starter.label"
                type="button"
                :disabled="doctorSending"
                class="m3-pressable rounded-chip border border-line-warm bg-surface-pure px-3 py-1.5 text-caption font-medium text-ink-main transition-colors hover:border-apricot-400 hover:bg-apricot-tint/50 disabled:opacity-45"
                @click="sendHubChat({ role: 'doctor', query: starter.query, action: 'education' })"
              >
                {{ starter.label }}
              </button>
            </div>
          </div>

          <div
            ref="doctorChatScrollRef"
            aria-live="polite"
            class="stable-scroll max-h-[560px] space-y-5 overflow-y-auto bg-surface-pure px-5 py-5"
          >
            <div
              v-for="msg in doctorMessages"
              :key="msg.id"
              class="msg-animate-in flex flex-col"
              :class="msg.who === 'user' ? 'items-end' : 'items-start'"
            >
              <div
                v-if="msg.who === 'user'"
                class="max-w-[82%] rounded-card bg-oat-low px-4 py-2.5 text-body-sm leading-relaxed text-ink-main"
              >
                {{ msg.text }}
              </div>
              <article v-else class="w-full min-w-0 text-body-sm">
                <ThinkingCapsule
                  v-if="msg.streaming && !msg.text"
                  :streaming="true"
                  :has-text="false"
                  :live-step="msg.liveStep"
                  :live-steps="msg.liveSteps"
                  role="doctor"
                />

                <div
                  v-if="msg.text"
                  class="md-prose text-body-sm leading-relaxed text-ink-main"
                  :class="msg.streaming ? 'streaming-caret' : ''"
                  v-html="renderSafeMarkdown(msg.text)"
                />

                <RichMediaCards
                  v-if="!msg.streaming && msg.media_cards?.length"
                  :cards="msg.media_cards"
                  role="doctor"
                />

                <ThinkingCapsule
                  v-if="msg.id !== 'kb-d-welcome' && (!msg.streaming || msg.text)"
                  :streaming="msg.streaming"
                  :has-text="Boolean(msg.text)"
                  :live-step="msg.liveStep"
                  :live-steps="msg.liveSteps"
                  :agent-trace="msg.agent_trace"
                  :citations="msg.citations"
                  role="doctor"
                />
              </article>
            </div>
          </div>

          <ChatComposer
            v-model="doctorInput"
            input-id="kbDoctorChatInput"
            :disabled="doctorSending"
            placeholder="输入眼科指南标准、疾病鉴别诊断、OCT/眼压/视野检查路径或 L0–L4 转诊边界问题..."
            @submit="submitDoctorInput"
          />
        </template>
      </section>

      <!-- ROLE-ISOLATED KNOWLEDGE DIRECTORY -->
      <section class="space-y-4 pt-2">
        <div class="flex flex-wrap items-baseline justify-between gap-2 border-b border-line-subtle pb-3">
          <div class="flex items-center gap-2">
            <BookOpen class="h-4.5 w-4.5 text-sage-700" />
            <h2 class="text-title-sm font-semibold text-ink-main">
              {{ perspective === "doctor" ? "医生知识库" : "患者知识库" }}
            </h2>
            <span class="tabular-nums text-caption font-medium text-ink-subtle">
              {{ visibleItems.length }} 条
            </span>
          </div>
        </div>

        <div class="space-y-3 border-b border-line-subtle pb-4">
          <div class="flex flex-wrap items-center justify-between gap-3">
            <div class="relative w-full sm:max-w-md">
              <Search class="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-ink-subtle" />
              <label for="knowledgeSearchInput" class="sr-only">搜索眼科知识条目</label>
              <input
                id="knowledgeSearchInput"
                v-model="searchQuery"
                type="search"
                :placeholder="perspective === 'doctor' ? '搜索指南出处、疾病、编号或检查项目...' : '搜索科普主题、眼部症状或关键词...'"
                class="m3-field m3-field-sm pl-9"
              />
            </div>

            <div v-if="perspective === 'patient'" class="flex flex-wrap items-center gap-1.5">
              <button
                v-for="sub in patientSubTypeOptions"
                :key="sub.value"
                type="button"
                class="m3-pressable rounded-chip px-3 py-1.5 text-caption font-medium transition-colors"
                :class="
                  patientSubType === sub.value
                    ? 'bg-apricot-tint font-semibold text-apricot-700'
                    : 'bg-oat-low text-ink-muted hover:bg-oat-surface hover:text-ink-main'
                "
                @click="patientSubType = sub.value"
              >
                {{ sub.label }}
              </button>
            </div>
          </div>

          <div class="scroll-fade-x flex gap-1.5 overflow-x-auto pb-0.5">
            <button
              v-for="cat in categories"
              :key="cat.id"
              type="button"
              class="m3-pressable shrink-0 rounded-chip px-3 py-1.5 text-caption font-medium transition-colors"
              :class="
                activeCategory === cat.id
                  ? 'bg-sage-soft font-semibold text-sage-800'
                  : 'bg-oat-low text-ink-muted hover:bg-oat-surface hover:text-ink-main'
              "
              @click="activeCategory = cat.id"
            >
              {{ cat.label }}
            </button>
          </div>
        </div>

        <section v-if="!visibleItems.length && !initialLoading" class="m3-surface rounded-card p-6">
          <EmptyState
            variant="search"
            title="无匹配条目"
          >
            <AppButton variant="secondary" size="md" @click="resetFilters">
              清除筛选
            </AppButton>
          </EmptyState>
        </section>

        <div v-else class="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <article
            v-for="item in visibleItems"
            :key="item.code"
            class="m3-surface flex flex-col justify-between rounded-card p-5 transition-all"
            :class="item.is_custom ? 'border-sage-200 bg-card-warm' : ''"
          >
            <div>
              <div class="flex flex-wrap items-center justify-between gap-2">
                <div class="flex flex-wrap items-center gap-1.5">
                  <code
                    class="rounded-full px-2.5 py-0.5 text-caption font-bold"
                    :class="item.is_custom ? 'bg-sage-600 text-accent-ink' : 'bg-oat-low text-sage-800'"
                  >
                    {{ item.code }}
                  </code>
                  <span class="rounded-full bg-oat-low px-2.5 py-0.5 text-caption font-medium text-ink-muted">
                    {{ categoryLabelMap[item.category] || "眼科知识" }}
                  </span>
                  <span
                    v-if="item.knowledge_type"
                    class="rounded-full px-2.5 py-0.5 text-caption font-semibold"
                    :class="
                      item.knowledge_type === '智能问诊'
                        ? 'bg-apricot-tint text-apricot-700'
                        : item.knowledge_type === '急诊红线'
                          ? 'bg-rose-soft text-rose-700'
                          : 'bg-sage-tint text-sage-800'
                    "
                  >
                    {{ item.knowledge_type }}
                  </span>
                </div>

                <button
                  v-if="item.is_custom"
                  type="button"
                  :disabled="deletingCode === item.code"
                  class="inline-flex min-h-8 items-center gap-1 rounded-full px-2.5 py-1 text-caption font-semibold transition-colors"
                  :class="
                    confirmDeleteCode === item.code
                      ? 'bg-rose-600 text-white'
                      : 'bg-oat-low text-ink-muted hover:bg-rose-soft hover:text-rose-700'
                  "
                  @click="removeCustomEntry(item.code)"
                >
                  <Trash2 class="h-3.5 w-3.5" />
                  <span>{{ confirmDeleteCode === item.code ? "确认删除" : "删除" }}</span>
                </button>
              </div>

              <h3 class="mt-2.5 text-title-sm font-semibold leading-snug text-ink-main">
                {{ item.title }}
              </h3>
              <p class="mt-0.5 text-caption text-ink-subtle">
                {{ item.doc }}
                <span v-if="item.updated_utc" class="tabular-nums"> · {{ item.updated_utc.slice(0, 10) }}</span>
              </p>
              <p
                v-if="perspective === 'doctor' && item.authority"
                class="mt-1.5 rounded-chip bg-oat-low px-2.5 py-1 text-caption font-medium text-ink-muted"
              >
                权威出处：{{ item.authority }}
              </p>

              <div
                :ref="(el) => setProseRef(item.code, el)"
                class="md-prose mt-3 text-body-sm leading-relaxed text-ink-main"
                :class="expandedCodes[item.code] ? '' : 'prose-clamp-fade'"
                v-html="renderSafeMarkdown(entryContent(item))"
              />

              <button
                v-if="overflowingCodes[item.code] || expandedCodes[item.code]"
                type="button"
                class="mt-1.5 text-caption font-semibold text-sage-700 hover:underline"
                @click="toggleExpand(item.code)"
              >
                {{ expandedCodes[item.code] ? "收起" : "展开全文" }}
              </button>

              <RichMediaCards
                v-if="(item.videos?.length || 0) + (item.articles?.length || 0) > 0"
                :cards="[...(item.videos || []), ...(item.articles || [])]"
                :role="perspective"
                compact
              />
            </div>

            <div class="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-line-subtle pt-3">
              <button
                type="button"
                class="text-caption font-medium text-ink-subtle transition hover:text-ink-main"
                @click="jumpToWorkspace(item)"
              >
                {{ perspective === "doctor" ? "结合患者档案" : "结合个人报告" }}
              </button>
              <AppButton
                variant="secondary"
                size="sm"
                @click="askCardInHub(item)"
              >
                <span>
                  {{
                    perspective === "doctor"
                      ? "立即提问"
                      : item.knowledge_type === "智能问诊"
                        ? "开始问诊"
                        : "详细讲解"
                  }}
                </span>
                <ArrowUpRight class="h-3.5 w-3.5" />
              </AppButton>
            </div>
          </article>
        </div>
      </section>
    </div>
  </div>
</template>
