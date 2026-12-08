<script setup>
import { computed, nextTick, onMounted, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";
import {
  LayoutDashboard,
  MessageCircleHeart,
  FolderClock,
  FileText,
  Sparkles,
  AlertTriangle,
  ArrowRight,
  RefreshCw,
  Grid3x3,
  Droplets,
  Eye,
  CalendarClock,
  ShieldAlert,
} from "lucide-vue-next";
import {
  getPatientOverview,
  getReportDetail,
  listPatients,
  normalizeMediaUrl,
  streamPortalChat,
} from "../api/portal";
import { appState, openReportPreview, setPatientPhone } from "../composables/useAppState";
import { normalizeLocalReportUrl, renderSafeMarkdown } from "../utils/safeMarkdown";
import { getPatientLevelMeta } from "../utils/levelTone";
import FundusComparator from "../components/FundusComparator.vue";
import VisionSelfCheckModal from "../components/VisionSelfCheckModal.vue";
import OpticalLoader from "../components/ui/OpticalLoader.vue";
import ThinkingCapsule from "../components/ui/ThinkingCapsule.vue";
import ChatComposer from "../components/ui/ChatComposer.vue";
import RichMediaCards from "../components/ui/RichMediaCards.vue";
import InquiryCard from "../components/ui/InquiryCard.vue";
import AppButton from "../components/ui/AppButton.vue";
import EmptyState from "../components/ui/EmptyState.vue";

const route = useRoute();
const router = useRouter();
const tabs = [
  { value: "overview", id: "overview", label: "健康总览", short: "总览", icon: LayoutDashboard },
  { value: "chat", id: "chat", label: "眼健康管家", short: "管家", icon: MessageCircleHeart },
  { value: "archive", id: "archive", label: "检查档案", short: "档案", icon: FolderClock },
];
const activeTab = ref("overview");

const overview = ref(null);
const initialLoading = ref(true);
const refreshingOverview = ref(false);
const analyzingEye = ref("");
const eyeReports = ref({ left: null, right: null });
const needsLoginPrompt = ref(false);
const demoList = ref([]);

// Archive state
const selectedArchiveId = ref("");
const selectedArchiveDetail = ref(null);

// Interactive vision self-check modal
const selfCheckOpen = ref(false);
const selfCheckTool = ref("amsler");

function openSelfCheck(tool = "amsler") {
  selfCheckTool.value = tool;
  selfCheckOpen.value = true;
}

const recommendAmsler = computed(() =>
  Boolean(
    eyeReports.value.left?.extended_findings?.macula_myopia?.recommend_amsler ||
      eyeReports.value.right?.extended_findings?.macula_myopia?.recommend_amsler
  )
);

// Chat state
function createWelcomeMessage() {
  return {
    id: "welcome-p",
    who: "agent",
    text: "您好，我是您的个人眼健康管家。看检查报告、说说眼睛哪里不舒服，或者想了解日常护眼常识，都可以直接告诉我。",
    streaming: false,
    liveStep: null,
    liveSteps: [],
    agent_trace: [],
    citations: [],
  };
}
const messages = ref([createWelcomeMessage()]);
const chatInput = ref("");
const chatMode = ref("auto"); // auto | symptom | education | report_or_diagnose
const sending = ref(false);
const chatScrollRef = ref(null);
let scrollRafId = 0;

const chatModeOptions = [
  { value: "auto", label: "智能识别", placeholder: "说说眼睛的感受、护眼疑问或报告问题..." },
  { value: "symptom", label: "智能问诊", placeholder: "告诉我哪里不舒服（比如发糊、眼干、黑影或看直线发弯），我一步步帮您理清楚..." },
  { value: "education", label: "医学科普", placeholder: "想了解哪种眼病、检查项目或日常护眼小常识都可以问我..." },
  { value: "report_or_diagnose", label: "报告解读", placeholder: "输入想了解的眼别（如左眼/右眼最新报告）..." },
];

const activeChatPlaceholder = computed(
  () => chatModeOptions.find((m) => m.value === chatMode.value)?.placeholder || "输入眼部感受、报告疑问或护眼问题..."
);

function openCompanionMode(mode) {
  chatMode.value = mode;
  activeTab.value = "chat";
}

function resetChatConversation() {
  if (sending.value) return;
  messages.value = [createWelcomeMessage()];
}

const greeting = computed(() => {
  const hour = new Date().getHours();
  if (hour < 12) return "上午好";
  if (hour < 18) return "下午好";
  return "晚上好";
});

const patient = computed(() => overview.value?.patient || null);

const overviewSummary = computed(() => {
  const latest = eyeReports.value.left || eyeReports.value.right;
  const reports = overview.value?.reports || [];
  const latestDate =
    latest?.analyzed_utc?.slice(0, 10) ||
    reports[0]?.analyzed_utc?.slice(0, 10) ||
    "暂无记录";
  const followupText =
    eyeReports.value.left?.care_plan?.followup_time ||
    eyeReports.value.right?.care_plan?.followup_time ||
    "待医生评估";
  const pendingCount = overview.value?.pending_eyes?.length || 0;
  return { latestDate, followupText, pendingCount };
});

const inquiryQuickPrompts = [
  { label: "眼睛发糊/视力下降", action: "symptom", eye: "auto", query: "我最近感觉眼睛看东西有点发糊，能一步步帮我问诊看看吗？" },
  { label: "眼干、发痒或视疲劳", action: "symptom", eye: "auto", query: "最近眼睛总是干涩发痒，还有点红血丝，该怎么处理呢？" },
  { label: "看直线发弯/中心发暗", action: "symptom", eye: "auto", query: "我感觉看门框和直线有点发弯，需要去医院做什么检查呀？" },
  { label: "眼前黑影飘和闪光感", action: "symptom", eye: "auto", query: "我最近突然觉得眼前有黑影飘，还有闪光感，需要马上去医院吗？" },
];

const scienceQuickPrompts = [
  { label: "青光眼怎么发生和预防", action: "education", eye: "auto", query: "青光眼一般是怎么发生的呀，平常生活要注意些什么呢？" },
  { label: "白内障滴眼药水管用吗", action: "education", eye: "auto", query: "白内障是怎么回事，滴眼药水能把白内障滴好吗？" },
  { label: "豹纹状眼底和玻璃膜疣", action: "education", eye: "auto", query: "体检报告写了豹纹状眼底和玻璃膜疣，这是不是严重眼病呀？" },
  { label: "散瞳和眼底扫描须知", action: "education", eye: "auto", query: "去医院做放大瞳孔查眼底和眼底扫描，前后要注意些什么？" },
];

const quickPrompts = [
  inquiryQuickPrompts[0],
  inquiryQuickPrompts[1],
  scienceQuickPrompts[0],
  scienceQuickPrompts[1],
  { label: "解读左眼最新检查", action: "report_or_diagnose", eye: "left", query: "能帮我解读一下我左眼的最新检查结果吗？" },
];

function latestImageForEye(eyeKey) {
  return (overview.value?.images || []).find((im) => im.eye === eyeKey) || null;
}

function hasPendingEye(eyeKey) {
  return (overview.value?.pending_eyes || []).includes(eyeKey);
}

function latestReportSummaryForEye(eyeKey) {
  return (overview.value?.reports || []).find((r) => r.eye === eyeKey) || null;
}

function friendlyLevelTone(level, carePriority) {
  return getPatientLevelMeta(level, carePriority);
}

function scrollChatSmoothly() {
  if (scrollRafId) return;
  scrollRafId = requestAnimationFrame(() => {
    scrollRafId = 0;
    const el = chatScrollRef.value;
    if (!el) return;
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 160;
    if (nearBottom || sending.value) {
      el.scrollTop = el.scrollHeight;
    }
  });
}

async function loadPatientData({ initial = false } = {}) {
  const phone = appState.patientPhone || appState.activePatientPhone;
  if (!phone) {
    initialLoading.value = false;
    refreshingOverview.value = false;
    needsLoginPrompt.value = true;
    demoList.value = await listPatients().catch(() => []);
    return;
  }
  if (!appState.patientPhone) {
    setPatientPhone(phone);
  }
  needsLoginPrompt.value = false;
  if (initial && !overview.value) {
    initialLoading.value = true;
  } else {
    refreshingOverview.value = true;
  }
  try {
    const data = await getPatientOverview(phone);
    if (!data) {
      setPatientPhone("");
      needsLoginPrompt.value = true;
      demoList.value = await listPatients().catch(() => []);
      return;
    }
    overview.value = data;

    const leftSum = latestReportSummaryForEye("left");
    const rightSum = latestReportSummaryForEye("right");
    const [leftDet, rightDet] = await Promise.all([
      leftSum ? getReportDetail(leftSum.report_id) : Promise.resolve(null),
      rightSum ? getReportDetail(rightSum.report_id) : Promise.resolve(null),
    ]);
    eyeReports.value = { left: leftDet, right: rightDet };

    if (!selectedArchiveId.value && data.reports?.length) {
      await selectArchiveReport(data.reports[0].report_id);
    }
  } finally {
    initialLoading.value = false;
    refreshingOverview.value = false;
  }
}

async function quickLoginAs(phone) {
  setPatientPhone(phone);
  await loadPatientData({ initial: true });
}

async function selectArchiveReport(reportId) {
  selectedArchiveId.value = reportId;
  selectedArchiveDetail.value = await getReportDetail(reportId);
}

async function analyzeEyeNow(eyeKey) {
  if (analyzingEye.value || sending.value) return;
  analyzingEye.value = eyeKey;
  const eyeCn = eyeKey === "left" ? "左眼" : "右眼";
  try {
    await sendChat({
      action: "report_or_diagnose",
      eye: eyeKey,
      query: `帮我看一下我${eyeCn}的最新检查报告`,
      switchToChat: true,
    });
    await loadPatientData();
  } finally {
    analyzingEye.value = "";
  }
}

function buildChatHistoryPayload() {
  return messages.value
    .filter((m) => m.id !== "welcome-p" && !m.streaming && (m.text || "").trim())
    .slice(-8)
    .map((m) => ({
      role: m.who === "user" ? "user" : "assistant",
      content: String(m.text || "").trim().slice(0, 1000),
    }));
}

async function sendChat(payload) {
  const text = (payload.query || "").trim();
  if (!text || sending.value) return;
  if (payload.switchToChat) {
    activeTab.value = "chat";
  }
  const effectiveAction = payload.action || chatMode.value || "auto";
  if (effectiveAction === "symptom" || effectiveAction === "education") {
    chatMode.value = effectiveAction;
  }
  const historyPayload = buildChatHistoryPayload();

  messages.value.push({
    id: `u-${Date.now()}-${Math.random()}`,
    who: "user",
    text,
  });

  messages.value.push({
    id: `a-${Date.now()}-${Math.random()}`,
    who: "agent",
    text: "",
    streaming: true,
    liveStep: { step: 1, total: 5, label: "正在连接您的眼健康档案..." },
    liveSteps: [{ step: 1, agent: "H1 · 档案调度", label: "正在连接您的眼健康档案..." }],
    reportUrl: "",
    agent_trace: [],
    citations: [],
    media_cards: [],
    inquiry_card: null,
    inquiry_submitted: false,
    urgent_detected: false,
    llm_status: "not_needed",
  });
  const msgIdx = messages.value.length - 1;
  await nextTick();
  scrollChatSmoothly();

  sending.value = true;
  const activeBackend = appState.backend;
  try {
    await streamPortalChat(
      {
        role: "patient",
        backend: activeBackend,
        session_id: appState.sessionIds[`patient_${activeBackend}`],
        phone: appState.patientPhone,
        action: effectiveAction,
        eye: payload.eye || "auto",
        query: text,
        history: historyPayload,
      },
      {
        onTrace: (st) => {
          const item = messages.value[msgIdx];
          item.liveStep = st;
          item.liveSteps = [...(item.liveSteps || []), st];
        },
        onDelta: (chunk) => {
          const item = messages.value[msgIdx];
          item.text += chunk;
          scrollChatSmoothly();
        },
        onReplace: (fullText) => {
          messages.value[msgIdx].text = fullText;
          scrollChatSmoothly();
        },
        onDone: async (data) => {
          const item = messages.value[msgIdx];
          item.streaming = false;
          if (!item.text && data?.reply) item.text = data.reply;
          item.reportUrl = normalizeLocalReportUrl(data?.patient_report_url);
          item.agent_trace = data?.agent_trace || [];
          item.citations = data?.citations || [];
          item.media_cards = data?.media_cards || [];
          item.inquiry_card =
            data?.inquiry_card ||
            (data?.media_cards || []).find((c) => c?.type === "inquiry_card") ||
            null;
          item.urgent_detected = Boolean(data?.urgent_detected);
          item.llm_status = data?.llm_status || "not_needed";

          if (data?.overview) {
            overview.value = data.overview;
            const leftSum = latestReportSummaryForEye("left");
            const rightSum = latestReportSummaryForEye("right");
            const [leftDet, rightDet] = await Promise.all([
              leftSum ? getReportDetail(leftSum.report_id) : Promise.resolve(null),
              rightSum ? getReportDetail(rightSum.report_id) : Promise.resolve(null),
            ]);
            eyeReports.value = { left: leftDet, right: rightDet };
            if (data.overview.reports?.length && !selectedArchiveId.value) {
              await selectArchiveReport(data.overview.reports[0].report_id);
            }
          }
          scrollChatSmoothly();
        },
        onError: (err) => {
          const item = messages.value[msgIdx];
          item.streaming = false;
          item.text = err?.reply || "暂时没有收到回复，请稍后重试。";
        },
      }
    );
  } catch {
    const item = messages.value[msgIdx];
    item.streaming = false;
    item.text = "网络连接不稳定，请确认本地健康服务正在运行后重试。";
  } finally {
    sending.value = false;
  }
}

function submitComposer() {
  const text = chatInput.value.trim();
  if (!text || sending.value) return;
  chatInput.value = "";
  sendChat({ query: text, action: chatMode.value || "auto", eye: "auto" });
}

function submitInquiryAnswers(msg, formattedText) {
  if (sending.value || msg.inquiry_submitted) return;
  msg.inquiry_submitted = true;
  sendChat({ query: formattedText, action: "symptom", eye: "auto" });
}

watch(() => messages.value.length, () => nextTick(scrollChatSmoothly));
onMounted(async () => {
  await loadPatientData({ initial: true });
  const initialQ = typeof route.query.q === "string" ? route.query.q.trim() : "";
  const initialAction =
    typeof route.query.action === "string" && ["auto", "symptom", "education", "report_or_diagnose"].includes(route.query.action)
      ? route.query.action
      : "auto";
  if (initialQ) {
    activeTab.value = "chat";
    if (initialAction !== "auto") chatMode.value = initialAction;
    chatInput.value = initialQ;
    router.replace({ path: "/patient" });
    if (patient.value) {
      chatInput.value = "";
      sendChat({ query: initialQ, action: initialAction, eye: "auto", switchToChat: true });
    }
  }
});
</script>

<template>
  <div class="relative flex h-full flex-col overflow-hidden bg-surface-pure">
    <OpticalLoader
      :visible="initialLoading"
      label="正在调取个人眼健康空间..."
    />

    <!-- Fallback Patient Picker if navigated directly without phone -->
    <div v-if="needsLoginPrompt && !initialLoading" class="mx-auto flex w-full max-w-2xl flex-1 items-center justify-center px-5 py-12">
      <section class="m3-surface w-full rounded-card p-7">
        <EmptyState
          variant="auth"
          title="选择健康档案"
          description="点选示例档案直接进入，或返回首页输入建档手机号。"
        >
          <div v-if="demoList.length" class="mt-2 flex flex-wrap justify-center gap-2.5">
            <button
              v-for="p in demoList"
              :key="p.phone"
              type="button"
              class="m3-pressable tabular-nums rounded-block bg-oat-low px-4 py-2 text-body-sm font-medium text-ink-main hover:bg-oat-surface"
              @click="quickLoginAs(p.phone)"
            >
              {{ p.name }} · {{ p.phone.slice(-4) }}
            </button>
          </div>
          <div class="mt-5 flex justify-center">
            <AppButton variant="primary" size="md" @click="router.push('/')">
              返回总入口
            </AppButton>
          </div>
        </EmptyState>
      </section>
    </div>

    <!-- Authenticated Patient Space -->
    <template v-else-if="!initialLoading && patient">
      <!-- Clean Secondary Sub-Nav Bar with Plain-Text Underline Tabs -->
      <div class="no-print h-12 shrink-0 border-b border-line-subtle bg-surface-pure">
        <div class="mx-auto flex h-full max-w-[1440px] items-center justify-between gap-4 px-5 sm:px-8">
          <div class="flex h-full min-w-0 items-center gap-6 sm:gap-8">
            <div class="flex min-w-0 items-center gap-2 text-body-sm">
              <span class="font-semibold text-ink-main">{{ patient.name }}</span>
              <span class="tabular-nums text-label text-ink-subtle">{{ patient.gender }} · {{ patient.age }}岁</span>
            </div>

            <nav role="tablist" aria-label="患者空间视图切换" class="hidden h-full items-stretch gap-5 md:flex">
              <button
                v-for="tab in tabs"
                :key="tab.id"
                type="button"
                role="tab"
                :aria-selected="activeTab === tab.id"
                class="relative inline-flex h-full items-center text-label whitespace-nowrap transition-colors"
                :class="
                  activeTab === tab.id
                    ? 'font-semibold text-ink-main after:absolute after:right-0 after:bottom-0 after:left-0 after:h-[2px] after:bg-sage-600'
                    : 'font-medium text-ink-muted hover:text-ink-main'
                "
                @click="activeTab = tab.id"
              >
                {{ tab.label }}
              </button>
            </nav>
          </div>

          <AppButton
            variant="ghost"
            size="sm"
            icon-only
            title="同步最新记录"
            aria-label="同步最新记录"
            @click="loadPatientData()"
          >
            <RefreshCw class="h-4 w-4" :class="refreshingOverview ? 'animate-spin' : ''" />
          </AppButton>
        </div>
      </div>

      <!-- Inner Scrollable Stage -->
      <div class="min-h-0 flex-1 overflow-hidden">
        <Transition name="page-fade" mode="out-in">
          <!-- TAB 1: OVERVIEW -->
          <div
            v-if="activeTab === 'overview'"
            key="overview"
            class="stable-scroll h-full overflow-y-auto px-4 py-6 pb-24 sm:px-6 md:pb-10"
          >
            <div class="mx-auto max-w-5xl space-y-6">
              <!-- Greeting & Summary Header (open white layout, zero gradient box) -->
              <section class="border-b border-line-subtle pb-6">
                <div class="flex flex-wrap items-center justify-between gap-4">
                  <h1 class="text-title font-bold text-ink-main sm:text-2xl">
                    {{ patient.name || "朋友" }}，{{ greeting }}
                  </h1>
                  <AppButton
                    variant="primary"
                    size="md"
                    @click="activeTab = 'chat'"
                  >
                    <MessageCircleHeart class="h-4 w-4" />
                    <span>咨询眼健康管家</span>
                  </AppButton>
                </div>

                <div class="mt-5 grid grid-cols-3 gap-4 pt-2">
                  <div>
                    <div class="text-caption text-ink-subtle">下次复查</div>
                    <div class="mt-0.5 text-body-sm font-semibold text-sage-800 sm:text-body">
                      {{ overviewSummary.followupText }}
                    </div>
                  </div>
                  <div>
                    <div class="text-caption text-ink-subtle">待解读照片</div>
                    <div
                      class="tabular-nums mt-0.5 text-body-sm font-semibold sm:text-body"
                      :class="overviewSummary.pendingCount > 0 ? 'text-apricot-700' : 'text-ink-main'"
                    >
                      {{ overviewSummary.pendingCount }} 张
                    </div>
                  </div>
                  <div>
                    <div class="text-caption text-ink-subtle">最近检查</div>
                    <div class="tabular-nums mt-0.5 text-body-sm font-semibold text-ink-main sm:text-body">
                      {{ overviewSummary.latestDate }}
                    </div>
                  </div>
                </div>
              </section>

              <!-- Left & Right Eye Cards -->
              <div class="grid grid-cols-1 gap-5 md:grid-cols-2">
                <article
                  v-for="eyeKey in ['left', 'right']"
                  :key="eyeKey"
                  class="m3-surface flex flex-col justify-between rounded-card p-6"
                >
                  <div>
                    <div class="flex items-center justify-between gap-2">
                      <div class="flex items-center gap-3">
                        <div
                          v-if="eyeReports[eyeKey]?.urls?.original_url"
                          class="h-11 w-11 shrink-0 overflow-hidden rounded-full border border-line-warm bg-night-stage"
                        >
                          <img
                            :src="normalizeMediaUrl(eyeReports[eyeKey].urls.original_url)"
                            :alt="`${eyeKey === 'left' ? '左眼' : '右眼'}缩略图`"
                            class="h-full w-full object-cover"
                          />
                        </div>
                        <div
                          v-else
                          class="flex h-11 w-11 shrink-0 items-center justify-center rounded-full border border-line-warm bg-oat-low text-ink-subtle"
                          aria-hidden="true"
                        >
                          <Eye class="h-5 w-5" />
                        </div>
                        <h2 class="text-title-sm font-semibold text-ink-main">
                          {{ eyeKey === "left" ? "左眼 OS" : "右眼 OD" }}
                        </h2>
                      </div>

                      <span
                        v-if="hasPendingEye(eyeKey)"
                        class="inline-flex items-center gap-1 rounded-full bg-apricot-soft px-3 py-1 text-caption font-semibold text-apricot-700"
                      >
                        <Sparkles class="h-3.5 w-3.5" />
                        新照片待解读
                      </span>
                      <span
                        v-else-if="eyeReports[eyeKey]"
                        class="inline-flex items-center gap-1 rounded-full border px-3 py-1 text-caption font-semibold"
                        :class="
                          friendlyLevelTone(
                            eyeReports[eyeKey].care_plan?.clinical_decision?.level,
                            eyeReports[eyeKey].care_priority
                          ).tone
                        "
                      >
                        <component
                          :is="
                            friendlyLevelTone(
                              eyeReports[eyeKey].care_plan?.clinical_decision?.level,
                              eyeReports[eyeKey].care_priority
                            ).icon
                          "
                          class="h-3.5 w-3.5 shrink-0"
                        />
                        <span>
                          {{
                            friendlyLevelTone(
                              eyeReports[eyeKey].care_plan?.clinical_decision?.level,
                              eyeReports[eyeKey].care_priority
                            ).label
                          }}
                        </span>
                      </span>
                      <span v-else class="rounded-full bg-oat-low px-3 py-1 text-caption text-ink-subtle">
                        暂无照片
                      </span>
                    </div>

                    <p
                      v-if="hasPendingEye(eyeKey) && latestImageForEye(eyeKey)?.note"
                      class="mt-4 rounded-block bg-apricot-tint px-4 py-3 text-body-sm text-apricot-700"
                    >
                      {{ latestImageForEye(eyeKey).note }}
                    </p>

                    <div v-if="eyeReports[eyeKey]" class="mt-4 space-y-3">
                      <!-- Clean Visual Follow-up Block (No redundant micro-headers or duplicate destination) -->
                      <div class="flex items-start gap-3 rounded-block bg-oat-low px-4 py-3.5">
                        <CalendarClock class="mt-0.5 h-4 w-4 shrink-0 text-sage-700" />
                        <div class="min-w-0 flex-1">
                          <div class="text-body font-semibold text-ink-main">
                            {{ eyeReports[eyeKey].care_plan?.followup_time || "请按医嘱定期复查" }}
                          </div>
                          <div class="tabular-nums mt-0.5 text-label text-ink-muted">
                            {{ eyeReports[eyeKey].care_plan?.clinical_decision?.destination || "眼科门诊" }}
                            · 检查于 {{ eyeReports[eyeKey].analyzed_utc?.slice(0, 10) }}
                          </div>
                        </div>
                      </div>

                      <p
                        v-if="eyeReports[eyeKey].comparison?.patient_note"
                        class="rounded-block bg-sage-tint/70 px-4 py-3 text-body-sm leading-relaxed text-sage-800"
                      >
                        {{ eyeReports[eyeKey].comparison.patient_note }}
                      </p>

                      <div
                        v-if="eyeReports[eyeKey].extended_findings"
                        class="flex flex-wrap gap-1.5 text-caption"
                      >
                        <span
                          v-if="eyeReports[eyeKey].extended_findings.optic_disc"
                          :title="`垂直杯盘比参考值 ${eyeReports[eyeKey].extended_findings.optic_disc.vcdr.toFixed(2)}`"
                          class="rounded-full bg-oat-low px-2.5 py-0.5 font-medium text-ink-muted"
                        >
                          {{ eyeReports[eyeKey].extended_findings.optic_disc.label || "视神经形态正常" }}
                        </span>
                        <span
                          v-if="eyeReports[eyeKey].extended_findings.media_clarity"
                          class="rounded-full bg-oat-low px-2.5 py-0.5 font-medium text-ink-muted"
                        >
                          {{ eyeReports[eyeKey].extended_findings.media_clarity.label }}
                        </span>
                      </div>
                    </div>

                    <p v-else-if="!hasPendingEye(eyeKey)" class="mt-5 text-body-sm text-ink-muted">
                      医院拍片完成后将自动同步至此。
                    </p>
                  </div>

                  <div class="mt-5 flex flex-wrap gap-2.5 border-t border-line-subtle pt-4">
                    <AppButton
                      v-if="hasPendingEye(eyeKey)"
                      variant="accent"
                      size="md"
                      class="flex-1"
                      :disabled="Boolean(analyzingEye)"
                      @click="analyzeEyeNow(eyeKey)"
                    >
                      <Sparkles class="h-4 w-4" />
                      <span>{{ analyzingEye === eyeKey ? "分析中..." : "立即解读新照片" }}</span>
                    </AppButton>

                    <AppButton
                      v-if="eyeReports[eyeKey] && !hasPendingEye(eyeKey)"
                      variant="primary"
                      size="md"
                      class="flex-1"
                      @click="analyzeEyeNow(eyeKey)"
                    >
                      <span>问问管家</span>
                      <ArrowRight class="h-4 w-4" />
                    </AppButton>

                    <AppButton
                      v-if="eyeReports[eyeKey]"
                      variant="secondary"
                      size="md"
                      @click="
                        openReportPreview(
                          eyeReports[eyeKey].urls?.patient_report_url,
                          `${patient.name || ''}${eyeKey === 'left' ? '左眼' : '右眼'}个人眼健康解读单`
                        )
                      "
                    >
                      <FileText class="h-4 w-4 text-sage-700" />
                      <span>PDF 报告</span>
                    </AppButton>
                  </div>
                </article>
              </div>

              <!-- Interactive Vision Self-Check Hub -->
              <section class="m3-surface flex flex-wrap items-center justify-between gap-4 rounded-card bg-card-warm px-6 py-5">
                <div class="flex flex-wrap items-center gap-2.5">
                  <h2 class="text-title-sm font-semibold text-ink-main">居家视力自测</h2>
                  <span
                    v-if="recommendAmsler"
                    class="rounded-full bg-apricot-soft px-2.5 py-0.5 text-caption font-semibold text-apricot-700"
                  >
                    建议加测方格表
                  </span>
                </div>
                <div class="flex flex-wrap gap-2.5">
                  <AppButton
                    variant="primary"
                    size="md"
                    @click="openSelfCheck('amsler')"
                  >
                    <Grid3x3 class="h-4 w-4" />
                    <span>黄斑阿姆斯勒方格表</span>
                  </AppButton>
                  <AppButton
                    variant="secondary"
                    size="md"
                    @click="openSelfCheck('dryeye')"
                  >
                    <Droplets class="h-4 w-4 text-apricot-700" />
                    <span>干眼与视疲劳自评</span>
                  </AppButton>
                </div>
              </section>

              <!-- Smart Inquiry & Medical Science Quick Hub -->
              <section class="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div class="m3-surface flex flex-col justify-between rounded-card border-apricot-200/80 bg-apricot-tint/35 p-5">
                  <div>
                    <h2 class="text-title-sm font-semibold text-ink-main">智能问诊</h2>
                    <p class="mt-2 text-body-sm leading-relaxed text-ink-muted">
                      眼睛发糊、干涩发痒、眼前黑影或看直线发弯，都可以直接告诉我，帮您理清挂号科室和检查方向。
                    </p>
                  </div>
                  <div class="mt-4 flex flex-wrap gap-2">
                    <AppButton variant="primary" size="sm" @click="openCompanionMode('symptom')">
                      <MessageCircleHeart class="h-4 w-4" />
                      <span>开始智能问诊</span>
                    </AppButton>
                    <AppButton
                      variant="secondary"
                      size="sm"
                      @click="sendChat({ ...inquiryQuickPrompts[0], switchToChat: true })"
                    >
                      <span>眼睛发糊问诊</span>
                    </AppButton>
                  </div>
                </div>

                <div class="m3-surface flex flex-col justify-between rounded-card border-sage-200/80 bg-sage-tint/40 p-5">
                  <div>
                    <h2 class="text-title-sm font-semibold text-ink-main">医学科普</h2>
                    <p class="mt-2 text-body-sm leading-relaxed text-ink-muted">
                      看懂体检单上的常见名词，了解青光眼、白内障、干眼症与日常护眼常识。
                    </p>
                  </div>
                  <div class="mt-4 flex flex-wrap gap-2">
                    <AppButton variant="secondary" size="sm" @click="openCompanionMode('education')">
                      <Sparkles class="h-4 w-4 text-sage-700" />
                      <span>问医学科普</span>
                    </AppButton>
                    <AppButton
                      variant="ghost"
                      size="sm"
                      @click="router.push({ path: '/knowledge', query: { role: 'patient', mode: 'education' } })"
                    >
                      <span>进入知识库</span>
                      <ArrowRight class="h-3.5 w-3.5" />
                    </AppButton>
                  </div>
                </div>
              </section>

              <!-- Unified Care Guidance & Emergency Signals Card (Clean architectural split, no AI left-border pink box) -->
              <section class="m3-surface grid grid-cols-1 divide-y divide-line-subtle rounded-card md:grid-cols-2 md:divide-x md:divide-y-0">
                <div class="p-6">
                  <h2 class="text-title-sm font-semibold text-ink-main">日常护眼与慢病管理</h2>
                  <ol class="mt-3 list-decimal space-y-2 pl-5 text-body-sm leading-relaxed text-ink-muted">
                    <li>保持血糖、血压平稳，减少微血管损伤风险。</li>
                    <li>避免关灯长时间看屏，连续用眼 40 分钟远眺休息。</li>
                    <li>复查时携带既往报告，便于纵向对照变化。</li>
                  </ol>
                </div>

                <div class="p-6">
                  <div class="flex items-center gap-2.5">
                    <span class="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-rose-soft text-rose-700">
                      <AlertTriangle class="h-4 w-4" />
                    </span>
                    <h2 class="text-title-sm font-semibold text-ink-main">何时需要立即眼科急诊</h2>
                  </div>
                  <p class="mt-3 text-body-sm leading-relaxed text-ink-muted">
                    若突然出现<strong class="font-semibold text-ink-main">眼前大量黑影飘动、频繁闪光感、视野如黑幕遮挡，或视力骤降伴明显眼痛头痛</strong>，请停止剧烈活动并立刻前往眼科急诊排查。
                  </p>
                </div>
              </section>
            </div>
          </div>

          <!-- TAB 2: DOCUMENT-FLOW COMPANION CHAT + LIVE ARCHIVE CONTEXT SIDEBAR -->
          <div
            v-else-if="activeTab === 'chat'"
            key="chat"
            class="flex h-full overflow-hidden bg-surface-pure pb-16 md:pb-0"
          >
            <!-- Left Context Sidebar (desktop): see bilateral summary & ask directly without tab-hopping -->
            <aside
              aria-label="档案速览与快捷追问"
              class="stable-scroll hidden w-[268px] shrink-0 flex-col justify-between overflow-y-auto border-r border-line-subtle bg-cream-canvas p-5 lg:flex"
            >
              <div class="space-y-6">
                <div>
                  <h2 class="text-caption font-semibold text-ink-subtle">当前检查速览</h2>
                  <dl class="mt-3 space-y-2 text-label">
                    <div class="flex items-baseline justify-between gap-2">
                      <dt class="text-ink-subtle">下次复查</dt>
                      <dd class="font-medium text-ink-main">{{ overviewSummary.followupText }}</dd>
                    </div>
                    <div class="flex items-baseline justify-between gap-2">
                      <dt class="text-ink-subtle">最近检查</dt>
                      <dd class="tabular-nums font-medium text-ink-main">{{ overviewSummary.latestDate }}</dd>
                    </div>
                  </dl>
                </div>

                <div class="space-y-2 border-t border-line-subtle pt-5">
                  <h2 class="text-caption font-semibold text-ink-subtle">双眼状态</h2>
                  <div
                    v-for="eyeKey in ['left', 'right']"
                    :key="eyeKey"
                    class="rounded-block bg-surface-pure p-3"
                  >
                    <div class="flex items-center justify-between gap-2">
                      <span class="text-label font-semibold text-ink-main">
                        {{ eyeKey === "left" ? "左眼 OS" : "右眼 OD" }}
                      </span>
                      <button
                        v-if="eyeReports[eyeKey]?.urls?.patient_report_url"
                        type="button"
                        class="text-caption font-medium text-sage-600 transition-opacity hover:opacity-75"
                        @click="
                          openReportPreview(
                            eyeReports[eyeKey].urls.patient_report_url,
                            `${eyeKey === 'left' ? '左眼' : '右眼'}检查解读单`
                          )
                        "
                      >
                        看报告
                      </button>
                    </div>
                    <p
                      v-if="hasPendingEye(eyeKey)"
                      class="mt-1 text-caption font-medium text-apricot-700"
                    >
                      有新照片待解读
                    </p>
                    <p
                      v-else-if="eyeReports[eyeKey]"
                      class="mt-1 text-caption text-ink-muted"
                    >
                      {{
                        friendlyLevelTone(
                          eyeReports[eyeKey].care_plan?.clinical_decision?.level,
                          eyeReports[eyeKey].care_priority
                        ).label
                      }}
                    </p>
                    <p v-else class="mt-1 text-caption text-ink-subtle">暂无检查记录</p>
                  </div>
                </div>

                <div class="border-t border-line-subtle pt-5">
                  <h2 class="text-caption font-semibold text-apricot-700">智能问诊（症状咨询）</h2>
                  <div class="mt-2 flex flex-col gap-1">
                    <button
                      v-for="item in inquiryQuickPrompts"
                      :key="item.label"
                      type="button"
                      :disabled="sending"
                      class="group flex items-center justify-between gap-2 rounded-block px-2.5 py-1.5 text-left text-label text-ink-muted transition-colors hover:bg-oat-surface hover:text-ink-main disabled:opacity-45"
                      @click="sendChat(item)"
                    >
                      <span class="truncate">{{ item.label }}</span>
                      <ArrowRight class="h-3.5 w-3.5 shrink-0 text-ink-subtle opacity-0 transition-opacity group-hover:opacity-100" />
                    </button>
                  </div>
                </div>

                <div class="border-t border-line-subtle pt-5">
                  <h2 class="text-caption font-semibold text-sage-700">医学科普（日常护眼）</h2>
                  <div class="mt-2 flex flex-col gap-1">
                    <button
                      v-for="item in scienceQuickPrompts"
                      :key="item.label"
                      type="button"
                      :disabled="sending"
                      class="group flex items-center justify-between gap-2 rounded-block px-2.5 py-1.5 text-left text-label text-ink-muted transition-colors hover:bg-oat-surface hover:text-ink-main disabled:opacity-45"
                      @click="sendChat(item)"
                    >
                      <span class="truncate">{{ item.label }}</span>
                      <ArrowRight class="h-3.5 w-3.5 shrink-0 text-ink-subtle opacity-0 transition-opacity group-hover:opacity-100" />
                    </button>
                  </div>
                </div>

                <div class="border-t border-line-subtle pt-5">
                  <h2 class="text-caption font-semibold text-ink-subtle">检查报告</h2>
                  <div class="mt-2 flex flex-col gap-1">
                    <button
                      type="button"
                      :disabled="sending"
                      class="group flex items-center justify-between gap-2 rounded-block px-2.5 py-1.5 text-left text-label text-ink-muted transition-colors hover:bg-oat-surface hover:text-ink-main disabled:opacity-45"
                      @click="sendChat({ action: 'report_or_diagnose', eye: 'left', query: '能帮我解读一下我左眼的最新检查结果吗？' })"
                    >
                      <span class="truncate">解读左眼最新检查</span>
                      <ArrowRight class="h-3.5 w-3.5 shrink-0 text-ink-subtle opacity-0 transition-opacity group-hover:opacity-100" />
                    </button>
                  </div>
                </div>
              </div>

              <button
                type="button"
                class="mt-6 flex items-center justify-between border-t border-line-subtle pt-4 text-caption font-medium text-ink-muted transition-colors hover:text-ink-main"
                @click="activeTab = 'archive'"
              >
                <span>查看完整历次影像</span>
                <ArrowRight class="h-3.5 w-3.5" />
              </button>
            </aside>

            <!-- Right Full-Height Document Stream Chat -->
            <div class="flex min-w-0 flex-1 flex-col bg-surface-pure">
              <div ref="chatScrollRef" aria-live="polite" class="stable-scroll flex-1 overflow-y-auto">
                <div class="mx-auto w-full max-w-[720px] space-y-7 px-5 py-7 sm:px-8">
                  <div
                    v-for="msg in messages"
                    :key="msg.id"
                    class="msg-animate-in flex flex-col"
                    :class="msg.who === 'user' ? 'items-end' : 'items-start'"
                  >
                    <!-- User turn: light neutral pill block, no heavy dark solid slab -->
                    <div
                      v-if="msg.who === 'user'"
                      class="max-w-[78%] rounded-card bg-oat-low px-4 py-2.5 text-body leading-relaxed text-ink-main"
                    >
                      {{ msg.text }}
                    </div>

                    <!-- Assistant turn: open document-style prose directly on white surface (no bubble frame, no repeated avatar) -->
                    <article v-else class="w-full min-w-0 text-body">
                      <div
                        v-if="msg.urgent_detected"
                        class="mb-3.5 flex items-center gap-2 rounded-block bg-rose-soft px-3.5 py-2.5 text-label font-medium text-rose-700"
                      >
                        <AlertTriangle class="h-4 w-4 shrink-0" />
                        <span>检测到眼科急症信号，请优先前往眼科急诊面诊。</span>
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
                        class="md-prose text-body text-ink-main"
                        :class="msg.streaming ? 'streaming-caret' : ''"
                        v-html="renderSafeMarkdown(msg.text)"
                      />

                      <InquiryCard
                        v-if="!msg.streaming && msg.inquiry_card"
                        :card="msg.inquiry_card"
                        :disabled="sending"
                        :submitted="Boolean(msg.inquiry_submitted)"
                        @submit="(text) => submitInquiryAnswers(msg, text)"
                      />

                      <RichMediaCards
                        v-if="!msg.streaming && msg.media_cards?.length"
                        :cards="msg.media_cards"
                        role="patient"
                      />

                      <div
                        v-if="msg.reportUrl"
                        class="mt-4 flex items-center justify-between gap-3 rounded-block bg-oat-low px-4 py-3"
                      >
                        <span class="text-body-sm font-medium text-ink-main">已生成个人眼健康解读单</span>
                        <AppButton
                          variant="secondary"
                          size="sm"
                          @click="openReportPreview(msg.reportUrl, '个人眼健康解读单')"
                        >
                          <FileText class="h-3.5 w-3.5 text-sage-600" />
                          <span>打开报告</span>
                        </AppButton>
                      </div>

                      <ThinkingCapsule
                        v-if="!msg.streaming || msg.text"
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
              </div>

              <div class="mx-auto flex w-full max-w-[720px] flex-wrap items-center justify-between gap-2 px-5 pt-2 sm:px-8">
                <div role="radiogroup" aria-label="对话场景模式" class="flex flex-wrap items-center gap-1.5">
                  <button
                    v-for="mode in chatModeOptions"
                    :key="mode.value"
                    type="button"
                    :disabled="sending"
                    class="m3-pressable rounded-chip px-2.5 py-1 text-caption font-medium transition-colors"
                    :class="
                      chatMode === mode.value
                        ? mode.value === 'symptom'
                          ? 'bg-apricot-tint font-semibold text-apricot-700'
                          : 'bg-sage-soft font-semibold text-sage-800'
                        : 'bg-oat-low text-ink-muted hover:bg-oat-surface hover:text-ink-main'
                    "
                    @click="chatMode = mode.value"
                  >
                    {{ mode.label }}
                  </button>
                </div>
                <button
                  v-if="messages.length > 1"
                  type="button"
                  :disabled="sending"
                  class="text-caption font-medium text-ink-subtle transition-colors hover:text-ink-main disabled:opacity-40"
                  @click="resetChatConversation"
                >
                  开始新对话
                </button>
              </div>

              <ChatComposer
                v-model="chatInput"
                input-id="patientChatInput"
                :disabled="sending"
                :quick-prompts="messages.length <= 2 ? quickPrompts : []"
                frameless
                :placeholder="activeChatPlaceholder"
                @submit="submitComposer"
                @pick-prompt="sendChat"
              />
            </div>
          </div>

          <!-- TAB 3: ARCHIVE & INTERACTIVE FUNDUS COMPARATOR -->
          <div
            v-else
            key="archive"
            class="stable-scroll h-full overflow-y-auto px-4 py-6 pb-24 sm:px-6 md:pb-10"
          >
            <div class="mx-auto grid max-w-6xl grid-cols-1 gap-5 lg:grid-cols-[280px_1fr]">
              <section class="no-print m3-surface rounded-card p-4">
                <h2 class="mb-3 px-1 text-title-sm font-semibold text-ink-main">历次检查</h2>
                <EmptyState
                  v-if="!overview?.reports?.length"
                  variant="archive"
                  title="暂无归档报告"
                />
                <ul v-else class="space-y-1.5">
                  <li v-for="rep in overview.reports" :key="rep.report_id">
                    <button
                      type="button"
                      class="m3-pressable w-full rounded-chip px-3.5 py-3 text-left transition-colors"
                      :class="
                        selectedArchiveId === rep.report_id
                          ? 'bg-sage-soft/75 text-sage-800'
                          : 'hover:bg-oat-low'
                      "
                      @click="selectArchiveReport(rep.report_id)"
                    >
                      <div class="flex items-center justify-between text-body-sm font-semibold text-ink-main">
                        <span class="flex items-center gap-2">
                          <span
                            class="h-2 w-2 shrink-0 rounded-full"
                            :class="friendlyLevelTone(rep.clinical_level, rep.care_priority).dotClass"
                            aria-hidden="true"
                          />
                          <span>{{ rep.eye === "left" ? "左眼 OS" : "右眼 OD" }}</span>
                        </span>
                        <span class="tabular-nums text-caption font-normal text-ink-subtle">
                          {{ rep.analyzed_utc?.slice(0, 10) }}
                        </span>
                      </div>
                      <p class="mt-0.5 pl-4 text-caption text-ink-muted">
                        {{ friendlyLevelTone(rep.clinical_level, rep.care_priority).label }}
                      </p>
                    </button>
                  </li>
                </ul>
              </section>

              <section class="m3-surface rounded-card p-6">
                <EmptyState
                  v-if="!selectedArchiveDetail"
                  variant="archive"
                  title="选择左侧记录查看详情"
                />

                <div v-else class="space-y-5">
                  <div class="flex flex-wrap items-center justify-between gap-3 border-b border-line-subtle pb-4">
                    <div class="flex items-baseline gap-3">
                      <h2 class="text-title font-bold text-ink-main">
                        {{ selectedArchiveDetail.eye === "left" ? "左眼" : "右眼" }}检查解读
                      </h2>
                      <span class="tabular-nums text-body-sm text-ink-muted">
                        {{ selectedArchiveDetail.analyzed_utc?.slice(0, 10) }}
                      </span>
                    </div>
                    <AppButton
                      variant="primary"
                      size="md"
                      class="no-print"
                      @click="openReportPreview(selectedArchiveDetail.urls?.patient_report_url, '个人眼健康解读单（A4打印版）')"
                    >
                      <FileText class="h-4 w-4" />
                      <span>打印 / 导出 PDF</span>
                    </AppButton>
                  </div>

                  <FundusComparator
                    :original-url="normalizeMediaUrl(selectedArchiveDetail.urls?.original_url)"
                    :overlay-url="normalizeMediaUrl(selectedArchiveDetail.urls?.overlay_url)"
                    :has-overlay="Boolean(selectedArchiveDetail.has_overlay)"
                    title="眼底影像对照"
                    :subtitle="selectedArchiveDetail.analyzed_utc?.slice(0, 10)"
                    :legend="selectedArchiveDetail.screening?.visual_report?.legend || []"
                    size="md"
                  />

                  <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    <div class="rounded-block bg-oat-low p-4">
                      <div class="text-caption text-ink-subtle">建议科室与复查时间</div>
                      <p class="mt-1 text-body font-semibold text-sage-800">
                        {{ selectedArchiveDetail.care_plan?.clinical_decision?.destination || "眼科门诊" }} ·
                        {{ selectedArchiveDetail.care_plan?.followup_time }}
                      </p>
                    </div>
                    <div v-if="selectedArchiveDetail.comparison?.patient_note" class="rounded-block bg-sage-tint p-4">
                      <div class="text-caption text-sage-700">纵向对比</div>
                      <p class="mt-1 text-body-sm leading-relaxed text-sage-800">
                        {{ selectedArchiveDetail.comparison.patient_note }}
                      </p>
                    </div>
                  </div>

                  <div
                    v-if="selectedArchiveDetail.extended_findings"
                    class="grid grid-cols-1 divide-y divide-line-subtle rounded-block border border-line-subtle bg-surface-pure sm:grid-cols-3 sm:divide-x sm:divide-y-0"
                  >
                    <div v-if="selectedArchiveDetail.extended_findings.optic_disc" class="p-4">
                      <div class="text-label font-semibold text-ink-main">视神经形态</div>
                      <p class="mt-1 text-body-sm leading-relaxed text-ink-muted">
                        {{ selectedArchiveDetail.extended_findings.optic_disc.patient_hint }}
                      </p>
                    </div>
                    <div v-if="selectedArchiveDetail.extended_findings.media_clarity" class="p-4">
                      <div class="text-label font-semibold text-ink-main">屈光透亮度</div>
                      <p class="mt-1 text-body-sm leading-relaxed text-ink-muted">
                        {{ selectedArchiveDetail.extended_findings.media_clarity.patient_hint }}
                      </p>
                    </div>
                    <div v-if="selectedArchiveDetail.extended_findings.systemic_vascular" class="p-4">
                      <div class="text-label font-semibold text-ink-main">微血管与慢病</div>
                      <p class="mt-1 text-body-sm leading-relaxed text-ink-muted">
                        {{ selectedArchiveDetail.extended_findings.systemic_vascular.patient_hint }}
                      </p>
                    </div>
                  </div>

                  <div class="rounded-block border border-line-subtle bg-surface-pure p-5">
                    <div class="mb-2 text-label font-semibold text-ink-main">行动建议</div>
                    <ul class="list-disc space-y-1.5 pl-5 text-body-sm leading-relaxed text-ink-muted">
                      <li v-for="(act, idx) in selectedArchiveDetail.care_plan?.actions || []" :key="idx">
                        {{ act }}
                      </li>
                    </ul>
                    <div
                      v-if="selectedArchiveDetail.care_plan?.clinical_decision?.safety_note"
                      class="mt-4 flex items-start gap-2 border-t border-line-subtle pt-3 text-label leading-relaxed text-ink-muted"
                    >
                      <ShieldAlert class="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
                      <p>{{ selectedArchiveDetail.care_plan.clinical_decision.safety_note }}</p>
                    </div>
                  </div>
                </div>
              </section>
            </div>
          </div>
        </Transition>
      </div>

      <!-- Mobile Bottom Navigation -->
      <nav
        aria-label="移动端患者导航"
        class="no-print fixed right-0 bottom-0 left-0 z-30 flex items-center justify-around border-t border-line-warm bg-card-warm px-2 pt-1.5 pb-[max(0.5rem,env(safe-area-inset-bottom))] md:hidden"
      >
        <button
          v-for="tab in tabs"
          :key="tab.id"
          type="button"
          class="flex flex-col items-center gap-1 px-3 py-1 text-caption font-semibold"
          :class="activeTab === tab.id ? 'text-sage-800' : 'text-ink-subtle'"
          @click="activeTab = tab.id"
        >
          <span
            class="flex h-8 w-14 items-center justify-center rounded-full transition-colors"
            :class="activeTab === tab.id ? 'bg-sage-soft text-sage-800' : 'bg-transparent'"
          >
            <component :is="tab.icon" class="h-5 w-5" />
          </span>
          <span>{{ tab.short }}</span>
        </button>
      </nav>

      <VisionSelfCheckModal
        :open="selfCheckOpen"
        :initial-tool="selfCheckTool"
        @close="selfCheckOpen = false"
        @submit-check="(payload) => sendChat({ ...payload, switchToChat: true })"
      />
    </template>
  </div>
</template>
