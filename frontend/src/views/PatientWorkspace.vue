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
  CheckCircle2,
  Clock,
  ArrowRight,
  RefreshCw,
  Grid3x3,
  Droplets,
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
import FundusComparator from "../components/FundusComparator.vue";
import VisionSelfCheckModal from "../components/VisionSelfCheckModal.vue";
import OpticalLoader from "../components/ui/OpticalLoader.vue";
import ThinkingCapsule from "../components/ui/ThinkingCapsule.vue";
import ChatComposer from "../components/ui/ChatComposer.vue";
import RichMediaCards from "../components/ui/RichMediaCards.vue";

const route = useRoute();
const router = useRouter();
const tabs = [
  { id: "overview", label: "健康总览", icon: LayoutDashboard },
  { id: "chat", label: "眼健康管家", icon: MessageCircleHeart },
  { id: "archive", label: "检查档案", icon: FolderClock },
];
const activeTab = ref("overview");
const activeTabIndex = computed(() => Math.max(0, tabs.findIndex((t) => t.id === activeTab.value)));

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
const messages = ref([
  {
    id: "welcome-p",
    who: "agent",
    text: "您好！我是您的个人眼健康管家。您可以直接问我检查报告的意思、眼睛最近的变化，或者咨询任何日常护眼和眼部不适问题。",
    streaming: false,
    liveStep: null,
    liveSteps: [],
    agent_trace: [],
    citations: [],
  },
]);
const chatInput = ref("");
const sending = ref(false);
const chatScrollRef = ref(null);
let scrollRafId = 0;

const greeting = computed(() => {
  const hour = new Date().getHours();
  if (hour < 12) return "上午好";
  if (hour < 18) return "下午好";
  return "晚上好";
});

const patient = computed(() => overview.value?.patient || null);

const quickPrompts = [
  { label: "解读左眼最新检查", action: "report_or_diagnose", eye: "left", query: "能帮我解读一下我左眼的最新检查结果吗？" },
  { label: "眼前有黑影飘和闪光感", action: "symptom", eye: "auto", query: "我最近突然觉得眼前有黑影飘，还有闪光感，需要马上去医院吗？" },
  { label: "豹纹状眼底要紧吗", action: "education", eye: "auto", query: "体检报告写了豹纹状眼底和玻璃膜疣，这是不是严重眼病呀？" },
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
  if (carePriority === "retake_image") {
    return { label: "建议重拍清晰照片", tone: "bg-oat-low text-ink-main border-line-warm" };
  }
  if (level === "L4" || carePriority === "urgent_ophthalmology") {
    return { label: "建议尽快专科评估", tone: "bg-[#FDECEB] text-[#9E2A2B] border-[#F6C8C5]" };
  }
  if (level === "L3") {
    return { label: "建议预约专科复核", tone: "bg-apricot-tint text-apricot-700 border-apricot-soft" };
  }
  if (level === "L2") {
    return { label: "轻度关注 · 定期观察", tone: "bg-[#FBF6E2] text-[#7D6014] border-[#ECE0AE]" };
  }
  if (level === "L1") {
    return { label: "状态平稳 · 常规复查", tone: "bg-sage-tint text-sage-700 border-[#C9DEC9]" };
  }
  return { label: "待医生补充复核", tone: "bg-oat-low text-ink-muted border-line-warm" };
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

async function sendChat(payload) {
  const text = (payload.query || "").trim();
  if (!text || sending.value) return;
  if (payload.switchToChat) {
    activeTab.value = "chat";
  }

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
    liveStep: { step: 1, total: 4, label: "正在连接您的眼健康档案..." },
    liveSteps: [{ step: 1, agent: "H1 · 档案调度", label: "正在连接您的眼健康档案..." }],
    reportUrl: "",
    agent_trace: [],
    citations: [],
    media_cards: [],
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
        action: payload.action || "auto",
        eye: payload.eye || "auto",
        query: text,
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
          item.text = err?.reply || "暂时没有收到回复，请稍后重试或点击右上角状态切换到本地模式。";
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
  sendChat({ query: text, action: "auto", eye: "auto" });
}

watch(() => messages.value.length, () => nextTick(scrollChatSmoothly));
onMounted(async () => {
  await loadPatientData({ initial: true });
  const initialQ = typeof route.query.q === "string" ? route.query.q.trim() : "";
  if (initialQ) {
    activeTab.value = "chat";
    chatInput.value = initialQ;
    router.replace({ path: "/patient" });
    if (patient.value) {
      chatInput.value = "";
      sendChat({ query: initialQ, action: "auto", eye: "auto", switchToChat: true });
    }
  }
});
</script>

<template>
  <div class="relative flex h-full flex-col overflow-hidden bg-cream-canvas">
    <OpticalLoader
      :visible="initialLoading"
      label="正在调取您的个人眼健康空间..."
      sublabel="同步双目档案与既往复查记录"
    />

    <!-- Fallback Patient Picker if navigated directly without phone -->
    <div v-if="needsLoginPrompt && !initialLoading" class="mx-auto flex w-full max-w-3xl flex-1 items-center justify-center px-5 py-12">
      <section class="m3-surface w-full rounded-[32px] p-7 text-center">
        <h1 class="text-xl font-bold text-ink-main">选择您的健康档案进入个人空间</h1>
        <p class="mt-2 text-sm text-ink-muted">您可以直接点选体验档案，或返回总入口输入建档手机号。</p>
        <div v-if="demoList.length" class="mt-6 flex flex-wrap justify-center gap-2.5">
          <button
            v-for="p in demoList"
            :key="p.phone"
            type="button"
            class="m3-pressable rounded-2xl border border-line-warm bg-oat-low px-4 py-2.5 text-sm font-semibold text-ink-main hover:border-sage-600 hover:bg-sage-tint"
            @click="quickLoginAs(p.phone)"
          >
            {{ p.name }}（{{ p.phone.slice(-4) }}）
          </button>
        </div>
        <button
          type="button"
          class="m3-pressable mt-6 inline-flex min-h-10 items-center rounded-full bg-sage-600 px-5 text-xs font-bold text-white"
          @click="router.push('/')"
        >
          返回总入口登录
        </button>
      </section>
    </div>

    <!-- Authenticated Patient Space -->
    <template v-else-if="!initialLoading && patient">
      <!-- Fixed-Height Secondary Sub-Nav Bar with Sliding Pill -->
      <div class="h-12 shrink-0 border-b border-line-subtle bg-oat-low/65">
        <div class="mx-auto flex h-full max-w-6xl items-center justify-between gap-3 px-4 sm:px-6">
          <div class="flex min-w-0 items-center gap-2.5 text-xs">
            <span class="shrink-0 rounded-full bg-sage-soft px-3 py-1 font-bold text-sage-800">{{ patient.name }}</span>
            <span class="shrink-0 text-ink-muted">{{ patient.gender }} · {{ patient.age }}岁</span>
            <span v-if="patient.chronic_history" class="hidden truncate text-ink-subtle sm:inline">
              · {{ patient.chronic_history }}
            </span>
          </div>

          <div class="flex items-center gap-2">
            <div class="relative hidden grid-cols-3 rounded-full bg-card-warm p-1 shadow-2xs md:grid">
              <span
                aria-hidden="true"
                class="pointer-events-none absolute top-1 bottom-1 left-1 w-[calc(33.333%-2.67px)] rounded-full bg-sage-600 shadow-xs transition-transform duration-300 ease-[cubic-bezier(0.2,0,0,1)]"
                :style="{ transform: `translateX(${activeTabIndex * 100}%)` }"
              />
              <button
                v-for="(tab, idx) in tabs"
                :key="tab.id"
                type="button"
                class="relative z-10 inline-flex min-h-7 items-center justify-center gap-1.5 rounded-full px-3.5 text-xs font-semibold transition-colors duration-200"
                :class="activeTabIndex === idx ? 'text-white' : 'text-ink-muted hover:text-ink-main'"
                @click="activeTab = tab.id"
              >
                <component :is="tab.icon" class="h-3.5 w-3.5" />
                <span>{{ tab.label }}</span>
              </button>
            </div>

            <button
              type="button"
              class="m3-pressable inline-flex min-h-8 items-center gap-1 rounded-full border border-line-warm bg-card-warm px-2.5 text-xs font-semibold text-ink-muted hover:bg-oat-surface hover:text-ink-main"
              @click="loadPatientData()"
            >
              <RefreshCw class="h-3.5 w-3.5" :class="refreshingOverview ? 'animate-spin' : ''" />
              <span class="hidden sm:inline">同步</span>
            </button>
          </div>
        </div>
      </div>

      <!-- Inner Scrollable Stage -->
      <div class="min-h-0 flex-1 overflow-hidden">
        <Transition name="page-fade" mode="out-in">
          <!-- TAB 1: OVERVIEW -->
          <div
            v-if="activeTab === 'overview'"
            key="overview"
            class="stable-scroll h-full overflow-y-auto px-4 py-6 pb-20 sm:px-6 md:pb-8"
          >
            <div class="mx-auto max-w-5xl space-y-6">
              <section class="m3-surface rounded-[30px] bg-gradient-to-br from-card-warm via-card-warm to-apricot-tint/65 p-6 sm:p-7">
                <div class="flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <h1 class="text-2xl font-bold text-ink-main">
                      {{ patient.name || "朋友" }}，{{ greeting }}
                    </h1>
                    <p class="mt-1.5 text-sm text-ink-muted">
                      {{
                        overview?.pending_eyes?.length
                          ? "医院拍片室刚刚同步了您的新眼底照片，点击下方卡片即可立即流式解读。"
                          : "您的眼健康档案已与医院保持同步，可随时查看复查建议或与眼健康管家聊聊。"
                      }}
                    </p>
                  </div>
                  <button
                    type="button"
                    class="m3-pressable inline-flex min-h-11 items-center gap-2 rounded-full bg-sage-600 px-5 text-sm font-bold text-white shadow-xs hover:bg-sage-700"
                    @click="activeTab = 'chat'"
                  >
                    <MessageCircleHeart class="h-4 w-4" />
                    <span>咨询眼健康管家</span>
                  </button>
                </div>
              </section>

              <!-- Left & Right Eye Cards -->
              <!-- Interactive Vision Self-Check Hub (Amsler Grid & Dry Eye) -->
              <section class="m3-surface rounded-[28px] bg-gradient-to-r from-card-warm to-sage-tint/45 p-6">
                <div class="flex flex-wrap items-center justify-between gap-4">
                  <div class="max-w-xl">
                    <div class="flex flex-wrap items-center gap-2">
                      <h2 class="text-base font-bold text-ink-main">居家视功能互动自测舱</h2>
                      <span
                        v-if="recommendAmsler"
                        class="rounded-full bg-apricot-soft px-2.5 py-0.5 text-[11px] font-bold text-apricot-700"
                      >
                        结合您的眼底记录 · 推荐测一下黄斑方格表
                      </span>
                    </div>
                    <p class="mt-1 text-xs leading-relaxed text-ink-muted">
                      除了定期拍眼底彩照，您还可以随时用互动式阿姆斯勒方格表自查视物是否变形，或花 30 秒完成干眼与视疲劳自评，结果直接由管家结合档案解读。
                    </p>
                  </div>
                  <div class="flex flex-wrap gap-2.5">
                    <button
                      type="button"
                      class="m3-pressable inline-flex min-h-10 items-center gap-1.5 rounded-full bg-sage-600 px-4 text-xs font-bold text-white shadow-xs hover:bg-sage-700"
                      @click="openSelfCheck('amsler')"
                    >
                      <Grid3x3 class="h-3.5 w-3.5" />
                      <span>测黄斑阿姆斯勒方格表</span>
                    </button>
                    <button
                      type="button"
                      class="m3-pressable inline-flex min-h-10 items-center gap-1.5 rounded-full border border-line-warm bg-white px-4 text-xs font-semibold text-ink-main hover:bg-oat-low"
                      @click="openSelfCheck('dryeye')"
                    >
                      <Droplets class="h-3.5 w-3.5 text-apricot-700" />
                      <span>干眼与视疲劳自评</span>
                    </button>
                  </div>
                </div>
              </section>

              <div class="grid grid-cols-1 gap-5 md:grid-cols-2">
                <article
                  v-for="eyeKey in ['left', 'right']"
                  :key="eyeKey"
                  class="m3-surface m3-card-interactive flex flex-col justify-between rounded-[28px] p-6"
                >
                  <div>
                    <div class="flex items-center justify-between gap-2">
                      <div class="flex items-center gap-3">
                        <div
                          v-if="eyeReports[eyeKey]?.urls?.original_url"
                          class="h-11 w-11 shrink-0 overflow-hidden rounded-full border border-line-warm bg-black"
                        >
                          <img
                            :src="normalizeMediaUrl(eyeReports[eyeKey].urls.original_url)"
                            :alt="`${eyeKey === 'left' ? '左眼' : '右眼'}缩略图`"
                            class="h-full w-full object-cover"
                          />
                        </div>
                        <h2 class="text-lg font-bold text-ink-main">
                          {{ eyeKey === "left" ? "左眼（OS）" : "右眼（OD）" }}
                        </h2>
                      </div>

                      <span
                        v-if="hasPendingEye(eyeKey)"
                        class="inline-flex items-center gap-1 rounded-full bg-apricot-soft px-3 py-1 text-xs font-bold text-apricot-700"
                      >
                        <Clock class="h-3.5 w-3.5" />
                        有新照片待解读
                      </span>
                      <span
                        v-else-if="eyeReports[eyeKey]"
                        class="inline-flex items-center gap-1 rounded-full border px-3 py-1 text-xs font-semibold"
                        :class="
                          friendlyLevelTone(
                            eyeReports[eyeKey].care_plan?.clinical_decision?.level,
                            eyeReports[eyeKey].care_priority
                          ).tone
                        "
                      >
                        <CheckCircle2 class="h-3.5 w-3.5" />
                        {{
                          friendlyLevelTone(
                            eyeReports[eyeKey].care_plan?.clinical_decision?.level,
                            eyeReports[eyeKey].care_priority
                          ).label
                        }}
                      </span>
                      <span v-else class="rounded-full bg-oat-low px-3 py-1 text-xs text-ink-subtle">
                        暂无检查照片
                      </span>
                    </div>

                    <div
                      v-if="hasPendingEye(eyeKey)"
                      class="mt-4 rounded-2xl border border-apricot-soft bg-apricot-tint p-4 text-xs text-ink-main"
                    >
                      <p class="font-semibold text-apricot-700">拍片室已上传新拍摄照片</p>
                      <p class="mt-1 text-ink-muted">
                        {{ latestImageForEye(eyeKey)?.note || "点击下方按钮，系统将自动完成筛查并与既往检查对比。" }}
                      </p>
                    </div>

                    <div v-if="eyeReports[eyeKey]" class="mt-4 space-y-2.5 text-sm">
                      <div class="tabular-nums flex items-center justify-between text-xs text-ink-subtle">
                        <span>最近检查：{{ eyeReports[eyeKey].analyzed_utc?.slice(0, 10) }}</span>
                        <span>{{ eyeReports[eyeKey].care_plan?.clinical_decision?.destination || "眼科随访" }}</span>
                      </div>
                      <div
                        v-if="eyeReports[eyeKey].extended_findings"
                        class="flex flex-wrap gap-1.5 text-[11px]"
                      >
                        <span
                          v-if="eyeReports[eyeKey].extended_findings.optic_disc"
                          class="rounded-full bg-sage-tint px-2.5 py-0.5 font-medium text-sage-800"
                        >
                          视神经盘比例 {{ eyeReports[eyeKey].extended_findings.optic_disc.vcdr.toFixed(2) }}
                        </span>
                        <span
                          v-if="eyeReports[eyeKey].extended_findings.media_clarity"
                          class="rounded-full bg-oat-low px-2.5 py-0.5 font-medium text-ink-muted"
                        >
                          {{ eyeReports[eyeKey].extended_findings.media_clarity.label }}
                        </span>
                      </div>
                      <p class="rounded-2xl bg-oat-low/80 p-3.5 text-xs leading-relaxed text-ink-main">
                        <span class="font-bold">复查安排：</span>
                        {{ eyeReports[eyeKey].care_plan?.followup_time || "请按医嘱定期复查" }}
                      </p>
                      <p
                        v-if="eyeReports[eyeKey].comparison?.patient_note"
                        class="rounded-2xl bg-sage-tint/70 p-3.5 text-xs leading-relaxed text-sage-800"
                      >
                        {{ eyeReports[eyeKey].comparison.patient_note }}
                      </p>
                    </div>

                    <p v-else-if="!hasPendingEye(eyeKey)" class="mt-5 text-xs leading-relaxed text-ink-muted">
                      医院系统暂未收到您{{ eyeKey === "left" ? "左眼" : "右眼" }}的眼底照片，拍片后将自动同步到这里。
                    </p>
                  </div>

                  <div class="mt-5 flex flex-wrap gap-2.5 border-t border-line-subtle pt-4">
                    <button
                      v-if="hasPendingEye(eyeKey)"
                      type="button"
                      :disabled="Boolean(analyzingEye)"
                      class="m3-pressable inline-flex min-h-10 flex-1 items-center justify-center gap-1.5 rounded-full bg-apricot-500 px-4 text-xs font-bold text-white hover:bg-apricot-700 disabled:opacity-55"
                      @click="analyzeEyeNow(eyeKey)"
                    >
                      <Sparkles class="h-3.5 w-3.5" />
                      <span>{{ analyzingEye === eyeKey ? "正在为您分析..." : "立即解读新照片" }}</span>
                    </button>

                    <button
                      v-if="eyeReports[eyeKey]"
                      type="button"
                      class="m3-pressable inline-flex min-h-10 items-center gap-1.5 rounded-full bg-oat-low px-4 text-xs font-semibold text-sage-700 hover:bg-sage-soft"
                      @click="
                        openReportPreview(
                          eyeReports[eyeKey].urls?.patient_report_url,
                          `${patient.name || ''}${eyeKey === 'left' ? '左眼' : '右眼'}个人眼健康解读单`
                        )
                      "
                    >
                      <FileText class="h-3.5 w-3.5" />
                      <span>查看 / 打印 PDF</span>
                    </button>

                    <button
                      v-if="eyeReports[eyeKey] && !hasPendingEye(eyeKey)"
                      type="button"
                      class="m3-pressable inline-flex min-h-10 items-center gap-1 rounded-full border border-line-warm bg-white px-4 text-xs font-semibold text-ink-main hover:bg-oat-low"
                      @click="analyzeEyeNow(eyeKey)"
                    >
                      <span>问问管家</span>
                      <ArrowRight class="h-3.5 w-3.5" />
                    </button>
                  </div>
                </article>
              </div>

              <!-- Interactive Vision Self-Check Hub (Amsler Grid & Dry Eye) -->
              <section class="m3-surface rounded-[28px] bg-gradient-to-r from-card-warm to-sage-tint/45 p-6">
                <div class="flex flex-wrap items-center justify-between gap-4">
                  <div class="max-w-xl">
                    <div class="flex flex-wrap items-center gap-2">
                      <h2 class="text-base font-bold text-ink-main">居家视功能互动自测舱</h2>
                      <span
                        v-if="recommendAmsler"
                        class="rounded-full bg-apricot-soft px-2.5 py-0.5 text-[11px] font-bold text-apricot-700"
                      >
                        结合您的眼底记录 · 推荐测一下黄斑方格表
                      </span>
                    </div>
                    <p class="mt-1 text-xs leading-relaxed text-ink-muted">
                      除了定期拍眼底彩照，您还可以随时用互动式阿姆斯勒方格表自查视物是否变形，或花 30 秒完成干眼与视疲劳自评，结果直接由管家结合档案解读。
                    </p>
                  </div>
                  <div class="flex flex-wrap gap-2.5">
                    <button
                      type="button"
                      class="m3-pressable inline-flex min-h-10 items-center gap-1.5 rounded-full bg-sage-600 px-4 text-xs font-bold text-white shadow-xs hover:bg-sage-700"
                      @click="openSelfCheck('amsler')"
                    >
                      <Grid3x3 class="h-3.5 w-3.5" />
                      <span>测黄斑阿姆斯勒方格表</span>
                    </button>
                    <button
                      type="button"
                      class="m3-pressable inline-flex min-h-10 items-center gap-1.5 rounded-full border border-line-warm bg-white px-4 text-xs font-semibold text-ink-main hover:bg-oat-low"
                      @click="openSelfCheck('dryeye')"
                    >
                      <Droplets class="h-3.5 w-3.5 text-apricot-700" />
                      <span>干眼与视疲劳自评</span>
                    </button>
                  </div>
                </div>
              </section>

              <div class="grid grid-cols-1 gap-5 md:grid-cols-2">
                <section class="m3-surface rounded-[28px] p-6">
                  <h2 class="text-base font-bold text-ink-main">日常护眼与慢病管理提醒</h2>
                  <ul class="mt-3 space-y-2 text-xs leading-relaxed text-ink-muted">
                    <li>1. 保持血糖、血压平稳，避免指标剧烈波动损伤眼底微血管。</li>
                    <li>2. 避免关灯长时间低头看屏，用眼 40 分钟适当远眺休息。</li>
                    <li>3. 每次复查尽量携带既往眼底报告，方便医生纵向对照变化。</li>
                  </ul>
                </section>

                <section class="rounded-[28px] border border-[#F3D5D2] bg-[#FFF9F8] p-6 shadow-xs">
                  <div class="flex items-center gap-2 text-[#9E2A2B]">
                    <AlertTriangle class="h-4 w-4" />
                    <h2 class="text-base font-bold">出现以下信号请立即眼科急诊</h2>
                  </div>
                  <p class="mt-2.5 text-xs leading-relaxed text-[#7A3535]">
                    若突然出现眼前大量黑影飘动、频繁闪光感、视野像被黑幕遮挡，或视力骤降伴明显眼痛头痛，请停止剧烈活动并立刻前往眼科急诊排查。
                  </p>
                </section>
              </div>
            </div>
          </div>

          <!-- TAB 2: WARM STREAMING AI COMPANION CHAT -->
          <div
            v-else-if="activeTab === 'chat'"
            key="chat"
            class="flex h-full flex-col px-4 py-4 pb-20 sm:px-6 md:pb-5"
          >
            <div class="m3-surface mx-auto flex min-h-0 w-full max-w-4xl flex-1 flex-col overflow-hidden rounded-[30px]">
              <div ref="chatScrollRef" aria-live="polite" class="stable-scroll flex-1 space-y-5 overflow-y-auto px-5 py-6 sm:px-7">
                <div
                  v-for="msg in messages"
                  :key="msg.id"
                  class="msg-animate-in flex flex-col"
                  :class="msg.who === 'user' ? 'items-end' : 'items-start'"
                >
                  <div
                    v-if="msg.who === 'user'"
                    class="max-w-[82%] rounded-3xl rounded-br-md bg-sage-600 px-4 py-3 text-sm leading-relaxed text-white shadow-xs"
                  >
                    {{ msg.text }}
                  </div>

                  <article
                    v-else
                    class="w-full max-w-[92%] rounded-3xl rounded-bl-md border bg-white p-5 text-sm shadow-2xs"
                    :class="msg.urgent_detected ? 'border-red-300 ring-2 ring-red-100' : 'border-line-subtle'"
                  >
                    <div
                      v-if="msg.urgent_detected"
                      class="mb-3 flex items-start gap-2 rounded-2xl bg-[#FDECEB] px-3.5 py-2.5 text-xs font-semibold text-[#9E2A2B]"
                    >
                      <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0" />
                      <span>检测到眼科急症警示信号，请优先立即前往医院眼科急诊面诊。</span>
                    </div>

                    <ThinkingCapsule
                      v-if="msg.streaming && !msg.text"
                      :streaming="true"
                      :has-text="false"
                      :live-step="msg.liveStep"
                      :live-steps="msg.liveSteps"
                    />

                    <div
                      v-if="msg.text"
                      class="md-prose text-[14.5px] leading-relaxed text-ink-main"
                      :class="msg.streaming ? 'streaming-caret' : ''"
                      v-html="renderSafeMarkdown(msg.text)"
                    />

                    <RichMediaCards
                      v-if="!msg.streaming && msg.media_cards?.length"
                      :cards="msg.media_cards"
                    />

                    <div
                      v-if="msg.reportUrl"
                      class="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-apricot-soft bg-apricot-tint px-4 py-3"
                    >
                      <div class="text-xs">
                        <p class="font-bold text-ink-main">专属图文眼健康解读单已生成</p>
                        <p class="text-ink-muted">支持原图对比查看与一键保存 A4 PDF</p>
                      </div>
                      <button
                        type="button"
                        class="m3-pressable inline-flex min-h-9 items-center gap-1.5 rounded-full bg-apricot-500 px-4 text-xs font-bold text-white hover:bg-apricot-700"
                        @click="openReportPreview(msg.reportUrl, '个人眼健康解读单')"
                      >
                        <FileText class="h-3.5 w-3.5" />
                        <span>打开报告</span>
                      </button>
                    </div>

                    <ThinkingCapsule
                      v-if="!msg.streaming || msg.text"
                      :streaming="msg.streaming"
                      :has-text="Boolean(msg.text)"
                      :live-step="msg.liveStep"
                      :live-steps="msg.liveSteps"
                      :agent-trace="msg.agent_trace"
                      :citations="msg.citations"
                    />
                  </article>
                </div>
              </div>

              <ChatComposer
                v-model="chatInput"
                input-id="patientChatInput"
                :disabled="sending"
                :quick-prompts="messages.length <= 2 ? quickPrompts : []"
                placeholder="告诉我您想了解的检查结果、眼部感受或护眼问题（Enter 发送，Shift+Enter 换行）..."
                @submit="submitComposer"
                @pick-prompt="sendChat"
              />
            </div>
          </div>

          <!-- TAB 3: ARCHIVE & INTERACTIVE FUNDUS COMPARATOR -->
          <div
            v-else
            key="archive"
            class="stable-scroll h-full overflow-y-auto px-4 py-6 pb-20 sm:px-6 md:pb-8"
          >
            <div class="mx-auto grid max-w-6xl grid-cols-1 gap-5 lg:grid-cols-[300px_1fr]">
              <section class="m3-surface rounded-[28px] p-5">
                <h2 class="mb-3 text-sm font-bold text-ink-main">历次检查记录</h2>
                <div v-if="!overview?.reports?.length" class="rounded-2xl bg-oat-low p-4 text-center text-xs text-ink-muted">
                  暂无已归档的眼底检查报告。
                </div>
                <ul v-else class="space-y-2">
                  <li v-for="rep in overview.reports" :key="rep.report_id">
                    <button
                      type="button"
                      class="m3-pressable w-full rounded-2xl border p-3.5 text-left transition-all"
                      :class="
                        selectedArchiveId === rep.report_id
                          ? 'border-sage-600 bg-sage-tint/70 shadow-2xs'
                          : 'border-line-subtle bg-white hover:bg-oat-low/60'
                      "
                      @click="selectArchiveReport(rep.report_id)"
                    >
                      <div class="flex items-center justify-between text-xs font-bold text-ink-main">
                        <span>{{ rep.eye === "left" ? "左眼（OS）" : "右眼（OD）" }}</span>
                        <span class="tabular-nums font-normal text-ink-subtle">{{ rep.analyzed_utc?.slice(0, 10) }}</span>
                      </div>
                      <p class="mt-1 text-xs text-ink-muted">
                        {{ friendlyLevelTone(rep.clinical_level, rep.care_priority).label }}
                      </p>
                    </button>
                  </li>
                </ul>
              </section>

              <section class="m3-surface rounded-[28px] p-6">
                <div v-if="!selectedArchiveDetail" class="py-16 text-center text-sm text-ink-muted">
                  请在左侧选择一份检查报告查看详情。
                </div>

                <div v-else class="space-y-5">
                  <div class="flex flex-wrap items-center justify-between gap-3 border-b border-line-subtle pb-4">
                    <div>
                      <h2 class="text-lg font-bold text-ink-main">
                        {{ selectedArchiveDetail.eye === "left" ? "左眼" : "右眼" }}眼健康解读详情
                      </h2>
                      <p class="tabular-nums mt-0.5 text-xs text-ink-muted">
                        检查日期：{{ selectedArchiveDetail.analyzed_utc?.slice(0, 10) }} · 编号 {{ selectedArchiveDetail.report_id }}
                      </p>
                    </div>
                    <button
                      type="button"
                      class="m3-pressable inline-flex min-h-10 items-center gap-1.5 rounded-full bg-sage-600 px-4 text-xs font-bold text-white hover:bg-sage-700"
                      @click="openReportPreview(selectedArchiveDetail.urls?.patient_report_url, '个人眼健康解读单（A4打印版）')"
                    >
                      <FileText class="h-4 w-4" />
                      <span>打印 / 导出 A4 PDF</span>
                    </button>
                  </div>

                  <FundusComparator
                    :original-url="normalizeMediaUrl(selectedArchiveDetail.urls?.original_url)"
                    :overlay-url="normalizeMediaUrl(selectedArchiveDetail.urls?.overlay_url)"
                    :has-overlay="Boolean(selectedArchiveDetail.has_overlay)"
                    title="院内眼底影像对照"
                    :subtitle="selectedArchiveDetail.analyzed_utc?.slice(0, 10)"
                    :legend="selectedArchiveDetail.screening?.visual_report?.legend || []"
                  />

                  <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    <div class="rounded-2xl bg-oat-low p-4 text-xs">
                      <div class="font-bold text-ink-main">建议去向与复查周期</div>
                      <p class="mt-1.5 text-sm font-semibold text-sage-700">
                        {{ selectedArchiveDetail.care_plan?.clinical_decision?.destination || "眼科随访" }} ·
                        {{ selectedArchiveDetail.care_plan?.followup_time }}
                      </p>
                    </div>
                    <div v-if="selectedArchiveDetail.comparison?.patient_note" class="rounded-2xl bg-sage-tint p-4 text-xs">
                      <div class="font-bold text-sage-800">与既往检查对比</div>
                      <p class="mt-1.5 leading-relaxed text-sage-800">
                        {{ selectedArchiveDetail.comparison.patient_note }}
                      </p>
                    </div>
                  </div>

                  <div
                    v-if="selectedArchiveDetail.extended_findings"
                    class="grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs"
                  >
                    <div v-if="selectedArchiveDetail.extended_findings.optic_disc" class="rounded-2xl border border-line-subtle bg-white p-3.5">
                      <div class="font-bold text-ink-main">视神经形态比例</div>
                      <p class="mt-1 text-ink-muted">
                        {{ selectedArchiveDetail.extended_findings.optic_disc.patient_hint }}
                      </p>
                    </div>
                    <div v-if="selectedArchiveDetail.extended_findings.media_clarity" class="rounded-2xl border border-line-subtle bg-white p-3.5">
                      <div class="font-bold text-ink-main">眼内透亮度观察</div>
                      <p class="mt-1 text-ink-muted">
                        {{ selectedArchiveDetail.extended_findings.media_clarity.patient_hint }}
                      </p>
                    </div>
                    <div v-if="selectedArchiveDetail.extended_findings.systemic_vascular" class="rounded-2xl border border-line-subtle bg-white p-3.5">
                      <div class="font-bold text-ink-main">慢病护眼小贴士</div>
                      <p class="mt-1 text-ink-muted">
                        {{ selectedArchiveDetail.extended_findings.systemic_vascular.patient_hint }}
                      </p>
                    </div>
                  </div>

                  <div class="rounded-2xl border border-line-subtle bg-white p-4 text-xs">
                    <div class="mb-2 font-bold text-ink-main">贴心行动建议</div>
                    <ul class="list-disc space-y-1.5 pl-4 text-ink-muted">
                      <li v-for="(act, idx) in selectedArchiveDetail.care_plan?.actions || []" :key="idx">
                        {{ act }}
                      </li>
                    </ul>
                    <p
                      v-if="selectedArchiveDetail.care_plan?.clinical_decision?.safety_note"
                      class="mt-3 border-t border-line-subtle pt-2.5 text-[11px] text-ink-subtle"
                    >
                      {{ selectedArchiveDetail.care_plan.clinical_decision.safety_note }}
                    </p>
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
        class="fixed right-0 bottom-0 left-0 z-30 flex items-center justify-around border-t border-line-warm bg-card-warm/95 py-2 backdrop-blur-md md:hidden"
      >
        <button
          v-for="tab in tabs"
          :key="tab.id"
          type="button"
          class="flex flex-col items-center gap-0.5 px-4 py-1 text-xs font-semibold"
          :class="activeTab === tab.id ? 'text-sage-700' : 'text-ink-subtle'"
          @click="activeTab = tab.id"
        >
          <component :is="tab.icon" class="h-5 w-5" />
          <span>{{ tab.label.slice(0, 2) }}</span>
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
