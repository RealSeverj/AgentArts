<script setup>
import { computed, nextTick, onMounted, ref, watch } from "vue";
import { useRouter } from "vue-router";
import {
  Eye,
  LayoutDashboard,
  MessageCircleHeart,
  FolderClock,
  LogOut,
  FileText,
  Sparkles,
  AlertTriangle,
  Send,
  ChevronDown,
  ChevronUp,
  BookOpen,
  GitBranch,
  CheckCircle2,
  Clock,
  ArrowRight,
  RefreshCw,
} from "lucide-vue-next";
import {
  getPatientOverview,
  getReportDetail,
  normalizeMediaUrl,
  streamPortalChat,
} from "../api/portal";
import { appState, openReportPreview, setPatientPhone } from "../composables/useAppState";
import { normalizeLocalReportUrl, renderSafeMarkdown } from "../utils/safeMarkdown";
import AnalysisProgress from "../components/ui/AnalysisProgress.vue";
import SystemStatusPopover from "../components/ui/SystemStatusPopover.vue";

const router = useRouter();
const activeTab = ref("overview"); // overview | chat | archive
const overview = ref(null);
const loadingOverview = ref(true);
const analyzingEye = ref("");
const eyeReports = ref({ left: null, right: null });

// Archive state
const selectedArchiveId = ref("");
const selectedArchiveDetail = ref(null);
const archiveViewMode = ref("original"); // original | overlay

// Chat state
const messages = ref([
  {
    id: "welcome-p",
    who: "agent",
    text: "您好！我是您的个人眼健康管家。您可以直接问我检查报告的意思、眼睛最近的变化，或者咨询任何日常护眼和眼部不适问题。",
  },
]);
const chatInput = ref("");
const sending = ref(false);
const chatScrollRef = ref(null);
const expandedTrace = ref({});

const greeting = computed(() => {
  const hour = new Date().getHours();
  if (hour < 12) return "上午好";
  if (hour < 18) return "下午好";
  return "晚上好";
});

const patient = computed(() => overview.value?.patient || null);

const quickPrompts = [
  { label: "帮我解读一下左眼最新检查", action: "report_or_diagnose", eye: "left", query: "能帮我解读一下我左眼的最新检查结果吗？" },
  { label: "最近眼前有黑影飘和闪光感", action: "symptom", eye: "auto", query: "我最近突然觉得眼前有黑影飘，还有闪光感，需要马上去医院吗？" },
  { label: "体检写了豹纹状眼底要紧吗", action: "education", eye: "auto", query: "体检报告写了豹纹状眼底和玻璃膜疣，这是不是严重眼病呀？" },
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

async function loadPatientData() {
  const phone = appState.patientPhone;
  if (!phone) {
    router.replace("/");
    return;
  }
  loadingOverview.value = true;
  try {
    const data = await getPatientOverview(phone);
    if (!data) {
      setPatientPhone("");
      router.replace("/");
      return;
    }
    overview.value = data;

    // Fetch latest structured report details for both eyes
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
    loadingOverview.value = false;
  }
}

async function selectArchiveReport(reportId) {
  selectedArchiveId.value = reportId;
  archiveViewMode.value = "original";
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
    stage: { step: 1, total: 4, label: "正在连接您的眼健康档案..." },
    reportUrl: "",
    agent_trace: [],
    citations: [],
    urgent_detected: false,
    llm_status: "not_needed",
  });
  const msgIdx = messages.value.length - 1;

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
        onStage: (st) => {
          messages.value[msgIdx].stage = st;
        },
        onDelta: (chunk) => {
          messages.value[msgIdx].stage = null;
          messages.value[msgIdx].text += chunk;
          nextTick(() => {
            if (chatScrollRef.value) {
              chatScrollRef.value.scrollTop = chatScrollRef.value.scrollHeight;
            }
          });
        },
        onDone: async (data) => {
          const item = messages.value[msgIdx];
          item.streaming = false;
          item.stage = null;
          if (!item.text && data?.reply) item.text = data.reply;
          item.reportUrl = normalizeLocalReportUrl(data?.patient_report_url);
          item.agent_trace = data?.agent_trace || [];
          item.citations = data?.citations || [];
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
          }
        },
        onError: (err) => {
          const item = messages.value[msgIdx];
          item.streaming = false;
          item.stage = null;
          item.text = err?.reply || "暂时没有收到回复，请稍后重试或点击右上角状态点切换到本地模式。";
        },
      }
    );
  } catch {
    const item = messages.value[msgIdx];
    item.streaming = false;
    item.stage = null;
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

function onComposerKeydown(event) {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    submitComposer();
  }
}

function logout() {
  setPatientPhone("");
  router.push("/");
}

watch(
  () => messages.value.length,
  async () => {
    await nextTick();
    if (chatScrollRef.value) {
      chatScrollRef.value.scrollTop = chatScrollRef.value.scrollHeight;
    }
  }
);

onMounted(loadPatientData);
</script>

<template>
  <div class="flex min-h-screen flex-col bg-cream-canvas md:flex-row">
    <!-- Left Navigation Rail (Desktop) -->
    <aside
      aria-label="患者个人空间导航"
      class="hidden w-64 shrink-0 flex-col justify-between border-r border-line-warm bg-oat-low/80 p-5 md:flex"
    >
      <div>
        <div class="flex items-center gap-2.5 px-2 pb-6">
          <div class="flex h-10 w-10 items-center justify-center rounded-2xl bg-sage-soft text-sage-700">
            <Eye class="h-5 w-5" />
          </div>
          <div>
            <div class="text-sm font-bold text-ink-main">视健康</div>
            <div class="text-[11px] text-ink-muted">个人眼健康空间</div>
          </div>
        </div>

        <!-- Patient Identity Pill -->
        <div v-if="patient" class="mb-6 rounded-2xl border border-line-warm bg-card-warm p-3.5 shadow-2xs">
          <div class="flex items-center justify-between">
            <span class="text-sm font-bold text-ink-main">{{ patient.name }}</span>
            <span class="rounded-full bg-apricot-tint px-2 py-0.5 text-[11px] font-semibold text-apricot-700">
              {{ patient.gender }} · {{ patient.age }}岁
            </span>
          </div>
          <p class="mt-1.5 line-clamp-2 text-[11px] leading-relaxed text-ink-muted">
            {{ patient.chronic_history || "暂无特殊慢病记录" }}
          </p>
        </div>

        <nav class="space-y-1.5">
          <button
            type="button"
            class="flex min-h-11 w-full items-center gap-3 rounded-2xl px-3.5 text-sm font-semibold transition-all"
            :class="
              activeTab === 'overview'
                ? 'bg-sage-soft text-sage-800'
                : 'text-ink-muted hover:bg-oat-surface/70 hover:text-ink-main'
            "
            @click="activeTab = 'overview'"
          >
            <LayoutDashboard class="h-4 w-4" />
            <span>健康总览</span>
          </button>

          <button
            type="button"
            class="flex min-h-11 w-full items-center gap-3 rounded-2xl px-3.5 text-sm font-semibold transition-all"
            :class="
              activeTab === 'chat'
                ? 'bg-sage-soft text-sage-800'
                : 'text-ink-muted hover:bg-oat-surface/70 hover:text-ink-main'
            "
            @click="activeTab = 'chat'"
          >
            <MessageCircleHeart class="h-4 w-4" />
            <span>眼健康管家</span>
          </button>

          <button
            type="button"
            class="flex min-h-11 w-full items-center gap-3 rounded-2xl px-3.5 text-sm font-semibold transition-all"
            :class="
              activeTab === 'archive'
                ? 'bg-sage-soft text-sage-800'
                : 'text-ink-muted hover:bg-oat-surface/70 hover:text-ink-main'
            "
            @click="activeTab = 'archive'"
          >
            <FolderClock class="h-4 w-4" />
            <span>检查档案</span>
          </button>
        </nav>
      </div>

      <div class="space-y-2 border-t border-line-warm pt-4">
        <button
          type="button"
          class="flex min-h-10 w-full items-center gap-2.5 rounded-2xl px-3 text-xs font-semibold text-ink-muted transition-colors hover:bg-oat-surface hover:text-ink-main"
          @click="logout"
        >
          <LogOut class="h-4 w-4" />
          <span>切换账号 / 返回首页</span>
        </button>
      </div>
    </aside>

    <!-- Main Area -->
    <div class="flex min-w-0 flex-1 flex-col">
      <!-- Top Bar -->
      <header class="sticky top-0 z-20 flex items-center justify-between border-b border-line-subtle bg-cream-canvas/90 px-5 py-3.5 backdrop-blur-md">
        <div class="flex items-center gap-2.5">
          <span class="text-sm font-bold text-ink-main">
            {{
              activeTab === "overview"
                ? "健康总览"
                : activeTab === "chat"
                  ? "个人眼健康管家"
                  : "历次眼底检查档案"
            }}
          </span>
        </div>

        <div class="flex items-center gap-2.5">
          <button
            type="button"
            class="inline-flex min-h-9 items-center gap-1.5 rounded-full bg-oat-low px-3 text-xs font-semibold text-ink-muted transition-colors hover:bg-oat-surface hover:text-ink-main"
            @click="loadPatientData"
          >
            <RefreshCw class="h-3.5 w-3.5" :class="loadingOverview ? 'animate-spin' : ''" />
            <span class="hidden sm:inline">刷新同步</span>
          </button>
          <SystemStatusPopover />
          <button
            type="button"
            class="inline-flex min-h-9 items-center rounded-full border border-line-warm bg-card-warm px-3 text-xs font-semibold text-ink-muted md:hidden"
            @click="logout"
          >
            退出
          </button>
        </div>
      </header>

      <!-- Tab Content with Smooth Transition -->
      <main class="flex-1 overflow-y-auto px-4 py-6 pb-24 sm:px-8 md:pb-8">
        <Transition name="page-fade" mode="out-in">
          <!-- TAB 1: OVERVIEW -->
          <div v-if="activeTab === 'overview'" key="overview" class="mx-auto max-w-5xl space-y-6">
            <!-- Hero Greeting Card -->
            <section class="rounded-[28px] border border-line-warm bg-gradient-to-br from-card-warm via-card-warm to-apricot-tint/60 p-6 shadow-xs sm:p-7">
              <div class="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h1 class="text-2xl font-bold text-ink-main">
                    {{ patient?.name || "朋友" }}，{{ greeting }}
                  </h1>
                  <p class="mt-1.5 text-sm text-ink-muted">
                    {{
                      overview?.pending_eyes?.length
                        ? "医院拍片室刚刚同步了您的新眼底照片，点击下方卡片即可立即为您通俗解读。"
                        : "您的眼健康档案已与医院保持同步，可随时查看复查建议或与眼健康管家聊聊。"
                    }}
                  </p>
                </div>
                <button
                  type="button"
                  class="inline-flex min-h-11 items-center gap-2 rounded-full bg-sage-600 px-5 text-sm font-bold text-white shadow-xs transition-all hover:bg-sage-700"
                  @click="activeTab = 'chat'"
                >
                  <MessageCircleHeart class="h-4 w-4" />
                  <span>咨询眼健康管家</span>
                </button>
              </div>
            </section>

            <!-- Left & Right Eye Cards -->
            <div class="grid grid-cols-1 gap-5 md:grid-cols-2">
              <article
                v-for="eyeKey in ['left', 'right']"
                :key="eyeKey"
                class="flex flex-col justify-between rounded-[28px] border border-line-warm bg-card-warm p-6 shadow-xs transition-shadow hover:shadow-sm"
              >
                <div>
                  <div class="flex items-center justify-between gap-2">
                    <h2 class="text-lg font-bold text-ink-main">
                      {{ eyeKey === "left" ? "左眼（OS）" : "右眼（OD）" }}
                    </h2>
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

                  <!-- Pending New Image Callout -->
                  <div
                    v-if="hasPendingEye(eyeKey)"
                    class="mt-4 rounded-2xl border border-apricot-soft bg-apricot-tint p-4 text-xs text-ink-main"
                  >
                    <p class="font-semibold text-apricot-700">拍片室已上传新拍摄照片</p>
                    <p class="mt-1 text-ink-muted">
                      {{ latestImageForEye(eyeKey)?.note || "点击下方按钮，系统将自动完成筛查并与既往检查对比。" }}
                    </p>
                  </div>

                  <!-- Latest Report Summary -->
                  <div v-if="eyeReports[eyeKey]" class="mt-4 space-y-2.5 text-sm">
                    <div class="flex items-center justify-between text-xs text-ink-subtle">
                      <span>最近检查日期：{{ eyeReports[eyeKey].analyzed_utc?.slice(0, 10) }}</span>
                      <span>{{ eyeReports[eyeKey].care_plan?.clinical_decision?.destination || "眼科随访" }}</span>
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

                <!-- Card Actions -->
                <div class="mt-5 flex flex-wrap gap-2.5 border-t border-line-subtle pt-4">
                  <button
                    v-if="hasPendingEye(eyeKey)"
                    type="button"
                    :disabled="Boolean(analyzingEye)"
                    class="inline-flex min-h-10 flex-1 items-center justify-center gap-1.5 rounded-full bg-apricot-500 px-4 text-xs font-bold text-white transition-colors hover:bg-apricot-700 disabled:opacity-55"
                    @click="analyzeEyeNow(eyeKey)"
                  >
                    <Sparkles class="h-3.5 w-3.5" />
                    <span>{{ analyzingEye === eyeKey ? "正在为您分析..." : "立即解读新照片" }}</span>
                  </button>

                  <button
                    v-if="eyeReports[eyeKey]"
                    type="button"
                    class="inline-flex min-h-10 items-center gap-1.5 rounded-full bg-oat-low px-4 text-xs font-semibold text-sage-700 transition-colors hover:bg-sage-soft"
                    @click="
                      openReportPreview(
                        eyeReports[eyeKey].urls?.patient_report_url,
                        `${patient?.name || ''}${eyeKey === 'left' ? '左眼' : '右眼'}个人眼健康解读单`
                      )
                    "
                  >
                    <FileText class="h-3.5 w-3.5" />
                    <span>查看 / 打印 PDF</span>
                  </button>

                  <button
                    v-if="eyeReports[eyeKey] && !hasPendingEye(eyeKey)"
                    type="button"
                    class="inline-flex min-h-10 items-center gap-1 rounded-full border border-line-warm bg-white px-4 text-xs font-semibold text-ink-main transition-colors hover:bg-oat-low"
                    @click="analyzeEyeNow(eyeKey)"
                  >
                    <span>问问管家</span>
                    <ArrowRight class="h-3.5 w-3.5" />
                  </button>
                </div>
              </article>
            </div>

            <!-- Care Tips & Urgent Red Flags -->
            <div class="grid grid-cols-1 gap-5 md:grid-cols-2">
              <section class="rounded-[28px] border border-line-warm bg-card-warm p-6 shadow-xs">
                <h2 class="text-base font-bold text-ink-main">日常护眼与慢病管理提醒</h2>
                <ul class="mt-3 space-y-2 text-xs leading-relaxed text-ink-muted">
                  <li>1. 保持血糖、血压平稳，避免指标剧烈波动损伤眼底微血管。</li>
                  <li>2. 避免关灯长时间低头刷手机，用眼 40 分钟适当远眺休息。</li>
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

          <!-- TAB 2: WARM AI COMPANION CHAT -->
          <div v-else-if="activeTab === 'chat'" key="chat" class="mx-auto flex h-[calc(100vh-148px)] max-w-4xl flex-col rounded-[28px] border border-line-warm bg-card-warm shadow-xs">
            <div ref="chatScrollRef" aria-live="polite" class="flex-1 space-y-5 overflow-y-auto px-5 py-6 sm:px-7">
              <div
                v-for="msg in messages"
                :key="msg.id"
                class="flex flex-col"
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
                  class="w-full max-w-[90%] rounded-3xl rounded-bl-md border bg-white p-5 text-sm shadow-2xs"
                  :class="msg.urgent_detected ? 'border-red-300 ring-2 ring-red-100' : 'border-line-subtle'"
                >
                  <div
                    v-if="msg.urgent_detected"
                    class="mb-3 flex items-start gap-2 rounded-2xl bg-[#FDECEB] px-3.5 py-2.5 text-xs font-semibold text-[#9E2A2B]"
                  >
                    <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0" />
                    <span>检测到眼科急症警示信号，请优先立即前往医院眼科急诊面诊。</span>
                  </div>

                  <AnalysisProgress
                    v-if="msg.stage && !msg.text"
                    :step="msg.stage.step"
                    :total="msg.stage.total"
                    :label="msg.stage.label"
                  />

                  <div
                    v-else
                    class="md-prose text-[14.5px] leading-relaxed text-ink-main"
                    v-html="renderSafeMarkdown(msg.text)"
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
                      class="inline-flex min-h-9 items-center gap-1.5 rounded-full bg-apricot-500 px-4 text-xs font-bold text-white transition-colors hover:bg-apricot-700"
                      @click="openReportPreview(msg.reportUrl, '个人眼健康解读单')"
                    >
                      <FileText class="h-3.5 w-3.5" />
                      <span>打开报告</span>
                    </button>
                  </div>

                  <!-- Quiet Evidence Drawer Toggle -->
                  <div v-if="msg.agent_trace?.length || msg.citations?.length" class="mt-3 flex justify-end">
                    <button
                      type="button"
                      class="inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-medium text-ink-subtle transition-colors hover:bg-oat-low hover:text-ink-main"
                      :aria-expanded="Boolean(expandedTrace[msg.id])"
                      @click="expandedTrace[msg.id] = !expandedTrace[msg.id]"
                    >
                      <BookOpen class="h-3 w-3" />
                      <span>查看医学依据与分析步骤</span>
                      <ChevronUp v-if="expandedTrace[msg.id]" class="h-3 w-3" />
                      <ChevronDown v-else class="h-3 w-3" />
                    </button>
                  </div>

                  <Transition name="collapse-fade">
                    <div
                      v-if="expandedTrace[msg.id]"
                      class="mt-2.5 space-y-2.5 rounded-2xl bg-cream-canvas p-3.5 text-xs"
                    >
                      <div v-if="msg.agent_trace?.length" class="space-y-1">
                        <div class="flex items-center gap-1 font-bold text-sage-700">
                          <GitBranch class="h-3.5 w-3.5" />
                          <span>多智能体协同步骤</span>
                        </div>
                        <ol class="space-y-1 pl-1">
                          <li v-for="(s, idx) in msg.agent_trace" :key="idx" class="text-ink-muted">
                            <span class="font-semibold text-ink-main">{{ s.agent }}</span>：{{ s.summary }}
                          </li>
                        </ol>
                      </div>
                      <div v-if="msg.citations?.length" class="border-t border-line-subtle pt-2">
                        <div class="mb-1 font-bold text-apricot-700">参考知识条款</div>
                        <div class="flex flex-wrap gap-1.5">
                          <span
                            v-for="c in msg.citations"
                            :key="c.code"
                            class="rounded-full bg-sage-tint px-2.5 py-0.5 text-[11px] font-medium text-sage-700"
                          >
                            {{ c.code }} · {{ c.title }}
                          </span>
                        </div>
                      </div>
                    </div>
                  </Transition>
                </article>
              </div>
            </div>

            <!-- Composer Area -->
            <div class="border-t border-line-subtle bg-card-warm px-5 py-3.5">
              <div v-if="messages.length <= 2" class="mb-3 flex flex-wrap gap-2">
                <button
                  v-for="item in quickPrompts"
                  :key="item.label"
                  type="button"
                  :disabled="sending"
                  class="rounded-full border border-line-warm bg-oat-low px-3.5 py-1.5 text-xs font-medium text-ink-main transition-colors hover:bg-sage-soft hover:text-sage-800"
                  @click="sendChat(item)"
                >
                  {{ item.label }}
                </button>
              </div>

              <form class="flex items-center gap-2.5" @submit.prevent="submitComposer">
                <label for="patientChatInput" class="sr-only">输入您想咨询的问题</label>
                <input
                  id="patientChatInput"
                  v-model="chatInput"
                  type="text"
                  :disabled="sending"
                  placeholder="告诉我您想了解的检查结果、眼部感受或护眼问题..."
                  class="m3-field flex-1"
                  @keydown="onComposerKeydown"
                />
                <button
                  type="submit"
                  :disabled="sending || !chatInput.trim()"
                  class="inline-flex min-h-11 shrink-0 items-center gap-1.5 rounded-2xl bg-sage-600 px-5 text-sm font-bold text-white transition-colors hover:bg-sage-700 disabled:opacity-50"
                >
                  <Send class="h-4 w-4" />
                  <span>发送</span>
                </button>
              </form>
            </div>
          </div>

          <!-- TAB 3: ARCHIVE & NATIVE REPORT VIEWER -->
          <div v-else key="archive" class="mx-auto grid max-w-6xl grid-cols-1 gap-5 lg:grid-cols-[300px_1fr]">
            <section class="rounded-[28px] border border-line-warm bg-card-warm p-5 shadow-xs">
              <h2 class="mb-3 text-sm font-bold text-ink-main">历次检查记录</h2>
              <div v-if="!overview?.reports?.length" class="rounded-2xl bg-oat-low p-4 text-center text-xs text-ink-muted">
                暂无已归档的眼底检查报告。
              </div>
              <ul v-else class="space-y-2">
                <li v-for="rep in overview.reports" :key="rep.report_id">
                  <button
                    type="button"
                    class="w-full rounded-2xl border p-3.5 text-left transition-all"
                    :class="
                      selectedArchiveId === rep.report_id
                        ? 'border-sage-600 bg-sage-tint/70 shadow-2xs'
                        : 'border-line-subtle bg-white hover:bg-oat-low/60'
                    "
                    @click="selectArchiveReport(rep.report_id)"
                  >
                    <div class="flex items-center justify-between text-xs font-bold text-ink-main">
                      <span>{{ rep.eye === "left" ? "左眼（OS）" : "右眼（OD）" }}</span>
                      <span class="font-normal text-ink-subtle">{{ rep.analyzed_utc?.slice(0, 10) }}</span>
                    </div>
                    <p class="mt-1 text-xs text-ink-muted">
                      {{ friendlyLevelTone(rep.clinical_level, rep.care_priority).label }}
                    </p>
                  </button>
                </li>
              </ul>
            </section>

            <section class="rounded-[28px] border border-line-warm bg-card-warm p-6 shadow-xs">
              <div v-if="!selectedArchiveDetail" class="py-16 text-center text-sm text-ink-muted">
                请在左侧选择一份检查报告查看详情。
              </div>

              <div v-else class="space-y-5">
                <div class="flex flex-wrap items-center justify-between gap-3 border-b border-line-subtle pb-4">
                  <div>
                    <h2 class="text-lg font-bold text-ink-main">
                      {{ selectedArchiveDetail.eye === "left" ? "左眼" : "右眼" }}眼健康解读详情
                    </h2>
                    <p class="mt-0.5 text-xs text-ink-muted">
                      检查日期：{{ selectedArchiveDetail.analyzed_utc?.slice(0, 10) }} · 编号 {{ selectedArchiveDetail.report_id }}
                    </p>
                  </div>
                  <button
                    type="button"
                    class="inline-flex min-h-10 items-center gap-1.5 rounded-full bg-sage-600 px-4 text-xs font-bold text-white hover:bg-sage-700"
                    @click="openReportPreview(selectedArchiveDetail.urls?.patient_report_url, '个人眼健康解读单（A4打印版）')"
                  >
                    <FileText class="h-4 w-4" />
                    <span>打印 / 导出 A4 PDF</span>
                  </button>
                </div>

                <!-- Native Fundus Photo Preview -->
                <div class="rounded-3xl bg-[#1C1B18] p-4 text-white">
                  <div class="mb-3 flex items-center justify-between">
                    <span class="text-xs font-medium text-stone-300">院内眼底影像</span>
                    <div v-if="selectedArchiveDetail.has_overlay" class="inline-flex rounded-full bg-white/10 p-0.5 text-xs">
                      <button
                        type="button"
                        class="rounded-full px-3 py-1 transition-colors"
                        :class="archiveViewMode === 'original' ? 'bg-sage-600 text-white font-semibold' : 'text-stone-300'"
                        @click="archiveViewMode = 'original'"
                      >
                        眼底原图
                      </button>
                      <button
                        type="button"
                        class="rounded-full px-3 py-1 transition-colors"
                        :class="archiveViewMode === 'overlay' ? 'bg-apricot-500 text-white font-semibold' : 'text-stone-300'"
                        @click="archiveViewMode = 'overlay'"
                      >
                        重点观察标注
                      </button>
                    </div>
                  </div>
                  <img
                    :src="
                      normalizeMediaUrl(
                        archiveViewMode === 'overlay' && selectedArchiveDetail.has_overlay
                          ? selectedArchiveDetail.urls?.overlay_url
                          : selectedArchiveDetail.urls?.original_url
                      )
                    "
                    alt="眼底检查照片"
                    class="mx-auto max-h-80 rounded-2xl object-contain"
                  />
                </div>

                <!-- Friendly Guidance -->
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
        </Transition>
      </main>

      <!-- Mobile Bottom Navigation -->
      <nav
        aria-label="移动端患者导航"
        class="fixed right-0 bottom-0 left-0 z-30 flex items-center justify-around border-t border-line-warm bg-card-warm/95 py-2 backdrop-blur-md md:hidden"
      >
        <button
          type="button"
          class="flex flex-col items-center gap-0.5 px-4 py-1 text-xs font-semibold"
          :class="activeTab === 'overview' ? 'text-sage-700' : 'text-ink-subtle'"
          @click="activeTab = 'overview'"
        >
          <LayoutDashboard class="h-5 w-5" />
          <span>总览</span>
        </button>
        <button
          type="button"
          class="flex flex-col items-center gap-0.5 px-4 py-1 text-xs font-semibold"
          :class="activeTab === 'chat' ? 'text-sage-700' : 'text-ink-subtle'"
          @click="activeTab = 'chat'"
        >
          <MessageCircleHeart class="h-5 w-5" />
          <span>管家</span>
        </button>
        <button
          type="button"
          class="flex flex-col items-center gap-0.5 px-4 py-1 text-xs font-semibold"
          :class="activeTab === 'archive' ? 'text-sage-700' : 'text-ink-subtle'"
          @click="activeTab = 'archive'"
        >
          <FolderClock class="h-5 w-5" />
          <span>档案</span>
        </button>
      </nav>
    </div>
  </div>
</template>
