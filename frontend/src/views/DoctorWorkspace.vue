<script setup>
import { computed, nextTick, onMounted, reactive, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";
import {
  Search,
  Sparkles,
  FileText,
  PanelRightClose,
  Activity,
  Gauge,
  GitBranch,
  ScanEye,
  Sun,
  Moon,
  Stethoscope,
  Loader2,
} from "lucide-vue-next";
import {
  getPatientOverview,
  getReportDetail,
  listPatients,
  normalizeMediaUrl,
  streamPortalChat,
} from "../api/portal";
import { appState, openReportPreview, setActivePatientPhone } from "../composables/useAppState";
import { useTheme } from "../composables/useTheme";
import { renderSafeMarkdown } from "../utils/safeMarkdown";
import { DR_STAGES, formatMaskedPhone, getLevelMeta } from "../utils/levelTone";
import FundusComparator from "../components/FundusComparator.vue";
import OpticalLoader from "../components/ui/OpticalLoader.vue";
import AppCheckbox from "../components/ui/AppCheckbox.vue";
import ThinkingCapsule from "../components/ui/ThinkingCapsule.vue";
import ChatComposer from "../components/ui/ChatComposer.vue";
import LevelBadge from "../components/ui/LevelBadge.vue";
import RichMediaCards from "../components/ui/RichMediaCards.vue";
import SegmentedControl from "../components/ui/SegmentedControl.vue";
import AppButton from "../components/ui/AppButton.vue";
import EmptyState from "../components/ui/EmptyState.vue";
import ReaderSkeleton from "../components/ui/ReaderSkeleton.vue";

const route = useRoute();
const router = useRouter();

const patients = ref([]);
const patientLevels = reactive({});
const searchQuery = ref("");
const onlyPending = ref(false);
const selectedPhone = ref("");
const overview = ref(null);
const activeEye = ref("left"); // left | right
const activeReport = ref(null);
const initialBooting = ref(true);
const loadingReport = ref(false);
const analyzing = ref(false);
const liveScanHint = ref("准备运行六模型分析...");
const { isDark: doctorNightMode, toggleNightMode } = useTheme();

// Right collapsible AI clinical assistant drawer
const assistantMessages = ref([
  {
    id: "doc-welcome",
    who: "agent",
    text: "医生您好，可针对当前患者的影像分期、病灶定位进行复核，或直接进行眼科临床知识问答。",
    streaming: false,
    liveStep: null,
    liveSteps: [],
    agent_trace: [],
    citations: [],
  },
]);
const assistantInput = ref("");
const assistantSending = ref(false);
const assistantScrollRef = ref(null);
let scrollRafId = 0;

const doctorQuickPrompts = [
  { label: "总结当前眼别复核要点", action: "report_or_diagnose", query: "请结合病史总结当前眼别的临床复核要点" },
  { label: "DR 4-2-1 与 DME 指南", action: "education", query: "请依据国内外指南说明重度 NPDR 的 4-2-1 判定标准与 DME 的 OCT 评估路径" },
  { label: "青光眼高杯盘比鉴别", action: "education", query: "请依据青光眼指南说明高杯盘比与生理性大视杯的鉴别要点及规范检查组合" },
  { label: "LS / DN / AMD 鉴别边界", action: "education", query: "请说明激光瘢痕 LS、玻璃膜疣 DN 与湿性 AMD 的临床鉴别边界" },
];

const filteredPatients = computed(() => {
  const q = searchQuery.value.trim().toLowerCase();
  return patients.value.filter((p) => {
    if (onlyPending.value && !(p.pending_count > 0 || p.has_pending)) return false;
    if (!q) return true;
    return (p.name || "").toLowerCase().includes(q) || (p.phone || "").includes(q);
  });
});

const eyeOptions = computed(() => [
  {
    value: "left",
    label: "左眼 OS",
    dot: (overview.value?.pending_eyes || []).includes("left"),
    dotTitle: "有待分析新片",
  },
  {
    value: "right",
    label: "右眼 OD",
    dot: (overview.value?.pending_eyes || []).includes("right"),
    dotTitle: "有待分析新片",
  },
]);

const currentEyePending = computed(() => (overview.value?.pending_eyes || []).includes(activeEye.value));

const currentEyeReports = computed(() =>
  (overview.value?.reports || []).filter((r) => r.eye === activeEye.value)
);

const drGrade = computed(() => {
  const sev = activeReport.value?.screening?.report_summary?.dr_severity;
  return sev?.status === "completed" && typeof sev.grade === "number" ? sev.grade : null;
});

const reachedLabels = computed(() => {
  const scr = activeReport.value?.screening;
  if (!scr) return [];
  const items = [];
  const seen = new Set();
  for (const group of [
    scr.report_summary?.five_label_screening?.items || [],
    scr.report_summary?.eleven_label_screening?.items || [],
    scr.report_summary?.glaucoma_screening?.items || [],
  ]) {
    for (const item of group) {
      if (item?.reached && item.code && !seen.has(item.code)) {
        seen.add(item.code);
        items.push(item);
      }
    }
  }
  return items;
});

const lesionLegend = computed(() => activeReport.value?.screening?.visual_report?.legend || []);

function highestLevelFromOverview(ov) {
  const rank = { L4: 4, L3: 3, L2: 2, L1: 1, L0: 0 };
  let best = "L0";
  for (const rep of ov?.reports || []) {
    const lv = rep?.clinical_level || "L0";
    if ((rank[lv] || 0) > (rank[best] || 0)) best = lv;
  }
  return best;
}

function patientLevelDot(p) {
  const lv = patientLevels[p.phone] || p.highest_level;
  if (!lv || lv === "L0") return "";
  return getLevelMeta(lv).dotClass;
}

function scrollAssistantSmoothly() {
  if (scrollRafId) return;
  scrollRafId = requestAnimationFrame(() => {
    scrollRafId = 0;
    const el = assistantScrollRef.value;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  });
}

async function loadPatientsList() {
  initialBooting.value = true;
  try {
    const list = await listPatients();
    patients.value = list;
    const queryPhone = typeof route.query.phone === "string" ? route.query.phone : "";
    const preferred = queryPhone || appState.activePatientPhone;
    if (preferred && list.some((p) => p.phone === preferred)) {
      await selectPatient(preferred);
    } else if (!selectedPhone.value && list.length) {
      await selectPatient(list[0].phone);
    }
  } finally {
    initialBooting.value = false;
  }
}

async function selectPatient(phone) {
  selectedPhone.value = phone;
  setActivePatientPhone(phone);
  loadingReport.value = true;
  try {
    overview.value = await getPatientOverview(phone);
    patientLevels[phone] = highestLevelFromOverview(overview.value);
    if (overview.value?.pending_eyes?.length) {
      activeEye.value = overview.value.pending_eyes[0];
    } else if (overview.value?.available_eyes?.length) {
      activeEye.value = overview.value.available_eyes[0];
    } else {
      activeEye.value = "left";
    }
    await loadLatestEyeReport();
  } finally {
    loadingReport.value = false;
  }
}

async function loadLatestEyeReport(specificReportId = null) {
  const list = currentEyeReports.value;
  const targetId = specificReportId || list[0]?.report_id;
  if (!targetId) {
    activeReport.value = null;
    return;
  }
  loadingReport.value = true;
  try {
    activeReport.value = await getReportDetail(targetId);
  } finally {
    loadingReport.value = false;
  }
}

async function switchEye(eyeKey) {
  if (activeEye.value === eyeKey) return;
  activeEye.value = eyeKey;
  await loadLatestEyeReport();
}

async function runAiDiagnosis() {
  if (!selectedPhone.value || analyzing.value || assistantSending.value) return;
  analyzing.value = true;
  liveScanHint.value = "正在读取待分析新片...";
  appState.doctorAssistantOpen = true;
  const eyeCn = activeEye.value === "left" ? "左眼" : "右眼";
  try {
    await sendAssistant(`请你辅助诊断一下病人${eyeCn}的病情`, "report_or_diagnose", {
      onStageUpdate: (label) => {
        liveScanHint.value = label;
      },
    });
    patients.value = await listPatients();
  } finally {
    analyzing.value = false;
  }
}

function buildAssistantHistoryPayload() {
  return assistantMessages.value
    .filter((m) => m.id !== "doc-welcome" && !m.streaming && (m.text || "").trim())
    .slice(-6)
    .map((m) => ({
      role: m.who === "user" ? "user" : "assistant",
      content: String(m.text || "").trim().slice(0, 1000),
    }));
}

async function sendAssistant(text, action = "auto", { onStageUpdate } = {}) {
  const q = (text || "").trim();
  if (!q || assistantSending.value) return;
  if (!selectedPhone.value && action === "report_or_diagnose") return;
  appState.doctorAssistantOpen = true;
  const historyPayload = buildAssistantHistoryPayload();
  assistantMessages.value.push({
    id: `du-${Date.now()}-${Math.random()}`,
    who: "user",
    text: q,
  });

  assistantMessages.value.push({
    id: `da-${Date.now()}-${Math.random()}`,
    who: "agent",
    text: "",
    streaming: true,
    liveStep: { step: 1, total: 5, label: "正在检索权威指南与患者临床档案..." },
    liveSteps: [{ step: 1, agent: "H1 · 临床调度", label: "正在检索权威指南与患者临床档案..." }],
    clinical_level: null,
    agent_trace: [],
    citations: [],
    media_cards: [],
  });
  const msgIdx = assistantMessages.value.length - 1;
  await nextTick();
  scrollAssistantSmoothly();

  assistantSending.value = true;
  const activeBackend = appState.backend;
  try {
    await streamPortalChat(
      {
        role: "doctor",
        backend: activeBackend,
        session_id: appState.sessionIds[`doctor_${activeBackend}`],
        phone: selectedPhone.value || null,
        action,
        eye: activeEye.value,
        query: q,
        history: historyPayload,
      },
      {
        onTrace: (st) => {
          const item = assistantMessages.value[msgIdx];
          item.liveStep = st;
          item.liveSteps = [...(item.liveSteps || []), st];
          onStageUpdate?.(st.label || st.summary || "正在运行多智能体分析...");
        },
        onDelta: (chunk) => {
          assistantMessages.value[msgIdx].text += chunk;
          scrollAssistantSmoothly();
        },
        onReplace: (fullText) => {
          assistantMessages.value[msgIdx].text = fullText;
          scrollAssistantSmoothly();
        },
        onDone: async (data) => {
          const item = assistantMessages.value[msgIdx];
          item.streaming = false;
          if (!item.text && data?.reply) item.text = data.reply;
          item.clinical_level = data?.clinical_level || data?.clinical_decision?.level || null;
          item.agent_trace = data?.agent_trace || [];
          item.citations = data?.citations || [];
          item.media_cards = data?.media_cards || [];
          if (data?.overview) {
            overview.value = data.overview;
            patientLevels[selectedPhone.value] = highestLevelFromOverview(data.overview);
            await loadLatestEyeReport();
          }
          scrollAssistantSmoothly();
        },
        onError: (err) => {
          const item = assistantMessages.value[msgIdx];
          item.streaming = false;
          item.text = err?.reply || "会诊请求失败，请检查网络或本地后端服务。";
        },
      }
    );
  } catch {
    const item = assistantMessages.value[msgIdx];
    item.streaming = false;
    item.text = "会诊请求失败，请检查网络或本地后端服务。";
  } finally {
    assistantSending.value = false;
  }
}

function submitAssistantInput() {
  const q = assistantInput.value.trim();
  if (!q || assistantSending.value) return;
  assistantInput.value = "";
  sendAssistant(q);
}

watch(() => assistantMessages.value.length, () => nextTick(scrollAssistantSmoothly));
onMounted(async () => {
  await loadPatientsList();
  const initialQ = typeof route.query.q === "string" ? route.query.q.trim() : "";
  const initialAction =
    typeof route.query.action === "string" && ["auto", "education", "report_or_diagnose", "symptom"].includes(route.query.action)
      ? route.query.action
      : "auto";
  if (initialQ) {
    appState.doctorAssistantOpen = true;
    router.replace({ path: "/doctor" });
    await sendAssistant(initialQ, initialAction);
  }
});
</script>

<template>
  <div
    class="relative flex h-full overflow-hidden bg-surface-pure text-ink-main"
  >
    <OpticalLoader
      :visible="initialBooting"
      label="正在加载阅片工作站..."
    />

    <!-- Left Patient Queue (Tonal rail sidebar + pure white main reading surface) -->
    <aside
      aria-label="接诊患者队列"
      class="hidden w-68 shrink-0 flex-col border-r border-line-subtle bg-cream-canvas lg:flex"
    >
      <div class="space-y-2.5 border-b border-line-subtle p-3.5">
        <div class="relative">
          <Search class="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-ink-subtle" />
          <label for="docPatientSearch" class="sr-only">搜索姓名或手机号</label>
          <input
            id="docPatientSearch"
            v-model="searchQuery"
            type="search"
            placeholder="搜索姓名或手机号"
            class="m3-field m3-field-sm pl-9"
          />
        </div>
        <AppCheckbox id="onlyPendingCheck" v-model="onlyPending" label="仅看待阅新片" />
      </div>

      <div v-if="!filteredPatients.length" class="flex-1 overflow-y-auto p-3">
        <EmptyState
          variant="queue"
          title="无匹配患者"
        />
      </div>

      <ul v-else class="stable-scroll flex-1 space-y-1 overflow-y-auto p-2.5">
        <li v-for="p in filteredPatients" :key="p.phone">
          <button
            type="button"
            class="w-full rounded-chip px-3.5 py-2.5 text-left transition-colors"
            :class="
              selectedPhone === p.phone
                ? 'bg-sage-soft/80 text-sage-800'
                : 'hover:bg-oat-low'
            "
            :title="p.phone"
            @click="selectPatient(p.phone)"
          >
            <div class="flex items-center justify-between gap-2">
              <span class="flex items-center gap-2 text-body-sm font-semibold text-ink-main">
                <span>{{ p.name }}</span>
                <span
                  v-if="patientLevelDot(p)"
                  class="h-2 w-2 rounded-full"
                  :class="patientLevelDot(p)"
                  aria-hidden="true"
                />
              </span>
              <span
                v-if="p.pending_count > 0"
                class="tabular-nums rounded-chip bg-apricot-soft px-2 py-0.5 text-caption font-medium text-apricot-700"
              >
                {{ p.pending_count }} 待阅
              </span>
              <span v-else class="tabular-nums text-caption text-ink-subtle">
                {{ p.gender }} · {{ p.age }}岁
              </span>
            </div>
            <div class="tabular-nums mt-0.5 flex items-center justify-between text-caption text-ink-muted">
              <span>{{ formatMaskedPhone(p.phone) }}</span>
              <span v-if="p.pending_count > 0">{{ p.gender }} · {{ p.age }}岁</span>
            </div>
          </button>
        </li>
      </ul>
    </aside>

    <!-- Center Native Clinical Reader -->
    <main
      class="stable-scroll min-w-0 flex-1 overflow-y-auto p-4 sm:p-5 transition-[padding] duration-250"
      :class="appState.doctorAssistantOpen ? '2xl:pr-[430px]' : ''"
    >
      <EmptyState
        v-if="!overview?.patient && !initialBooting"
        variant="queue"
        title="选择左侧患者开始阅片"
      />

      <div v-else-if="overview?.patient" class="mx-auto max-w-5xl space-y-4 pb-6">
        <!-- Mobile / Tablet Compact Queue Switcher -->
        <div class="scroll-fade-x flex gap-1.5 overflow-x-auto px-1 pb-1 lg:hidden">
          <button
            v-for="p in filteredPatients"
            :key="p.phone"
            type="button"
            class="m3-pressable inline-flex shrink-0 items-center gap-1.5 rounded-block px-3 py-1.5 text-caption font-medium"
            :class="
              selectedPhone === p.phone
                ? 'bg-sage-600 text-accent-ink'
                : 'bg-oat-low text-ink-main'
            "
            @click="selectPatient(p.phone)"
          >
            <span>{{ p.name }}</span>
            <span
              v-if="p.pending_count > 0"
              class="tabular-nums rounded-chip px-1.5 py-0.5 text-caption font-semibold"
              :class="selectedPhone === p.phone ? 'bg-black/15 text-accent-ink' : 'bg-apricot-soft text-apricot-700'"
            >
              {{ p.pending_count }}
            </span>
          </button>
        </div>

        <!-- Patient Clinical Banner (integrated into continuous white sheet) -->
        <section class="border-b border-line-subtle pb-4">
          <div class="flex flex-wrap items-start justify-between gap-3">
            <div>
              <div class="flex flex-wrap items-center gap-2.5">
                <h1 class="text-title-sm font-bold text-ink-main">{{ overview.patient.name }}</h1>
                <span class="tabular-nums text-label text-ink-muted">
                  {{ overview.patient.gender }} · {{ overview.patient.age }} 岁 · {{ formatMaskedPhone(overview.patient.phone) }}
                </span>
                <LevelBadge
                  v-if="activeReport"
                  :level="activeReport.care_plan?.clinical_decision?.level || 'L0'"
                  :title="activeReport.care_plan?.clinical_decision?.title || ''"
                  size="md"
                />
              </div>
              <dl class="mt-2 flex flex-wrap gap-x-6 gap-y-1 text-label">
                <div class="flex items-baseline gap-1">
                  <dt class="font-medium text-ink-subtle">慢病：</dt>
                  <dd class="text-ink-main">{{ overview.patient.chronic_history || "无记录" }}</dd>
                </div>
                <div class="flex items-baseline gap-1">
                  <dt class="font-medium text-ink-subtle">眼病史：</dt>
                  <dd class="text-ink-main">{{ overview.patient.eye_history || "无记录" }}</dd>
                </div>
              </dl>
            </div>

            <AppButton
              variant="ghost"
              size="sm"
              :aria-pressed="doctorNightMode"
              title="切换暗色阅片环境"
              @click="toggleNightMode($event)"
            >
              <Sun v-if="doctorNightMode" class="h-4 w-4 text-apricot-700" />
              <Moon v-else class="h-4 w-4 text-ink-muted" />
              <span>{{ doctorNightMode ? "日间" : "暗色阅片" }}</span>
            </AppButton>
          </div>

          <div class="mt-3.5 flex flex-wrap items-center justify-between gap-3 border-t border-line-subtle pt-3">
            <SegmentedControl
              :model-value="activeEye"
              :options="eyeOptions"
              size="sm"
              semantics="tabs"
              aria-label="切换阅片眼别"
              @update:model-value="switchEye"
            />

            <div class="flex flex-wrap items-center gap-2">
              <AppButton
                v-if="currentEyePending && activeReport"
                variant="accent"
                size="md"
                :disabled="analyzing || assistantSending"
                @click="runAiDiagnosis"
              >
                <Loader2 v-if="analyzing" class="h-4 w-4 animate-spin" />
                <Sparkles v-else class="h-4 w-4" />
                <span>{{ analyzing ? "分析中..." : "分析待阅新片" }}</span>
              </AppButton>

              <AppButton
                v-if="activeReport"
                variant="secondary"
                size="md"
                @click="
                  openReportPreview(
                    activeReport.urls?.doctor_report_url,
                    `${overview.patient.name} ${activeEye === 'left' ? '左眼（OS）' : '右眼（OD）'}临床辅助报告`
                  )
                "
              >
                <FileText class="h-4 w-4 text-sage-700" />
                <span>临床 PDF</span>
              </AppButton>
            </div>
          </div>

          <p v-if="analyzing" class="mt-2 text-caption font-medium text-apricot-700">
            {{ liveScanHint }}
          </p>
        </section>

        <!-- Stable-Height Reader Stage -->
        <div class="relative min-h-[380px]">
          <ReaderSkeleton v-if="loadingReport" />

          <div
            v-else-if="!activeReport"
            class="flex min-h-[380px] items-center justify-center rounded-card-compact bg-night-stage px-6 py-12 text-white shadow-soft"
          >
            <EmptyState
              variant="report"
              dark
              :title="currentEyePending ? '该眼别有新片待分析' : '该眼别暂无影像报告'"
            >
              <AppButton
                v-if="currentEyePending"
                variant="accent"
                size="lg"
                :disabled="analyzing || assistantSending"
                @click="runAiDiagnosis"
              >
                <Loader2 v-if="analyzing" class="h-4 w-4 animate-spin" />
                <Sparkles v-else class="h-4 w-4" />
                <span>{{ analyzing ? "分析中..." : "运行辅助筛查与定位" }}</span>
              </AppButton>
            </EmptyState>
          </div>

          <template v-else>
            <FundusComparator
              :original-url="normalizeMediaUrl(activeReport.urls?.original_url)"
              :overlay-url="normalizeMediaUrl(activeReport.urls?.overlay_url)"
              :has-overlay="Boolean(activeReport.has_overlay)"
              :title="`${activeEye === 'left' ? '左眼 OS' : '右眼 OD'}`"
              :subtitle="activeReport.analyzed_utc?.slice(0, 16).replace('T', ' ')"
              :legend="lesionLegend"
              size="lg"
              compact-radius
            />

            <!-- Structured Clinical Evidence Grid -->
            <div class="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
              <section class="m3-surface space-y-3.5 rounded-card-compact p-4">
                <div class="flex items-center justify-between gap-2">
                  <h2 class="flex items-center gap-1.5 text-body-sm font-semibold text-ink-main">
                    <GitBranch class="h-4 w-4 text-sage-700" />
                    <span>分诊与复核依据</span>
                  </h2>
                  <span class="text-caption font-semibold text-ink-muted">
                    {{ activeReport.care_plan?.clinical_decision?.level || "L0" }} ·
                    {{ activeReport.care_plan?.priority_label || "待复核" }}
                  </span>
                </div>

                <div class="grid grid-cols-2 gap-3 text-label">
                  <div class="rounded-block bg-oat-low p-3">
                    <div class="text-caption text-ink-subtle">建议去向</div>
                    <div class="mt-1 font-semibold text-ink-main">
                      {{ activeReport.care_plan?.clinical_decision?.destination || "眼科专科复核" }}
                    </div>
                  </div>
                  <div class="rounded-block bg-oat-low p-3">
                    <div class="text-caption text-ink-subtle">复核时限</div>
                    <div class="mt-1 font-semibold text-sage-800">
                      {{ activeReport.care_plan?.followup_time || "--" }}
                    </div>
                  </div>
                </div>

                <ul
                  v-if="activeReport.care_plan?.clinical_decision?.trigger_items?.length"
                  class="divide-y divide-line-subtle rounded-block border border-line-subtle bg-surface-pure text-label"
                >
                  <li
                    v-for="item in activeReport.care_plan.clinical_decision.trigger_items"
                    :key="item.code"
                    class="px-3 py-2 text-ink-main"
                  >
                    <span class="font-semibold text-sage-700">{{ item.name }}</span>
                    <span v-if="item.evidence" class="text-ink-muted"> — {{ item.evidence }}</span>
                  </li>
                </ul>

                <div v-if="activeReport.comparison?.doctor_note" class="rounded-block bg-sage-tint p-3.5 text-label text-sage-800">
                  <p class="leading-relaxed">{{ activeReport.comparison.doctor_note }}</p>
                </div>
              </section>

              <section class="m3-surface space-y-3.5 rounded-card-compact p-4">
                <div class="flex items-center justify-between gap-2">
                  <h2 class="flex items-center gap-1.5 text-body-sm font-semibold text-ink-main">
                    <ScanEye class="h-4 w-4 text-sage-700" />
                    <span>糖网分期与多病种筛查</span>
                  </h2>
                  <span class="tabular-nums text-label font-bold text-ink-main">
                    {{ drGrade !== null ? `DR ${drGrade} 级` : "待复核" }}
                  </span>
                </div>

                <div class="grid grid-cols-5 gap-1.5">
                  <div
                    v-for="stage in DR_STAGES"
                    :key="stage.grade"
                    class="rounded-chip border py-2 text-center transition-colors"
                    :class="drGrade === stage.grade ? stage.activeClass : stage.passiveClass"
                  >
                    <div class="tabular-nums text-caption font-bold">{{ stage.grade }}级</div>
                    <div class="text-caption opacity-90">{{ stage.shortLabel }}</div>
                  </div>
                </div>

                <div>
                  <div v-if="reachedLabels.length" class="flex flex-wrap gap-1.5">
                    <span
                      v-for="item in reachedLabels"
                      :key="item.code"
                      class="rounded-full border border-apricot-soft bg-apricot-tint px-3 py-1 text-caption font-semibold text-apricot-700"
                    >
                      {{ item.name || item.code }}（{{ item.code }}）
                    </span>
                  </div>
                  <p v-else class="rounded-block bg-sage-tint/70 px-3.5 py-2.5 text-label text-sage-800">
                    多病种筛查指标均在参考线内
                  </p>
                </div>

                <div v-if="currentEyeReports.length > 1" class="flex flex-wrap items-center gap-1.5 border-t border-line-subtle pt-3">
                  <span class="mr-1 text-caption text-ink-subtle">历史归档</span>
                  <button
                    v-for="rep in currentEyeReports"
                    :key="rep.report_id"
                    type="button"
                    class="m3-pressable tabular-nums rounded-full border px-3 py-1 text-caption font-medium transition-colors"
                    :class="
                      activeReport.report_id === rep.report_id
                        ? 'border-sage-600 bg-sage-soft font-semibold text-sage-800'
                        : 'border-line-warm bg-surface-pure text-ink-muted hover:bg-oat-low'
                    "
                    @click="loadLatestEyeReport(rep.report_id)"
                  >
                    {{ rep.analyzed_utc?.slice(0, 10) }}
                  </button>
                </div>
              </section>
            </div>

            <!-- Extended Ophthalmic & Quantitative Panel -->
            <div v-if="activeReport.extended_findings" class="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
              <!-- Left: Optic Disc Quantitative & Lesion Burden -->
              <section class="m3-surface space-y-3.5 rounded-card-compact p-4">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <h2 class="flex items-center gap-1.5 text-body-sm font-semibold text-ink-main">
                    <Gauge class="h-4 w-4 text-sage-700" />
                    <span>视盘定量与病灶负荷</span>
                  </h2>
                  <span
                    v-if="activeReport.extended_findings.optic_disc?.asymmetry_note"
                    class="tabular-nums rounded-full px-2.5 py-0.5 text-caption font-semibold"
                    :class="
                      activeReport.extended_findings.optic_disc.asymmetry_alert
                        ? 'bg-rose-soft text-rose-700'
                        : 'bg-sage-tint text-sage-800'
                    "
                  >
                    ΔvCDR {{ activeReport.extended_findings.optic_disc.inter_eye_vcdr_diff?.toFixed(2) }}
                  </span>
                </div>

                <div v-if="activeReport.extended_findings.optic_disc" class="space-y-3">
                  <div class="grid grid-cols-3 gap-2.5 text-center">
                    <div class="rounded-block bg-oat-low p-3">
                      <div class="text-caption text-ink-subtle">vCDR</div>
                      <div class="tabular-nums mt-0.5 text-title-sm font-bold text-ink-main">
                        {{ activeReport.extended_findings.optic_disc.vcdr.toFixed(2) }}
                      </div>
                    </div>
                    <div class="rounded-block bg-oat-low p-3">
                      <div class="text-caption text-ink-subtle">hCDR</div>
                      <div class="tabular-nums mt-0.5 text-title-sm font-bold text-ink-main">
                        {{ activeReport.extended_findings.optic_disc.hcdr.toFixed(2) }}
                      </div>
                    </div>
                    <div class="rounded-block bg-oat-low p-3">
                      <div class="text-caption text-ink-subtle">aCDR</div>
                      <div class="tabular-nums mt-0.5 text-title-sm font-bold text-ink-main">
                        {{ activeReport.extended_findings.optic_disc.acdr.toFixed(2) }}
                      </div>
                    </div>
                  </div>

                  <!-- vCDR Visual Scale with 0.50 & 0.65 Ticks -->
                  <div class="rounded-block bg-oat-low/75 p-3.5">
                    <div class="relative pt-1 pb-1">
                      <div class="relative h-2.5 overflow-hidden rounded-full bg-gradient-to-r from-sage-500 via-apricot-500 to-rose-600">
                        <span
                          class="absolute top-0 bottom-0 left-1/2 w-px bg-surface-pure/90"
                          title="参考阈值 0.50"
                          aria-hidden="true"
                        />
                        <span
                          class="absolute top-0 bottom-0 left-[65%] w-px bg-surface-pure/90"
                          title="警戒阈值 0.65"
                          aria-hidden="true"
                        />
                      </div>
                      <span
                        class="absolute top-0.5 h-3.5 w-1.5 -translate-x-1/2 rounded-full bg-surface-pure ring-2 ring-ink-main"
                        :style="{ left: `${Math.min(98, Math.max(2, activeReport.extended_findings.optic_disc.vcdr * 100))}%` }"
                      />
                    </div>
                    <div class="tabular-nums flex justify-between text-caption text-ink-subtle">
                      <span>0.0</span>
                      <span>0.50</span>
                      <span>0.65</span>
                      <span>1.0</span>
                    </div>
                    <p class="mt-2 text-caption leading-relaxed text-ink-muted">
                      {{ activeReport.extended_findings.optic_disc.clinical_hint }}
                    </p>
                  </div>
                </div>
                <p v-else class="rounded-block bg-oat-low p-3 text-label text-ink-muted">
                  暂无视盘/视杯分割掩码。
                </p>

                <!-- Lesion Burden Grid -->
                <div v-if="activeReport.extended_findings.lesion_burden?.available" class="border-t border-line-subtle pt-3">
                  <div class="mb-2 flex items-center justify-between text-label">
                    <span class="font-medium text-ink-muted">四类病灶面积</span>
                    <span class="tabular-nums font-bold text-ink-main">
                      {{ activeReport.extended_findings.lesion_burden.total_permille }}‰
                    </span>
                  </div>
                  <div class="grid grid-cols-2 gap-2">
                    <div
                      v-for="item in activeReport.extended_findings.lesion_burden.items"
                      :key="item.code"
                      class="flex items-center justify-between rounded-chip border border-line-subtle bg-surface-pure px-3 py-2 text-caption"
                    >
                      <span class="font-semibold text-ink-main">{{ item.name }}</span>
                      <span class="tabular-nums" :class="item.present ? 'font-bold text-apricot-700' : 'text-ink-subtle'">
                        {{ item.present ? `${item.quadrants}/4象限 · ${item.area_permille}‰` : "未见" }}
                      </span>
                    </div>
                  </div>
                  <p
                    v-if="activeReport.extended_findings.lesion_burden.four_two_one_hint"
                    class="mt-2 rounded-chip bg-apricot-tint px-3 py-2 text-caption font-semibold text-apricot-700"
                  >
                    {{ activeReport.extended_findings.lesion_burden.four_two_one_hint }}
                  </p>
                </div>
              </section>

              <!-- Right: Extended Ophthalmic & Systemic Windows -->
              <section class="m3-surface rounded-card-compact p-4">
                <h2 class="mb-2 flex items-center gap-1.5 text-body-sm font-semibold text-ink-main">
                  <Activity class="h-4 w-4 text-apricot-700" />
                  <span>综合眼病与慢病线索</span>
                </h2>

                <div class="divide-y divide-line-subtle">
                  <div class="py-3 first:pt-1">
                    <div class="flex flex-wrap items-center justify-between gap-2">
                      <span class="text-label font-semibold text-ink-main">屈光介质</span>
                      <span
                        class="tabular-nums rounded-full px-2.5 py-0.5 text-caption font-semibold"
                        :class="
                          activeReport.extended_findings.media_clarity?.status === 'cataract_suspect'
                            ? 'bg-apricot-soft text-apricot-700'
                            : 'bg-sage-tint text-sage-800'
                        "
                      >
                        {{ activeReport.extended_findings.media_clarity?.label }}
                        <template v-if="activeReport.extended_findings.media_clarity?.clarity_score !== null">
                          · {{ activeReport.extended_findings.media_clarity.clarity_score }}分
                        </template>
                      </span>
                    </div>
                    <p class="mt-1 text-label leading-relaxed text-ink-muted">
                      {{ activeReport.extended_findings.media_clarity?.clinical_hint }}
                    </p>
                  </div>

                  <div class="py-3">
                    <div class="flex flex-wrap items-center justify-between gap-2">
                      <span class="text-label font-semibold text-ink-main">微血管慢病窗口</span>
                      <span
                        class="rounded-full px-2.5 py-0.5 text-caption font-semibold"
                        :class="
                          activeReport.extended_findings.systemic_vascular?.level === 'high'
                            ? 'bg-rose-soft text-rose-700'
                            : activeReport.extended_findings.systemic_vascular?.level === 'moderate'
                              ? 'bg-apricot-tint text-apricot-700'
                              : 'bg-sage-tint text-sage-800'
                        "
                      >
                        {{ activeReport.extended_findings.systemic_vascular?.label }}
                      </span>
                    </div>
                    <p class="mt-1 text-label leading-relaxed text-ink-muted">
                      {{ activeReport.extended_findings.systemic_vascular?.clinical_hint }}
                    </p>
                  </div>

                  <div class="py-3 last:pb-1">
                    <div class="flex flex-wrap items-center justify-between gap-2">
                      <span class="text-label font-semibold text-ink-main">近视与黄斑</span>
                      <span class="rounded-full bg-oat-low px-2.5 py-0.5 text-caption font-semibold text-ink-main">
                        {{ activeReport.extended_findings.macula_myopia?.label }}
                      </span>
                    </div>
                    <p class="mt-1 text-label leading-relaxed text-ink-muted">
                      {{ activeReport.extended_findings.macula_myopia?.clinical_hint }}
                    </p>
                  </div>
                </div>
              </section>
            </div>
          </template>
        </div>
      </div>
    </main>

    <!-- Backdrop on <1024px when drawer open -->
    <Transition name="loader-fade">
      <div
        v-if="appState.doctorAssistantOpen"
        class="absolute inset-0 z-10 bg-black/35 lg:hidden"
        aria-hidden="true"
        @click="appState.doctorAssistantOpen = false"
      />
    </Transition>

    <!-- Floating / Docked AI Clinical Assistant Drawer -->
    <Transition name="drawer-slide">
      <aside
        v-if="appState.doctorAssistantOpen"
        aria-label="临床会诊助手"
        class="absolute top-0 right-0 bottom-0 z-20 flex w-full max-w-[410px] flex-col border-l border-line-warm bg-card-warm shadow-2xl"
      >
        <div class="flex items-center justify-between gap-2 border-b border-line-subtle px-4 py-3">
          <div class="flex min-w-0 items-center gap-2">
            <h2 class="text-body-sm font-semibold text-ink-main">会诊助手</h2>
            <span class="rounded-full bg-oat-low px-2.5 py-0.5 text-caption font-medium text-ink-muted">
              {{ overview?.patient?.name || "当前患者" }} · {{ activeEye === "left" ? "OS" : "OD" }}
            </span>
          </div>
          <AppButton
            variant="ghost"
            size="sm"
            icon-only
            aria-label="收起会诊助手"
            @click="appState.doctorAssistantOpen = false"
          >
            <PanelRightClose class="h-4 w-4" />
          </AppButton>
        </div>

        <div ref="assistantScrollRef" aria-live="polite" class="stable-scroll flex-1 space-y-5 overflow-y-auto bg-surface-pure px-4 py-5">
          <div
            v-for="m in assistantMessages"
            :key="m.id"
            class="msg-animate-in flex flex-col"
            :class="m.who === 'user' ? 'items-end' : 'items-start'"
          >
            <div
              v-if="m.who === 'user'"
              class="max-w-[85%] rounded-block bg-oat-low px-3.5 py-2 text-label leading-relaxed text-ink-main"
            >
              {{ m.text }}
            </div>
            <div v-else class="w-full min-w-0 text-label">
              <ThinkingCapsule
                v-if="m.streaming && !m.text"
                :streaming="true"
                :has-text="false"
                :live-step="m.liveStep"
                :live-steps="m.liveSteps"
                role="doctor"
                compact
              />
              <template v-else>
                <div v-if="m.clinical_level" class="mb-2">
                  <LevelBadge :level="m.clinical_level" />
                </div>
                <div
                  class="md-prose text-label leading-relaxed text-ink-main"
                  :class="m.streaming ? 'streaming-caret' : ''"
                  v-html="renderSafeMarkdown(m.text)"
                />
                <RichMediaCards
                  v-if="!m.streaming && m.media_cards?.length"
                  :cards="m.media_cards"
                  role="doctor"
                  compact
                />
                <ThinkingCapsule
                  :streaming="m.streaming"
                  :has-text="Boolean(m.text)"
                  :live-step="m.liveStep"
                  :live-steps="m.liveSteps"
                  :agent-trace="m.agent_trace"
                  :citations="m.citations"
                  role="doctor"
                  compact
                />
              </template>
            </div>
          </div>
        </div>

        <ChatComposer
          v-model="assistantInput"
          input-id="docAssistInput"
          :disabled="assistantSending"
          :quick-prompts="doctorQuickPrompts"
          placeholder="输入临床指南追问或影像复核问题..."
          compact
          @submit="submitAssistantInput"
          @pick-prompt="(p) => sendAssistant(p.query, p.action)"
        />
      </aside>
    </Transition>
  </div>
</template>
