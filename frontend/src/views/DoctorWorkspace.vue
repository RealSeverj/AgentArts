<script setup>
import { computed, nextTick, onMounted, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";
import {
  Eye,
  Search,
  Sparkles,
  FileText,
  PanelRightOpen,
  PanelRightClose,
  Send,
  Home,
  Camera,
  Clock,
  CheckCircle2,
  GitBranch,
  ChevronDown,
  ChevronUp,
  Layers,
  Columns2,
  Image as ImageIcon,
} from "lucide-vue-next";
import {
  getPatientOverview,
  getReportDetail,
  listPatients,
  normalizeMediaUrl,
  streamPortalChat,
} from "../api/portal";
import { appState, openReportPreview } from "../composables/useAppState";
import { renderSafeMarkdown } from "../utils/safeMarkdown";
import AppCheckbox from "../components/ui/AppCheckbox.vue";
import AnalysisProgress from "../components/ui/AnalysisProgress.vue";
import LevelBadge from "../components/ui/LevelBadge.vue";
import SystemStatusPopover from "../components/ui/SystemStatusPopover.vue";

const route = useRoute();
const router = useRouter();

const patients = ref([]);
const searchQuery = ref("");
const onlyPending = ref(false);
const selectedPhone = ref("");
const overview = ref(null);
const activeEye = ref("left"); // left | right
const activeReport = ref(null);
const loadingReport = ref(false);
const analyzing = ref(false);
const analysisProgress = ref({ step: 1, total: 4, label: "准备执行六模型辅助分析..." });
const viewerMode = ref("split"); // original | overlay | split

// Right collapsible AI clinical assistant drawer
const assistantOpen = ref(false);
const assistantMessages = ref([
  {
    id: "doc-welcome",
    who: "agent",
    text: "医生您好，临床辅助会诊助手已就绪。您可以随时针对当前患者的影像分期、病灶定位或指南边界发起追问。",
  },
]);
const assistantInput = ref("");
const assistantSending = ref(false);
const assistantScrollRef = ref(null);
const expandedTrace = ref({});

const filteredPatients = computed(() => {
  const q = searchQuery.value.trim().toLowerCase();
  return patients.value.filter((p) => {
    if (onlyPending.value && !(p.pending_count > 0 || p.has_pending)) return false;
    if (!q) return true;
    return (p.name || "").toLowerCase().includes(q) || (p.phone || "").includes(q);
  });
});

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

async function loadPatientsList() {
  const list = await listPatients();
  patients.value = list;
  const queryPhone = typeof route.query.phone === "string" ? route.query.phone : "";
  if (queryPhone && list.some((p) => p.phone === queryPhone)) {
    await selectPatient(queryPhone);
  } else if (!selectedPhone.value && list.length) {
    await selectPatient(list[0].phone);
  }
}

async function selectPatient(phone) {
  selectedPhone.value = phone;
  overview.value = await getPatientOverview(phone);
  if (overview.value?.pending_eyes?.length) {
    activeEye.value = overview.value.pending_eyes[0];
  } else if (overview.value?.available_eyes?.length) {
    activeEye.value = overview.value.available_eyes[0];
  } else {
    activeEye.value = "left";
  }
  await loadLatestEyeReport();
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
    const det = await getReportDetail(targetId);
    activeReport.value = det;
    if (det && !det.has_overlay && viewerMode.value !== "original") {
      viewerMode.value = "original";
    } else if (det?.has_overlay && viewerMode.value === "original") {
      viewerMode.value = "split";
    }
  } finally {
    loadingReport.value = false;
  }
}

async function switchEye(eyeKey) {
  activeEye.value = eyeKey;
  await loadLatestEyeReport();
}

async function runAiDiagnosis() {
  if (!selectedPhone.value || analyzing.value) return;
  analyzing.value = true;
  analysisProgress.value = { step: 1, total: 4, label: "正在读取院内待分析新片..." };
  const eyeCn = activeEye.value === "left" ? "左眼" : "右眼";
  try {
    const activeBackend = appState.backend;
    let finalData = null;
    await streamPortalChat(
      {
        role: "doctor",
        backend: activeBackend,
        session_id: appState.sessionIds[`doctor_${activeBackend}`],
        phone: selectedPhone.value,
        action: "report_or_diagnose",
        eye: activeEye.value,
        query: `请你辅助诊断一下病人${eyeCn}的病情`,
      },
      {
        onStage: (st) => {
          analysisProgress.value = st;
        },
        onDone: (d) => {
          finalData = d;
        },
      }
    );
    if (finalData?.overview) {
      overview.value = finalData.overview;
    } else {
      overview.value = await getPatientOverview(selectedPhone.value);
    }
    await loadLatestEyeReport();
    patients.value = await listPatients();

    if (finalData?.reply) {
      assistantMessages.value.push({
        id: `doc-auto-${Date.now()}`,
        who: "agent",
        text: finalData.reply,
        clinical_level: finalData.clinical_level || finalData.clinical_decision?.level || null,
        agent_trace: finalData.agent_trace || [],
        citations: finalData.citations || [],
      });
    }
  } finally {
    analyzing.value = false;
  }
}

async function sendAssistant(text, action = "auto") {
  const q = (text || "").trim();
  if (!q || assistantSending.value || !selectedPhone.value) return;
  assistantOpen.value = true;
  assistantMessages.value.push({
    id: `du-${Date.now()}-${Math.random()}`,
    who: "user",
    text: q,
  });

  const placeholder = {
    id: `da-${Date.now()}-${Math.random()}`,
    who: "agent",
    text: "",
    streaming: true,
    stage: { step: 1, total: 4, label: "正在关联当前患者临床档案..." },
    clinical_level: null,
    agent_trace: [],
    citations: [],
  };
  assistantMessages.value.push(placeholder);
  const msgIdx = assistantMessages.value.length - 1;

  assistantSending.value = true;
  const activeBackend = appState.backend;
  try {
    await streamPortalChat(
      {
        role: "doctor",
        backend: activeBackend,
        session_id: appState.sessionIds[`doctor_${activeBackend}`],
        phone: selectedPhone.value,
        action,
        eye: activeEye.value,
        query: q,
      },
      {
        onStage: (st) => {
          assistantMessages.value[msgIdx].stage = st;
        },
        onDelta: (chunk) => {
          assistantMessages.value[msgIdx].stage = null;
          assistantMessages.value[msgIdx].text += chunk;
          nextTick(() => {
            if (assistantScrollRef.value) {
              assistantScrollRef.value.scrollTop = assistantScrollRef.value.scrollHeight;
            }
          });
        },
        onDone: async (data) => {
          const item = assistantMessages.value[msgIdx];
          item.streaming = false;
          item.stage = null;
          if (!item.text && data?.reply) item.text = data.reply;
          item.clinical_level = data?.clinical_level || data?.clinical_decision?.level || null;
          item.agent_trace = data?.agent_trace || [];
          item.citations = data?.citations || [];
          if (data?.overview) {
            overview.value = data.overview;
            await loadLatestEyeReport();
          }
        },
        onError: (err) => {
          const item = assistantMessages.value[msgIdx];
          item.streaming = false;
          item.stage = null;
          item.text = err?.reply || "会诊请求失败，请检查网络或本地后端服务。";
        },
      }
    );
  } catch {
    const item = assistantMessages.value[msgIdx];
    item.streaming = false;
    item.stage = null;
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

function onAssistantKeydown(e) {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    submitAssistantInput();
  }
}

watch(
  () => assistantMessages.value.length,
  async () => {
    await nextTick();
    if (assistantScrollRef.value) {
      assistantScrollRef.value.scrollTop = assistantScrollRef.value.scrollHeight;
    }
  }
);

onMounted(loadPatientsList);
</script>

<template>
  <div class="flex h-screen flex-col overflow-hidden bg-cream-canvas">
    <!-- Top Clinical Workstation Header -->
    <header class="z-20 flex shrink-0 items-center justify-between gap-3 border-b border-line-warm bg-card-warm px-4 py-2.5 sm:px-6">
      <div class="flex items-center gap-3">
        <button
          type="button"
          class="inline-flex h-9 w-9 items-center justify-center rounded-xl bg-oat-low text-ink-muted transition-colors hover:bg-oat-surface hover:text-ink-main"
          aria-label="返回入口首页"
          @click="router.push('/')"
        >
          <Home class="h-4 w-4" />
        </button>
        <div class="flex items-center gap-2">
          <div class="flex h-9 w-9 items-center justify-center rounded-xl bg-sage-soft text-sage-700">
            <Eye class="h-5 w-5" />
          </div>
          <div>
            <h1 class="text-sm font-bold text-ink-main">眼科临床辅助阅片工作站</h1>
            <p class="hidden text-[11px] text-ink-muted sm:block">院内 PACS 同步影像 · 六模型与四类病灶辅助复核</p>
          </div>
        </div>
      </div>

      <div class="flex items-center gap-2">
        <button
          type="button"
          class="hidden min-h-9 items-center gap-1.5 rounded-full border border-line-warm bg-white px-3.5 text-xs font-semibold text-ink-main transition-colors hover:bg-oat-low sm:inline-flex"
          @click="router.push('/imaging')"
        >
          <Camera class="h-3.5 w-3.5 text-apricot-700" />
          <span>拍片室</span>
        </button>

        <button
          type="button"
          class="inline-flex min-h-9 items-center gap-1.5 rounded-full px-3.5 text-xs font-bold transition-all"
          :class="
            assistantOpen
              ? 'bg-sage-600 text-white shadow-xs'
              : 'bg-sage-tint text-sage-800 hover:bg-sage-soft'
          "
          @click="assistantOpen = !assistantOpen"
        >
          <PanelRightClose v-if="assistantOpen" class="h-4 w-4" />
          <PanelRightOpen v-else class="h-4 w-4" />
          <span>AI 临床会诊助手</span>
        </button>

        <SystemStatusPopover />
      </div>
    </header>

    <!-- 3-Pane Clinical Body -->
    <div class="flex min-h-0 flex-1 overflow-hidden">
      <!-- Left Patient Queue -->
      <aside
        aria-label="接诊患者队列"
        class="flex w-72 shrink-0 flex-col border-r border-line-warm bg-oat-low/65"
      >
        <div class="space-y-3 border-b border-line-subtle p-4">
          <div class="relative">
            <Search class="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-ink-subtle" />
            <label for="docPatientSearch" class="sr-only">搜索患者姓名或手机号</label>
            <input
              id="docPatientSearch"
              v-model="searchQuery"
              type="search"
              placeholder="搜索姓名或手机号..."
              class="m3-field !min-h-10 !pl-9 !text-xs"
            />
          </div>
          <AppCheckbox id="onlyPendingCheck" v-model="onlyPending" label="仅显示含待分析新片的患者" />
        </div>

        <ul class="flex-1 space-y-1.5 overflow-y-auto p-3">
          <li v-if="!filteredPatients.length" class="py-10 text-center text-xs text-ink-subtle">
            没有符合条件的接诊档案
          </li>
          <li v-for="p in filteredPatients" :key="p.phone">
            <button
              type="button"
              class="w-full rounded-2xl border p-3 text-left transition-all"
              :class="
                selectedPhone === p.phone
                  ? 'border-sage-600 bg-card-warm shadow-xs'
                  : 'border-transparent bg-card-warm/60 hover:border-line-warm hover:bg-card-warm'
              "
              @click="selectPatient(p.phone)"
            >
              <div class="flex items-center justify-between gap-2">
                <span class="text-sm font-bold text-ink-main">{{ p.name }}</span>
                <span class="text-[11px] text-ink-subtle">{{ p.gender }} · {{ p.age }}岁</span>
              </div>
              <div class="mt-0.5 text-[11px] text-ink-muted">{{ p.phone }}</div>
              <div class="mt-2 flex flex-wrap items-center gap-1.5">
                <span
                  v-if="p.pending_count > 0"
                  class="inline-flex items-center gap-1 rounded-full bg-apricot-soft px-2 py-0.5 text-[10.5px] font-bold text-apricot-700"
                >
                  <Clock class="h-3 w-3" />
                  {{ p.pending_count }} 张新片待阅
                </span>
                <span
                  v-else
                  class="inline-flex items-center gap-1 rounded-full bg-sage-tint px-2 py-0.5 text-[10.5px] font-medium text-sage-700"
                >
                  <CheckCircle2 class="h-3 w-3" />
                  已归档
                </span>
              </div>
            </button>
          </li>
        </ul>
      </aside>

      <!-- Center Native Clinical Reader -->
      <main class="min-w-0 flex-1 overflow-y-auto p-5 sm:p-6">
        <div v-if="!overview?.patient" class="flex h-full items-center justify-center text-sm text-ink-muted">
          请从左侧队列选择一位患者开始阅片。
        </div>

        <div v-else class="mx-auto max-w-5xl space-y-5">
          <!-- Patient Clinical Banner (Fixed 2-row layout to prevent any CLS jump when switching eyes) -->
          <section class="rounded-3xl border border-line-warm bg-card-warm p-5 shadow-2xs">
            <div>
              <div class="flex flex-wrap items-center gap-2.5">
                <h2 class="text-lg font-bold text-ink-main">{{ overview.patient.name }}</h2>
                <span class="rounded-full bg-oat-low px-2.5 py-0.5 text-xs font-medium text-ink-muted">
                  {{ overview.patient.gender }} · {{ overview.patient.age }} 岁 · {{ overview.patient.phone }}
                </span>
                <LevelBadge
                  v-if="activeReport"
                  :level="activeReport.care_plan?.clinical_decision?.level || 'L0'"
                  :title="activeReport.care_plan?.clinical_decision?.title || ''"
                  size="md"
                />
              </div>
              <p class="mt-1.5 text-xs text-ink-muted">
                <span class="font-semibold text-ink-main">慢病史：</span>{{ overview.patient.chronic_history || "未记录" }}
                <span class="mx-2 text-line-warm">|</span>
                <span class="font-semibold text-ink-main">眼科史：</span>{{ overview.patient.eye_history || "未记录" }}
              </p>
            </div>

            <!-- Dedicated Fixed-Height Action Bar -->
            <div class="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-line-subtle pt-3.5">
              <div class="inline-flex rounded-full bg-oat-low p-1">
                <button
                  v-for="eyeKey in ['left', 'right']"
                  :key="eyeKey"
                  type="button"
                  class="relative inline-flex min-h-9 items-center gap-1.5 rounded-full px-4 text-xs font-bold transition-all"
                  :class="
                    activeEye === eyeKey
                      ? 'bg-sage-600 text-white shadow-xs'
                      : 'text-ink-muted hover:text-ink-main'
                  "
                  @click="switchEye(eyeKey)"
                >
                  <span>{{ eyeKey === "left" ? "左眼 OS" : "右眼 OD" }}</span>
                  <span
                    v-if="(overview.pending_eyes || []).includes(eyeKey)"
                    class="h-2 w-2 rounded-full bg-apricot-500"
                    title="有待分析新片"
                  />
                </button>
              </div>

              <div class="flex flex-wrap items-center gap-2">
                <button
                  v-if="currentEyePending"
                  type="button"
                  :disabled="analyzing"
                  class="inline-flex min-h-10 items-center gap-1.5 rounded-full bg-apricot-500 px-4 text-xs font-bold text-white shadow-xs transition-colors hover:bg-apricot-700 disabled:opacity-55"
                  @click="runAiDiagnosis"
                >
                  <Sparkles class="h-3.5 w-3.5" />
                  <span>{{ analyzing ? "六模型分析中..." : "AI 辅助分析待阅新片" }}</span>
                </button>

                <button
                  v-if="activeReport"
                  type="button"
                  class="inline-flex min-h-10 items-center gap-1.5 rounded-full border border-line-warm bg-white px-4 text-xs font-semibold text-ink-main transition-colors hover:bg-oat-low"
                  @click="
                    openReportPreview(
                      activeReport.urls?.doctor_report_url,
                      `${overview.patient.name} ${activeEye === 'left' ? '左眼（OS）' : '右眼（OD）'}临床辅助报告`
                    )
                  "
                >
                  <FileText class="h-3.5 w-3.5 text-sage-700" />
                  <span>A4 临床报告 / PDF</span>
                </button>
              </div>
            </div>

            <!-- Live Analysis Progress Bar -->
            <Transition name="collapse-fade">
              <div v-if="analyzing" class="mt-3.5">
                <AnalysisProgress
                  :step="analysisProgress.step"
                  :total="analysisProgress.total"
                  :label="analysisProgress.label"
                />
              </div>
            </Transition>
          </section>

          <!-- Native Fundus Image & Lesion Overlay Viewer -->
          <section class="overflow-hidden rounded-3xl border border-line-warm bg-[#181715] text-white shadow-sm">
            <div class="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 px-5 py-3">
              <div class="flex items-center gap-2 text-xs font-semibold text-stone-200">
                <span>{{ activeEye === "left" ? "左眼（OS）" : "右眼（OD）" }}眼底阅片器</span>
                <span v-if="activeReport" class="text-stone-400">
                  · {{ activeReport.analyzed_utc?.slice(0, 19).replace("T", " ") }}
                </span>
              </div>

              <div v-if="activeReport" class="inline-flex rounded-full bg-white/10 p-0.5 text-xs">
                <button
                  type="button"
                  class="inline-flex items-center gap-1 rounded-full px-3 py-1 transition-colors"
                  :class="viewerMode === 'original' ? 'bg-sage-600 text-white font-semibold' : 'text-stone-300 hover:text-white'"
                  @click="viewerMode = 'original'"
                >
                  <ImageIcon class="h-3.5 w-3.5" />
                  <span>原图</span>
                </button>
                <button
                  v-if="activeReport.has_overlay"
                  type="button"
                  class="inline-flex items-center gap-1 rounded-full px-3 py-1 transition-colors"
                  :class="viewerMode === 'overlay' ? 'bg-apricot-500 text-white font-semibold' : 'text-stone-300 hover:text-white'"
                  @click="viewerMode = 'overlay'"
                >
                  <Layers class="h-3.5 w-3.5" />
                  <span>病灶热区</span>
                </button>
                <button
                  v-if="activeReport.has_overlay"
                  type="button"
                  class="inline-flex items-center gap-1 rounded-full px-3 py-1 transition-colors"
                  :class="viewerMode === 'split' ? 'bg-sage-600 text-white font-semibold' : 'text-stone-300 hover:text-white'"
                  @click="viewerMode = 'split'"
                >
                  <Columns2 class="h-3.5 w-3.5" />
                  <span>双图对照</span>
                </button>
              </div>
            </div>

            <div class="p-5">
              <div v-if="loadingReport" class="py-20 text-center text-xs text-stone-400">正在加载影像与报告...</div>

              <div v-else-if="!activeReport" class="py-16 text-center">
                <p class="text-sm text-stone-300">
                  {{ currentEyePending ? "该眼别有待分析新片，请点击上方「AI 辅助分析待阅新片」运行六模型与病灶定位。" : "该眼别暂无已归档影像报告。" }}
                </p>
              </div>

              <div
                v-else
                class="grid gap-4"
                :class="viewerMode === 'split' && activeReport.has_overlay ? 'grid-cols-1 md:grid-cols-2' : 'grid-cols-1'"
              >
                <figure v-if="viewerMode === 'original' || viewerMode === 'split'" class="text-center">
                  <img
                    :src="normalizeMediaUrl(activeReport.urls?.original_url)"
                    alt="眼底原图"
                    class="mx-auto max-h-[340px] rounded-2xl object-contain"
                  />
                  <figcaption class="mt-2 text-[11px] text-stone-400">眼底原图</figcaption>
                </figure>

                <figure v-if="activeReport.has_overlay && (viewerMode === 'overlay' || viewerMode === 'split')" class="text-center">
                  <img
                    :src="normalizeMediaUrl(activeReport.urls?.overlay_url)"
                    alt="四类病灶候选定位叠加图"
                    class="mx-auto max-h-[340px] rounded-2xl object-contain"
                  />
                  <figcaption class="mt-2 text-[11px] text-stone-400">四类病灶候选热区叠加图</figcaption>
                </figure>
              </div>

              <!-- Lesion Legend -->
              <div v-if="lesionLegend.length" class="mt-4 flex flex-wrap items-center justify-center gap-2 border-t border-white/10 pt-3">
                <span class="text-[11px] text-stone-400">检出病灶候选：</span>
                <span
                  v-for="lg in lesionLegend"
                  :key="lg.code || lg.name"
                  class="rounded-full bg-white/10 px-2.5 py-0.5 text-[11px] font-medium text-stone-200"
                >
                  {{ lg.name }}
                </span>
              </div>
            </div>
          </section>

          <!-- Structured Clinical Evidence Grid -->
          <div v-if="activeReport" class="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <!-- Left: Triage & Longitudinal Comparison -->
            <section class="space-y-4 rounded-3xl border border-line-warm bg-card-warm p-5 shadow-2xs">
              <div class="flex items-center justify-between">
                <h3 class="text-sm font-bold text-ink-main">转诊分诊决策与复核依据</h3>
                <LevelBadge
                  :level="activeReport.care_plan?.clinical_decision?.level || 'L0'"
                  :title="activeReport.care_plan?.priority_label || ''"
                />
              </div>

              <div class="grid grid-cols-2 gap-3 text-xs">
                <div class="rounded-2xl bg-oat-low p-3">
                  <div class="text-ink-subtle">建议专科去向</div>
                  <div class="mt-1 font-bold text-ink-main">
                    {{ activeReport.care_plan?.clinical_decision?.destination || "眼科专科复核" }}
                  </div>
                </div>
                <div class="rounded-2xl bg-oat-low p-3">
                  <div class="text-ink-subtle">建议复核时限</div>
                  <div class="mt-1 font-bold text-sage-800">
                    {{ activeReport.care_plan?.followup_time || "--" }}
                  </div>
                </div>
              </div>

              <div v-if="activeReport.care_plan?.clinical_decision?.trigger_items?.length" class="text-xs">
                <div class="mb-1.5 font-semibold text-ink-muted">转诊触发依据</div>
                <ul class="space-y-1.5">
                  <li
                    v-for="item in activeReport.care_plan.clinical_decision.trigger_items"
                    :key="item.code"
                    class="rounded-xl border border-line-subtle bg-white px-3 py-2 text-ink-main"
                  >
                    <span class="font-bold text-sage-700">{{ item.name }}</span>
                    <span v-if="item.evidence" class="text-ink-muted"> — {{ item.evidence }}</span>
                  </li>
                </ul>
              </div>

              <div v-if="activeReport.comparison?.doctor_note" class="rounded-2xl bg-sage-tint p-3.5 text-xs text-sage-800">
                <div class="font-bold">同眼跨期纵向对照</div>
                <p class="mt-1 leading-relaxed">{{ activeReport.comparison.doctor_note }}</p>
              </div>
            </section>

            <!-- Right: DR Stage Bar & Screening Labels -->
            <section class="space-y-4 rounded-3xl border border-line-warm bg-card-warm p-5 shadow-2xs">
              <h3 class="text-sm font-bold text-ink-main">糖网专病分期与多病种筛查明细</h3>

              <!-- DR 0-4 Progress Bar -->
              <div class="rounded-2xl bg-oat-low p-4">
                <div class="mb-2 flex items-center justify-between text-xs">
                  <span class="font-semibold text-ink-muted">糖尿病视网膜病变（DR）分期</span>
                  <span class="font-bold text-ink-main">
                    {{ drGrade !== null ? `DR ${drGrade} 级` : "未完成 / 待复核" }}
                  </span>
                </div>
                <div class="grid grid-cols-5 gap-1.5">
                  <div
                    v-for="g in [0, 1, 2, 3, 4]"
                    :key="g"
                    class="rounded-xl py-1.5 text-center text-xs font-bold transition-colors"
                    :class="
                      drGrade === g
                        ? g >= 3
                          ? 'bg-[#B9382C] text-white'
                          : g === 2
                            ? 'bg-apricot-500 text-white'
                            : 'bg-sage-600 text-white'
                        : 'bg-white text-ink-subtle'
                    "
                  >
                    {{ g }}级
                  </div>
                </div>
              </div>

              <div class="text-xs">
                <div class="mb-2 font-semibold text-ink-muted">达到研究筛查线项目</div>
                <div v-if="reachedLabels.length" class="flex flex-wrap gap-1.5">
                  <span
                    v-for="item in reachedLabels"
                    :key="item.code"
                    class="rounded-full border border-apricot-soft bg-apricot-tint px-3 py-1 text-xs font-semibold text-apricot-700"
                  >
                    {{ item.name || item.code }}（{{ item.code }}）
                  </span>
                </div>
                <p v-else class="rounded-2xl bg-sage-tint/70 px-3.5 py-2.5 text-sage-800">
                  本次各项多病种研究筛查指标均未超过研究筛查线。
                </p>
              </div>

              <div v-if="currentEyeReports.length > 1" class="border-t border-line-subtle pt-3 text-xs">
                <div class="mb-2 font-semibold text-ink-muted">该眼别历史归档切换</div>
                <div class="flex flex-wrap gap-1.5">
                  <button
                    v-for="rep in currentEyeReports"
                    :key="rep.report_id"
                    type="button"
                    class="rounded-full border px-3 py-1 text-xs font-medium transition-colors"
                    :class="
                      activeReport.report_id === rep.report_id
                        ? 'border-sage-600 bg-sage-soft text-sage-800 font-bold'
                        : 'border-line-warm bg-white text-ink-muted hover:bg-oat-low'
                    "
                    @click="loadLatestEyeReport(rep.report_id)"
                  >
                    {{ rep.analyzed_utc?.slice(0, 10) }}
                  </button>
                </div>
              </div>
            </section>
          </div>
        </div>
      </main>

      <!-- Right Collapsible AI Clinical Assistant Drawer -->
      <Transition name="drawer-slide">
        <aside
          v-if="assistantOpen"
          aria-label="AI 临床会诊助手"
          class="flex w-96 shrink-0 flex-col border-l border-line-warm bg-card-warm shadow-lg"
        >
          <div class="flex items-center justify-between border-b border-line-subtle px-4 py-3">
            <div>
              <h2 class="text-sm font-bold text-ink-main">AI 临床会诊助手</h2>
              <p class="text-[11px] text-ink-muted">
                已关联 {{ overview?.patient?.name || "当前患者" }} · {{ activeEye === "left" ? "左眼 OS" : "右眼 OD" }}
              </p>
            </div>
            <button
              type="button"
              class="rounded-full p-1.5 text-ink-muted hover:bg-oat-low"
              aria-label="收起会诊助手"
              @click="assistantOpen = false"
            >
              <PanelRightClose class="h-4 w-4" />
            </button>
          </div>

          <div ref="assistantScrollRef" aria-live="polite" class="flex-1 space-y-3 overflow-y-auto bg-cream-canvas/50 p-4">
            <div
              v-for="m in assistantMessages"
              :key="m.id"
              class="flex flex-col"
              :class="m.who === 'user' ? 'items-end' : 'items-start'"
            >
              <div
                v-if="m.who === 'user'"
                class="max-w-[85%] rounded-2xl rounded-br-sm bg-sage-600 px-3.5 py-2.5 text-xs text-white"
              >
                {{ m.text }}
              </div>
              <div
                v-else
                class="w-full rounded-2xl rounded-bl-sm border border-line-subtle bg-white p-3.5 text-xs shadow-2xs"
              >
                <AnalysisProgress
                  v-if="m.stage && !m.text"
                  :step="m.stage.step"
                  :total="m.stage.total"
                  :label="m.stage.label"
                  compact
                />
                <template v-else>
                  <div v-if="m.clinical_level" class="mb-2">
                    <LevelBadge :level="m.clinical_level" />
                  </div>
                  <div class="md-prose text-xs leading-relaxed text-ink-main" v-html="renderSafeMarkdown(m.text)" />
                </template>

                <div v-if="m.agent_trace?.length || m.citations?.length" class="mt-2 border-t border-line-subtle pt-1.5">
                  <button
                    type="button"
                    class="inline-flex items-center gap-1 text-[11px] font-medium text-ink-subtle hover:text-sage-700"
                    @click="expandedTrace[m.id] = !expandedTrace[m.id]"
                  >
                    <GitBranch class="h-3 w-3" />
                    <span>推理轨迹与指南依据</span>
                    <ChevronUp v-if="expandedTrace[m.id]" class="h-3 w-3" />
                    <ChevronDown v-else class="h-3 w-3" />
                  </button>
                  <div v-if="expandedTrace[m.id]" class="mt-1.5 space-y-1 rounded-xl bg-oat-low/70 p-2 text-[11px] text-ink-muted">
                    <div v-for="(s, idx) in m.agent_trace || []" :key="idx">
                      <strong class="text-sage-700">{{ s.agent }}</strong>：{{ s.summary }}
                    </div>
                    <div v-if="m.citations?.length" class="flex flex-wrap gap-1 pt-1">
                      <span
                        v-for="c in m.citations"
                        :key="c.code"
                        class="rounded-full bg-sage-tint px-2 py-0.5 text-[10px] font-semibold text-sage-700"
                      >
                        {{ c.code }}
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div class="border-t border-line-subtle p-3">
            <div class="mb-2 flex flex-wrap gap-1.5">
              <button
                type="button"
                class="rounded-full bg-oat-low px-2.5 py-1 text-[11px] font-medium text-ink-main hover:bg-sage-soft"
                @click="sendAssistant('请结合病史总结当前眼别的临床复核要点', 'report_or_diagnose')"
              >
                总结复核要点
              </button>
              <button
                type="button"
                class="rounded-full bg-oat-low px-2.5 py-1 text-[11px] font-medium text-ink-main hover:bg-sage-soft"
                @click="sendAssistant('请说明激光瘢痕 LS 与玻璃膜疣 DN 的临床鉴别边界', 'education')"
              >
                LS/DN 鉴别边界
              </button>
            </div>
            <form class="flex gap-2" @submit.prevent="submitAssistantInput">
              <label for="docAssistInput" class="sr-only">输入临床会诊问题</label>
              <input
                id="docAssistInput"
                v-model="assistantInput"
                type="text"
                :disabled="assistantSending"
                placeholder="输入会诊问题..."
                class="m3-field !min-h-10 flex-1 !text-xs"
                @keydown="onAssistantKeydown"
              />
              <button
                type="submit"
                :disabled="assistantSending || !assistantInput.trim()"
                class="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-2xl bg-sage-600 text-white hover:bg-sage-700 disabled:opacity-50"
                aria-label="发送会诊消息"
              >
                <Send class="h-4 w-4" />
              </button>
            </form>
          </div>
        </aside>
      </Transition>
    </div>
  </div>
</template>
