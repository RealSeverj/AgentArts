<script setup>
import { computed, nextTick, onMounted, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";
import {
  Search,
  Sparkles,
  FileText,
  PanelRightClose,
  Clock,
  CheckCircle2,
  Activity,
  Gauge,
} from "lucide-vue-next";
import {
  getPatientOverview,
  getReportDetail,
  listPatients,
  normalizeMediaUrl,
  streamPortalChat,
} from "../api/portal";
import { appState, openReportPreview, setActivePatientPhone } from "../composables/useAppState";
import { renderSafeMarkdown } from "../utils/safeMarkdown";
import FundusComparator from "../components/FundusComparator.vue";
import OpticalLoader from "../components/ui/OpticalLoader.vue";
import AppCheckbox from "../components/ui/AppCheckbox.vue";
import ThinkingCapsule from "../components/ui/ThinkingCapsule.vue";
import ChatComposer from "../components/ui/ChatComposer.vue";
import LevelBadge from "../components/ui/LevelBadge.vue";
import RichMediaCards from "../components/ui/RichMediaCards.vue";

const route = useRoute();
const router = useRouter();

const patients = ref([]);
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

// Right collapsible AI clinical assistant drawer (floating, zero reflow)
const assistantMessages = ref([
  {
    id: "doc-welcome",
    who: "agent",
    text: "医生您好，临床辅助会诊助手已就绪。您可以随时针对当前患者的影像分期、病灶定位或指南边界发起追问。",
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
  { label: "总结复核要点", action: "report_or_diagnose", query: "请结合病史总结当前眼别的临床复核要点" },
  { label: "LS/DN 鉴别边界", action: "education", query: "请说明激光瘢痕 LS 与玻璃膜疣 DN 的临床鉴别边界" },
];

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
  liveScanHint.value = "正在读取院内待分析新片...";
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

async function sendAssistant(text, action = "auto", { onStageUpdate } = {}) {
  const q = (text || "").trim();
  if (!q || assistantSending.value || !selectedPhone.value) return;
  appState.doctorAssistantOpen = true;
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
    liveStep: { step: 1, total: 4, label: "正在关联当前患者临床档案..." },
    liveSteps: [{ step: 1, agent: "H1 · 档案调度", label: "正在关联当前患者临床档案..." }],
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
        phone: selectedPhone.value,
        action,
        eye: activeEye.value,
        query: q,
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
  if (initialQ) {
    appState.doctorAssistantOpen = true;
    router.replace({ path: "/doctor" });
    await sendAssistant(initialQ, "auto");
  }
});
</script>

<template>
  <div class="relative flex h-full overflow-hidden bg-cream-canvas">
    <OpticalLoader
      :visible="initialBooting"
      label="正在接入院内 PACS 阅片工作站..."
      sublabel="加载接诊队列与临床辅助分诊视图"
    />

    <!-- Left Patient Queue -->
    <aside
      aria-label="接诊患者队列"
      class="hidden w-72 shrink-0 flex-col border-r border-line-warm bg-oat-low/65 lg:flex"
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

      <ul class="stable-scroll flex-1 space-y-1.5 overflow-y-auto p-3">
        <li v-if="!filteredPatients.length" class="py-10 text-center text-xs text-ink-subtle">
          没有符合条件的接诊档案
        </li>
        <li v-for="p in filteredPatients" :key="p.phone">
          <button
            type="button"
            class="m3-pressable w-full rounded-2xl border p-3 text-left transition-all"
            :class="
              selectedPhone === p.phone
                ? 'border-sage-600 bg-card-warm shadow-xs'
                : 'border-transparent bg-card-warm/60 hover:border-line-warm hover:bg-card-warm'
            "
            @click="selectPatient(p.phone)"
          >
            <div class="flex items-center justify-between gap-2">
              <span class="text-sm font-bold text-ink-main">{{ p.name }}</span>
              <span class="tabular-nums text-[11px] text-ink-subtle">{{ p.gender }} · {{ p.age }}岁</span>
            </div>
            <div class="tabular-nums mt-0.5 text-[11px] text-ink-muted">{{ p.phone }}</div>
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

    <!-- Center Native Clinical Reader (Zero-reflow width) -->
    <main class="stable-scroll min-w-0 flex-1 overflow-y-auto p-4 sm:p-6">
      <div v-if="!overview?.patient && !initialBooting" class="flex h-full items-center justify-center text-sm text-ink-muted">
        请从左侧队列选择一位患者开始阅片。
      </div>

      <div v-else-if="overview?.patient" class="mx-auto max-w-5xl space-y-5 pb-6">
        <!-- Mobile / Tablet Compact Queue Switcher -->
        <div class="flex gap-1.5 overflow-x-auto pb-1 lg:hidden">
          <button
            v-for="p in filteredPatients"
            :key="p.phone"
            type="button"
            class="m3-pressable shrink-0 rounded-full border px-3 py-1.5 text-xs font-semibold"
            :class="
              selectedPhone === p.phone
                ? 'border-sage-600 bg-sage-600 text-white'
                : 'border-line-warm bg-card-warm text-ink-main'
            "
            @click="selectPatient(p.phone)"
          >
            {{ p.name }}{{ p.pending_count > 0 ? ` (${p.pending_count}待阅)` : "" }}
          </button>
        </div>

        <!-- Patient Clinical Banner -->
        <section class="m3-surface rounded-[28px] p-5">
          <div>
            <div class="flex flex-wrap items-center gap-2.5">
              <h2 class="text-lg font-bold text-ink-main">{{ overview.patient.name }}</h2>
              <span class="tabular-nums rounded-full bg-oat-low px-2.5 py-0.5 text-xs font-medium text-ink-muted">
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

          <div class="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-line-subtle pt-3.5">
            <!-- Sliding Eye Toggle -->
            <div class="relative grid grid-cols-2 rounded-full bg-oat-low p-1">
              <span
                aria-hidden="true"
                class="pointer-events-none absolute top-1 bottom-1 left-1 w-[calc(50%-4px)] rounded-full bg-sage-600 shadow-xs transition-transform duration-250 ease-[cubic-bezier(0.2,0,0,1)]"
                :style="{ transform: activeEye === 'right' ? 'translateX(100%)' : 'translateX(0%)' }"
              />
              <button
                v-for="eyeKey in ['left', 'right']"
                :key="eyeKey"
                type="button"
                class="relative z-10 inline-flex min-h-9 items-center justify-center gap-1.5 rounded-full px-4 text-xs font-bold transition-colors"
                :class="activeEye === eyeKey ? 'text-white' : 'text-ink-muted hover:text-ink-main'"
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
                :disabled="analyzing || assistantSending"
                class="m3-pressable inline-flex min-h-10 items-center gap-1.5 rounded-full bg-apricot-500 px-4 text-xs font-bold text-white shadow-xs hover:bg-apricot-700 disabled:opacity-55"
                @click="runAiDiagnosis"
              >
                <Sparkles class="h-3.5 w-3.5" />
                <span>{{ analyzing ? liveScanHint : "AI 辅助分析待阅新片" }}</span>
              </button>

              <button
                v-if="activeReport"
                type="button"
                class="m3-pressable inline-flex min-h-10 items-center gap-1.5 rounded-full border border-line-warm bg-white px-4 text-xs font-semibold text-ink-main hover:bg-oat-low"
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
        </section>

        <!-- Stable-Height Reader Stage (No layout collapse during eye switch) -->
        <div class="relative min-h-[380px]">
          <OpticalLoader
            :visible="loadingReport"
            translucent
            label="正在切换眼底影像与分诊证据..."
            class="rounded-[28px]"
          />

          <div
            v-if="!activeReport"
            class="flex min-h-[380px] items-center justify-center rounded-[28px] border border-line-warm bg-[#181715] px-6 py-16 text-center text-white"
          >
            <p class="text-sm text-stone-300">
              {{ currentEyePending ? "该眼别有待分析新片，请点击上方「AI 辅助分析待阅新片」运行六模型与病灶定位，右侧会诊抽屉将实时流式呈现。" : "该眼别暂无已归档影像报告。" }}
            </p>
          </div>

          <template v-else>
            <FundusComparator
              :original-url="normalizeMediaUrl(activeReport.urls?.original_url)"
              :overlay-url="normalizeMediaUrl(activeReport.urls?.overlay_url)"
              :has-overlay="Boolean(activeReport.has_overlay)"
              :title="`${activeEye === 'left' ? '左眼（OS）' : '右眼（OD）'}眼底阅片器`"
              :subtitle="activeReport.analyzed_utc?.slice(0, 19).replace('T', ' ')"
              :legend="lesionLegend"
            />

            <!-- Structured Clinical Evidence Grid -->
            <div class="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-2">
              <section class="m3-surface space-y-4 rounded-[28px] p-5">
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

              <section class="m3-surface space-y-4 rounded-[28px] p-5">
                <h3 class="text-sm font-bold text-ink-main">糖网专病分期与多病种筛查明细</h3>

                <div class="rounded-2xl bg-oat-low p-4">
                  <div class="mb-2 flex items-center justify-between text-xs">
                    <span class="font-semibold text-ink-muted">糖尿病视网膜病变（DR）分期</span>
                    <span class="tabular-nums font-bold text-ink-main">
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
                      class="m3-pressable tabular-nums rounded-full border px-3 py-1 text-xs font-medium transition-colors"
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

            <!-- Extended Ophthalmic & Quantitative Panel -->
            <div v-if="activeReport.extended_findings" class="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-2">
              <!-- Left: Optic Disc Quantitative & Lesion Burden -->
              <section class="m3-surface space-y-4 rounded-[28px] p-5">
                <div class="flex items-center justify-between gap-2">
                  <h3 class="flex items-center gap-1.5 text-sm font-bold text-ink-main">
                    <Gauge class="h-4 w-4 text-sage-700" />
                    <span>视盘解剖定量与四类病灶负荷</span>
                  </h3>
                  <span
                    v-if="activeReport.extended_findings.optic_disc?.asymmetry_note"
                    class="rounded-full px-2.5 py-0.5 text-[11px] font-semibold"
                    :class="
                      activeReport.extended_findings.optic_disc.asymmetry_alert
                        ? 'bg-[#FDECEB] text-[#9E2A2B]'
                        : 'bg-sage-tint text-sage-800'
                    "
                  >
                    双眼 ΔvCDR {{ activeReport.extended_findings.optic_disc.inter_eye_vcdr_diff?.toFixed(2) }}
                  </span>
                </div>

                <div v-if="activeReport.extended_findings.optic_disc" class="space-y-3">
                  <div class="grid grid-cols-3 gap-2.5 text-center text-xs">
                    <div class="rounded-2xl bg-oat-low p-3">
                      <div class="text-[11px] text-ink-subtle">垂直杯盘比 vCDR</div>
                      <div class="tabular-nums mt-1 text-base font-bold text-ink-main">
                        {{ activeReport.extended_findings.optic_disc.vcdr.toFixed(2) }}
                      </div>
                    </div>
                    <div class="rounded-2xl bg-oat-low p-3">
                      <div class="text-[11px] text-ink-subtle">水平杯盘比 hCDR</div>
                      <div class="tabular-nums mt-1 text-base font-bold text-ink-main">
                        {{ activeReport.extended_findings.optic_disc.hcdr.toFixed(2) }}
                      </div>
                    </div>
                    <div class="rounded-2xl bg-oat-low p-3">
                      <div class="text-[11px] text-ink-subtle">面积杯盘比 aCDR</div>
                      <div class="tabular-nums mt-1 text-base font-bold text-ink-main">
                        {{ activeReport.extended_findings.optic_disc.acdr.toFixed(2) }}
                      </div>
                    </div>
                  </div>

                  <!-- vCDR Visual Scale -->
                  <div class="rounded-2xl bg-oat-low/70 p-3 text-xs">
                    <div class="mb-1.5 flex items-center justify-between text-[11px]">
                      <span class="font-semibold text-ink-main">{{ activeReport.extended_findings.optic_disc.label }}</span>
                      <span class="tabular-nums text-ink-subtle">阈值参考 0.50 / 0.65</span>
                    </div>
                    <div class="relative h-2 overflow-hidden rounded-full bg-gradient-to-r from-sage-500 via-apricot-500 to-[#B9382C]">
                      <span
                        class="absolute top-0 bottom-0 w-1 -translate-x-1/2 rounded-full bg-white ring-2 ring-ink-main"
                        :style="{ left: `${Math.min(98, Math.max(2, activeReport.extended_findings.optic_disc.vcdr * 100))}%` }"
                      />
                    </div>
                    <p class="mt-2 leading-relaxed text-[11px] text-ink-muted">
                      {{ activeReport.extended_findings.optic_disc.clinical_hint }}
                    </p>
                    <p v-if="activeReport.extended_findings.optic_disc.asymmetry_note" class="mt-1 text-[11px] font-medium text-sage-800">
                      {{ activeReport.extended_findings.optic_disc.asymmetry_note }}
                    </p>
                  </div>
                </div>
                <p v-else class="rounded-2xl bg-oat-low p-3 text-xs text-ink-muted">
                  当前记录未含完整的视盘/视杯分割掩码，暂无法计算几何杯盘比。
                </p>

                <!-- Lesion Burden Grid -->
                <div v-if="activeReport.extended_findings.lesion_burden?.available" class="border-t border-line-subtle pt-3 text-xs">
                  <div class="mb-2 flex items-center justify-between">
                    <span class="font-semibold text-ink-muted">糖网四类病灶定量负荷</span>
                    <span class="tabular-nums font-bold text-ink-main">
                      总面积 {{ activeReport.extended_findings.lesion_burden.total_permille }}‰
                    </span>
                  </div>
                  <div class="grid grid-cols-2 gap-2">
                    <div
                      v-for="item in activeReport.extended_findings.lesion_burden.items"
                      :key="item.code"
                      class="flex items-center justify-between rounded-xl border border-line-subtle bg-white px-3 py-2"
                    >
                      <span class="font-semibold text-ink-main">{{ item.name }}</span>
                      <span class="tabular-nums text-[11px]" :class="item.present ? 'font-bold text-apricot-700' : 'text-ink-subtle'">
                        {{ item.present ? `${item.quadrants}/4象限 · ${item.area_permille}‰` : "未见" }}
                      </span>
                    </div>
                  </div>
                  <p
                    v-if="activeReport.extended_findings.lesion_burden.four_two_one_hint"
                    class="mt-2 rounded-xl bg-apricot-tint px-3 py-2 text-[11px] font-semibold text-apricot-700"
                  >
                    {{ activeReport.extended_findings.lesion_burden.four_two_one_hint }}
                  </p>
                </div>
              </section>

              <!-- Right: Extended Ophthalmic & Systemic Windows -->
              <section class="m3-surface space-y-3.5 rounded-[28px] p-5 text-xs">
                <h3 class="flex items-center gap-1.5 text-sm font-bold text-ink-main">
                  <Activity class="h-4 w-4 text-apricot-700" />
                  <span>大眼科与全身慢病筛查窗口</span>
                </h3>

                <div class="rounded-2xl border border-line-subtle bg-white p-3.5">
                  <div class="flex items-center justify-between">
                    <span class="font-bold text-ink-main">屈光介质与白内障排查</span>
                    <span
                      class="rounded-full px-2.5 py-0.5 text-[11px] font-semibold"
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
                  <p class="mt-1.5 leading-relaxed text-ink-muted">
                    {{ activeReport.extended_findings.media_clarity?.clinical_hint }}
                  </p>
                </div>

                <div class="rounded-2xl border border-line-subtle bg-white p-3.5">
                  <div class="flex items-center justify-between">
                    <span class="font-bold text-ink-main">全身慢病微血管窗口</span>
                    <span
                      class="rounded-full px-2.5 py-0.5 text-[11px] font-semibold"
                      :class="
                        activeReport.extended_findings.systemic_vascular?.level === 'high'
                          ? 'bg-[#FDECEB] text-[#9E2A2B]'
                          : activeReport.extended_findings.systemic_vascular?.level === 'moderate'
                            ? 'bg-apricot-tint text-apricot-700'
                            : 'bg-sage-tint text-sage-800'
                      "
                    >
                      {{ activeReport.extended_findings.systemic_vascular?.label }}
                    </span>
                  </div>
                  <p class="mt-1.5 leading-relaxed text-ink-muted">
                    {{ activeReport.extended_findings.systemic_vascular?.clinical_hint }}
                  </p>
                </div>

                <div class="rounded-2xl border border-line-subtle bg-white p-3.5">
                  <div class="flex items-center justify-between">
                    <span class="font-bold text-ink-main">近视眼底与黄斑功能关注</span>
                    <span class="rounded-full bg-oat-low px-2.5 py-0.5 text-[11px] font-semibold text-ink-main">
                      {{ activeReport.extended_findings.macula_myopia?.label }}
                    </span>
                  </div>
                  <p class="mt-1.5 leading-relaxed text-ink-muted">
                    {{ activeReport.extended_findings.macula_myopia?.clinical_hint }}
                  </p>
                </div>
              </section>
            </div>
          </template>
        </div>
      </div>
    </main>

    <!-- Zero-Reflow Floating AI Clinical Assistant Drawer -->
    <Transition name="drawer-slide">
      <aside
        v-if="appState.doctorAssistantOpen"
        aria-label="AI 临床会诊助手"
        class="absolute top-0 right-0 bottom-0 z-20 flex w-full max-w-[410px] flex-col border-l border-line-warm bg-card-warm/98 shadow-2xl backdrop-blur-md"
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
            class="m3-pressable rounded-full p-1.5 text-ink-muted hover:bg-oat-low"
            aria-label="收起会诊助手"
            @click="appState.doctorAssistantOpen = false"
          >
            <PanelRightClose class="h-4 w-4" />
          </button>
        </div>

        <div ref="assistantScrollRef" aria-live="polite" class="stable-scroll flex-1 space-y-3 overflow-y-auto bg-cream-canvas/55 p-4">
          <div
            v-for="m in assistantMessages"
            :key="m.id"
            class="msg-animate-in flex flex-col"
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
              <ThinkingCapsule
                v-if="m.streaming && !m.text"
                :streaming="true"
                :has-text="false"
                :live-step="m.liveStep"
                :live-steps="m.liveSteps"
                compact
              />
              <template v-else>
                <div v-if="m.clinical_level" class="mb-2">
                  <LevelBadge :level="m.clinical_level" />
                </div>
                <div
                  class="md-prose text-xs leading-relaxed text-ink-main"
                  :class="m.streaming ? 'streaming-caret' : ''"
                  v-html="renderSafeMarkdown(m.text)"
                />
                <RichMediaCards
                  v-if="!m.streaming && m.media_cards?.length"
                  :cards="m.media_cards"
                  compact
                />
                <ThinkingCapsule
                  :streaming="m.streaming"
                  :has-text="Boolean(m.text)"
                  :live-step="m.liveStep"
                  :live-steps="m.liveSteps"
                  :agent-trace="m.agent_trace"
                  :citations="m.citations"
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
          placeholder="输入会诊问题（Enter 发送）..."
          compact
          @submit="submitAssistantInput"
          @pick-prompt="(p) => sendAssistant(p.query, p.action)"
        />
      </aside>
    </Transition>
  </div>
</template>
