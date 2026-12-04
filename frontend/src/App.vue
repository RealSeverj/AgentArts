<script setup>
import { computed, onMounted, reactive, ref } from "vue";
import { getPatientOverview, getPortalConfig, listPatients, sendPortalChat } from "./api/portal";
import { normalizeLocalReportUrl } from "./utils/safeMarkdown";
import TopAppBar from "./components/TopAppBar.vue";
import PatientSidebar from "./components/PatientSidebar.vue";
import ChatWorkspace from "./components/ChatWorkspace.vue";
import ImagingRoomView from "./components/ImagingRoomView.vue";
import ReportPreviewDrawer from "./components/ReportPreviewDrawer.vue";

function makeSessionId() {
  const bytes = new Uint8Array(12);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

const activeView = ref("patient");
const backend = ref("local");
const cloudAvailable = ref(false);
const engineReady = ref(false);

const patients = ref([]);
const phone = ref("13800138001");
const eye = ref("auto");
const overview = ref(null);
const sending = ref(false);

const preview = reactive({
  open: false,
  url: "",
  title: "",
});

const sessionIds = {
  patient_cloud: makeSessionId(),
  patient_local: makeSessionId(),
  doctor_cloud: makeSessionId(),
  doctor_local: makeSessionId(),
};

const conversations = reactive({
  patient: [
    {
      id: "welcome-patient",
      who: "agent",
      text: "您好！我是您的个人眼健康管家。关联手机号后，我可以帮您看院内新拍的眼底检查、对比历次变化，也可以随时聊眼部症状或科普护眼问题。",
    },
  ],
  doctor: [
    {
      id: "welcome-doctor",
      who: "agent",
      text: "医生您好，请在左侧选择或检索需要会诊的患者手机号，系统将自动调取院内拍片室同步影像并联动多智能体辅助复核。",
    },
  ],
});

const currentRole = computed(() => (activeView.value === "doctor" ? "doctor" : "patient"));
const currentMessages = computed(() => conversations[currentRole.value]);

async function refreshOverview(targetPhone = phone.value) {
  const clean = (targetPhone || "").trim();
  if (!clean) return;
  const data = await getPatientOverview(clean);
  if (data) overview.value = data;
}

async function sendMessage(presetOrPayload) {
  if (sending.value) return;
  const q = (presetOrPayload.query || "").trim();
  if (!q) return;

  const role = currentRole.value;
  const activeBackend = backend.value;
  const action = presetOrPayload.action || "auto";
  const eyeChoice = presetOrPayload.eye || eye.value;

  conversations[role].push({
    id: `u-${Date.now()}-${Math.random()}`,
    who: "user",
    text: q,
  });

  sending.value = true;
  try {
    const { data } = await sendPortalChat({
      role,
      backend: activeBackend,
      session_id: sessionIds[`${role}_${activeBackend}`],
      phone: phone.value.trim() || null,
      action,
      eye: eyeChoice,
      query: q,
    });

    if (!data) {
      conversations[role].push({
        id: `a-${Date.now()}`,
        who: "agent",
        text: "暂时没有收到有效回复，请稍后重试或切换本地离线兜底模式。",
      });
      return;
    }

    const rawUrl = role === "doctor" ? data.doctor_report_url : data.patient_report_url;
    conversations[role].push({
      id: `a-${Date.now()}-${Math.random()}`,
      who: "agent",
      text: data.reply || data.message || "已完成处理。",
      clinical_level: data.clinical_level || data.clinical_decision?.level || null,
      reportUrl: normalizeLocalReportUrl(rawUrl),
      agent_trace: data.agent_trace || [],
      citations: data.citations || [],
      urgent_detected: Boolean(data.urgent_detected),
      llm_status: data.llm_status || "not_needed",
    });

    if (data.overview) {
      overview.value = data.overview;
    } else if (data.patient || data.images) {
      overview.value = { patient: data.patient, images: data.images, reports: data.reports };
    }
  } catch {
    conversations[role].push({
      id: `a-${Date.now()}`,
      who: "agent",
      text: "请求发送失败，请确认本地后端服务正在运行。",
    });
  } finally {
    sending.value = false;
  }
}

function bindCurrent() {
  const clean = phone.value.trim();
  if (!clean) return;
  refreshOverview(clean);
  sendMessage({
    action: "bind",
    eye: eye.value,
    query: currentRole.value === "doctor" ? `会诊患者 ${clean}` : `你好，我的手机号是 ${clean}`,
  });
}

function selectSeed(targetPhone) {
  phone.value = targetPhone;
  bindCurrent();
}

function switchView(view) {
  activeView.value = view;
  if (view !== "imaging") {
    refreshOverview(phone.value);
  }
}

function goFromImaging({ view, phone: targetPhone }) {
  if (targetPhone) phone.value = targetPhone;
  activeView.value = view;
  refreshOverview(phone.value);
}

function openReport({ url, title }) {
  const safe = normalizeLocalReportUrl(url);
  if (!safe) return;
  preview.url = safe;
  preview.title = title || "眼健康检查报告";
  preview.open = true;
}

onMounted(async () => {
  try {
    const [cfg, list] = await Promise.all([getPortalConfig(), listPatients()]);
    if (cfg) {
      cloudAvailable.value = Boolean(cfg.cloud_available);
      engineReady.value = Boolean(cfg.ready);
      backend.value = cfg.default_backend === "cloud" && cfg.cloud_available ? "cloud" : "local";
    }
    patients.value = list || [];
  } catch {
    // Keep safe defaults
  }
  await refreshOverview(phone.value);
});
</script>

<template>
  <div class="min-h-screen bg-cream-canvas text-ink-main">
    <TopAppBar
      :active-view="activeView"
      :backend="backend"
      :cloud-available="cloudAvailable"
      :engine-ready="engineReady"
      @update:active-view="switchView"
      @update:backend="backend = $event"
    />

    <ImagingRoomView
      v-if="activeView === 'imaging'"
      @open-report="openReport"
      @go-portal="goFromImaging"
    />

    <main
      v-else
      class="mx-auto grid max-w-[1400px] grid-cols-1 gap-5 px-4 py-5 sm:px-6 lg:grid-cols-[370px_1fr]"
    >
      <PatientSidebar
        :role="currentRole"
        :patients="patients"
        :phone="phone"
        :eye="eye"
        :overview="overview"
        :busy="sending"
        @update:phone="phone = $event"
        @update:eye="eye = $event"
        @bind="bindCurrent"
        @select-seed="selectSeed"
        @open-report="openReport"
      />

      <ChatWorkspace
        :role="currentRole"
        :backend="backend"
        :messages="currentMessages"
        :sending="sending"
        @send="sendMessage"
        @open-report="openReport"
      />
    </main>

    <ReportPreviewDrawer
      :open="preview.open"
      :url="preview.url"
      :title="preview.title"
      @close="preview.open = false"
    />
  </div>
</template>
