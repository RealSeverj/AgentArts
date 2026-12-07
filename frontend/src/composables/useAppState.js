import { reactive } from "vue";
import { getPortalConfig } from "../api/portal";
import { normalizeLocalReportUrl } from "../utils/safeMarkdown";

function makeSessionId() {
  const bytes = new Uint8Array(12);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

export const appState = reactive({
  configLoaded: false,
  engineReady: false,
  cloudAvailable: false,
  llmLabel: "",
  backend: "local",
  patientPhone: localStorage.getItem("retina_patient_phone") || "",
  activePatientPhone: localStorage.getItem("retina_active_phone") || "",
  doctorAssistantOpen: false,
  sessionIds: {
    patient_cloud: makeSessionId(),
    patient_local: makeSessionId(),
    doctor_cloud: makeSessionId(),
    doctor_local: makeSessionId(),
  },
  reportPreview: {
    open: false,
    url: "",
    title: "",
  },
});

export async function initAppConfig() {
  if (appState.configLoaded) return;
  try {
    const cfg = await getPortalConfig();
    if (cfg) {
      appState.engineReady = Boolean(cfg.ready);
      appState.cloudAvailable = Boolean(cfg.cloud_available);
      appState.llmLabel = cfg.llm_label || "";
      appState.backend = cfg.default_backend === "cloud" && cfg.cloud_available ? "cloud" : "local";
    }
  } catch {
    // keep safe defaults
  } finally {
    appState.configLoaded = true;
  }
}

export function setPatientPhone(phone) {
  const clean = (phone || "").trim();
  appState.patientPhone = clean;
  if (clean) {
    localStorage.setItem("retina_patient_phone", clean);
    setActivePatientPhone(clean);
  } else {
    localStorage.removeItem("retina_patient_phone");
  }
}

export function setActivePatientPhone(phone) {
  const clean = (phone || "").trim();
  appState.activePatientPhone = clean;
  if (clean) {
    localStorage.setItem("retina_active_phone", clean);
  } else {
    localStorage.removeItem("retina_active_phone");
  }
}

export function withViewTransition(callback) {
  if (
    typeof document !== "undefined" &&
    typeof document.startViewTransition === "function" &&
    !window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches
  ) {
    return document.startViewTransition(() => callback());
  }
  return callback();
}

export function openReportPreview(url, title = "眼健康检查报告") {
  const safe = normalizeLocalReportUrl(url);
  if (!safe) return;
  appState.reportPreview.url = safe;
  appState.reportPreview.title = title;
  appState.reportPreview.open = true;
}

export function closeReportPreview() {
  appState.reportPreview.open = false;
}
