<script setup>
import { computed } from "vue";
import { useRoute, useRouter } from "vue-router";
import {
  Eye,
  Home,
  HeartHandshake,
  Stethoscope,
  Camera,
  BookOpen,
  PanelRightOpen,
  PanelRightClose,
  ArrowRight,
  LogOut,
} from "lucide-vue-next";
import { appState, setPatientPhone } from "../composables/useAppState";
import SystemStatusPopover from "./ui/SystemStatusPopover.vue";

const route = useRoute();
const router = useRouter();

const navItems = [
  { name: "landing", path: "/", label: "总入口", icon: Home, subtitle: "眼底筛查与全流程随访系统" },
  { name: "patient", path: "/patient", label: "患者空间", icon: HeartHandshake, subtitle: "个人眼健康随访空间" },
  { name: "doctor", path: "/doctor", label: "医生工作站", icon: Stethoscope, subtitle: "眼科临床辅助阅片工作站" },
  { name: "imaging", path: "/imaging", label: "拍片室", icon: Camera, subtitle: "医院眼科拍片室 · 双目取景采集端" },
  { name: "knowledge", path: "/knowledge", label: "眼科知识库", icon: BookOpen, subtitle: "Agent 共管医患双视角科普智库" },
];

const activeIndex = computed(() => {
  const idx = navItems.findIndex((it) => it.name === route.name);
  return idx >= 0 ? idx : 0;
});

const currentSubtitle = computed(() => navItems[activeIndex.value]?.subtitle || "眼底筛查与全流程随访系统");

function navigateTo(item) {
  if (item.path === route.path) return;
  const targetPhone = (appState.activePatientPhone || appState.patientPhone || "").trim();
  const target =
    (item.name === "doctor" || item.name === "imaging") && targetPhone
      ? { path: item.path, query: { phone: targetPhone } }
      : { path: item.path };
  router.push(target);
}

function goDoctorWithPatient() {
  const targetPhone = (appState.activePatientPhone || appState.patientPhone || "").trim();
  router.push(targetPhone ? { path: "/doctor", query: { phone: targetPhone } } : { path: "/doctor" });
}

function logoutPatient() {
  setPatientPhone("");
  router.push("/");
}
</script>

<template>
  <header class="z-30 h-14 shrink-0 border-b border-line-warm bg-card-warm/95 backdrop-blur-md">
    <div class="mx-auto flex h-full max-w-[1440px] items-center justify-between gap-3 px-4 sm:px-6">
      <!-- Brand Identity -->
      <button
        type="button"
        class="m3-pressable group flex shrink-0 items-center gap-2.5 rounded-2xl pr-2 text-left"
        @click="navigateTo(navItems[0])"
      >
        <div class="flex h-9 w-9 items-center justify-center rounded-2xl bg-sage-soft text-sage-700 shadow-2xs transition-colors group-hover:bg-sage-600 group-hover:text-white">
          <Eye class="h-5 w-5" />
        </div>
        <div class="hidden lg:block">
          <span class="block text-sm font-bold tracking-tight text-ink-main">视健康</span>
          <span class="block text-[11px] leading-tight text-ink-muted">{{ currentSubtitle }}</span>
        </div>
      </button>

      <!-- Sliding Pill Workspace Switcher -->
      <nav
        aria-label="多端工作台切换"
        class="relative grid shrink-0 grid-cols-5 rounded-full border border-line-warm bg-oat-low p-1"
      >
        <span
          aria-hidden="true"
          class="pointer-events-none absolute top-1 bottom-1 left-1 w-[calc((100%-8px)/5)] rounded-full bg-sage-600 shadow-xs transition-transform duration-300 ease-[cubic-bezier(0.2,0,0,1)]"
          :style="{ transform: `translateX(${activeIndex * 100}%)` }"
        />
        <button
          v-for="(item, idx) in navItems"
          :key="item.name"
          type="button"
          class="relative z-10 inline-flex min-h-8 items-center justify-center gap-1.5 rounded-full px-2.5 text-xs font-semibold transition-colors duration-200 sm:px-3.5"
          :class="activeIndex === idx ? 'text-white' : 'text-ink-muted hover:text-ink-main'"
          @click="navigateTo(item)"
        >
          <component :is="item.icon" class="h-3.5 w-3.5 shrink-0" />
          <span class="hidden sm:inline">{{ item.label }}</span>
        </button>
      </nav>

      <!-- Context-aware Actions + System Status -->
      <div class="flex shrink-0 items-center gap-2">
        <button
          v-if="route.name === 'doctor'"
          type="button"
          class="m3-pressable inline-flex min-h-9 items-center gap-1.5 rounded-full px-3.5 text-xs font-bold transition-all"
          :class="
            appState.doctorAssistantOpen
              ? 'bg-sage-600 text-white shadow-xs'
              : 'border border-[#cde0d3] bg-sage-tint text-sage-800 hover:bg-sage-soft'
          "
          @click="appState.doctorAssistantOpen = !appState.doctorAssistantOpen"
        >
          <PanelRightClose v-if="appState.doctorAssistantOpen" class="h-4 w-4" />
          <PanelRightOpen v-else class="h-4 w-4" />
          <span class="hidden md:inline">AI 临床会诊助手</span>
        </button>

        <button
          v-else-if="route.name === 'imaging'"
          type="button"
          class="m3-pressable hidden min-h-9 items-center gap-1.5 rounded-full bg-sage-soft px-3.5 text-xs font-bold text-sage-800 hover:bg-sage-600 hover:text-white md:inline-flex"
          @click="goDoctorWithPatient"
        >
          <Stethoscope class="h-3.5 w-3.5" />
          <span>去医生端阅片</span>
          <ArrowRight class="h-3.5 w-3.5" />
        </button>

        <button
          v-else-if="route.name === 'patient' && appState.patientPhone"
          type="button"
          class="m3-pressable hidden min-h-9 items-center gap-1 rounded-full border border-line-warm bg-white px-3 text-xs font-semibold text-ink-muted hover:bg-oat-low md:inline-flex"
          @click="logoutPatient"
        >
          <LogOut class="h-3.5 w-3.5" />
          <span>切换档案</span>
        </button>

        <SystemStatusPopover />
      </div>
    </div>
  </header>
</template>
