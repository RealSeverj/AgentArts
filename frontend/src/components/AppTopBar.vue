<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from "vue";
import { useRoute, useRouter } from "vue-router";
import {
  PanelRightOpen,
  PanelRightClose,
  ArrowRight,
  LogOut,
  ChevronDown,
  Check,
} from "lucide-vue-next";
import { appState, setPatientPhone } from "../composables/useAppState";
import AppButton from "./ui/AppButton.vue";

const route = useRoute();
const router = useRouter();
const mobileNavOpen = ref(false);
const mobileNavRef = ref(null);

const navItems = [
  { name: "landing", path: "/", label: "总入口" },
  { name: "patient", path: "/patient", label: "患者空间" },
  { name: "doctor", path: "/doctor", label: "医生工作站" },
  { name: "imaging", path: "/imaging", label: "拍片室" },
  { name: "knowledge", path: "/knowledge", label: "知识库" },
];

const currentItem = computed(
  () => navItems.find((it) => it.name === route.name) || navItems[0]
);

function navigateTo(item) {
  mobileNavOpen.value = false;
  if (!item || item.path === route.path) return;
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

function handleOutside(e) {
  if (mobileNavRef.value && !mobileNavRef.value.contains(e.target)) {
    mobileNavOpen.value = false;
  }
}

onMounted(() => document.addEventListener("pointerdown", handleOutside));
onBeforeUnmount(() => document.removeEventListener("pointerdown", handleOutside));
</script>

<template>
  <header class="no-print z-30 h-16 shrink-0 border-b border-line-warm bg-card-warm">
    <div class="mx-auto flex h-full max-w-[1440px] items-center justify-between gap-4 px-5 sm:px-8">
      <!-- Left: Clean Wordmark + Spacious Primary Tabs -->
      <div class="flex h-full items-center gap-6 sm:gap-10">
        <button
          type="button"
          class="text-title font-semibold tracking-tight text-ink-main transition-opacity hover:opacity-75"
          @click="navigateTo(navItems[0])"
        >
          视健康
        </button>

        <!-- Desktop / Tablet Primary Navigation -->
        <nav aria-label="主导航" class="hidden h-full items-stretch gap-1 sm:flex md:gap-2">
          <button
            v-for="item in navItems"
            :key="item.name"
            type="button"
            :aria-current="currentItem.name === item.name ? 'page' : undefined"
            class="relative inline-flex h-full items-center px-3 text-body whitespace-nowrap transition-colors md:px-4"
            :class="
              currentItem.name === item.name
                ? 'font-semibold text-sage-800 after:absolute after:right-3 after:bottom-0 after:left-3 after:h-[3px] after:rounded-t-full after:bg-sage-700 md:after:right-4 md:after:left-4'
                : 'font-medium text-ink-muted hover:text-ink-main'
            "
            @click="navigateTo(item)"
          >
            {{ item.label }}
          </button>
        </nav>

        <!-- Mobile Compact Route Selector (<640px) -->
        <div ref="mobileNavRef" class="relative sm:hidden">
          <button
            type="button"
            class="inline-flex min-h-9 items-center gap-1.5 rounded-full px-3 py-1 text-body-sm font-medium text-ink-main hover:bg-oat-low"
            :aria-expanded="mobileNavOpen"
            aria-label="切换页面"
            @click="mobileNavOpen = !mobileNavOpen"
          >
            <span>{{ currentItem.label }}</span>
            <ChevronDown
              class="h-4 w-4 text-ink-muted transition-transform duration-200"
              :class="mobileNavOpen ? 'rotate-180' : ''"
            />
          </button>

          <Transition name="menu-pop">
            <nav
              v-if="mobileNavOpen"
              aria-label="移动端主导航"
              class="absolute left-0 z-50 mt-2 w-44 rounded-block border border-line-warm bg-card-warm p-1.5 shadow-elevated"
            >
              <button
                v-for="item in navItems"
                :key="item.name"
                type="button"
                :aria-current="currentItem.name === item.name ? 'page' : undefined"
                class="flex w-full items-center justify-between rounded-chip px-3 py-2.5 text-body-sm transition-colors"
                :class="
                  currentItem.name === item.name
                    ? 'bg-sage-tint font-semibold text-sage-800'
                    : 'font-medium text-ink-main hover:bg-oat-low'
                "
                @click="navigateTo(item)"
              >
                <span>{{ item.label }}</span>
                <Check v-if="currentItem.name === item.name" class="h-4 w-4 text-sage-700" />
              </button>
            </nav>
          </Transition>
        </div>
      </div>

      <!-- Right: Only Essential Page-Specific Action (Empty when none needed) -->
      <div class="flex shrink-0 items-center gap-2">
        <AppButton
          v-if="route.name === 'doctor'"
          :variant="appState.doctorAssistantOpen ? 'primary' : 'secondary'"
          size="md"
          :aria-label="appState.doctorAssistantOpen ? '收起临床会诊助手' : '打开临床会诊助手'"
          @click="appState.doctorAssistantOpen = !appState.doctorAssistantOpen"
        >
          <PanelRightClose v-if="appState.doctorAssistantOpen" class="h-4 w-4" />
          <PanelRightOpen v-else class="h-4 w-4" />
          <span class="hidden md:inline">会诊助手</span>
        </AppButton>

        <AppButton
          v-else-if="route.name === 'imaging'"
          variant="ghost"
          size="md"
          class="hidden sm:inline-flex"
          @click="goDoctorWithPatient"
        >
          <span>去医生工作站</span>
          <ArrowRight class="h-4 w-4" />
        </AppButton>

        <AppButton
          v-else-if="route.name === 'patient' && appState.patientPhone"
          variant="ghost"
          size="md"
          @click="logoutPatient"
        >
          <LogOut class="h-4 w-4" />
          <span class="hidden sm:inline">切换档案</span>
        </AppButton>
      </div>
    </div>
  </header>
</template>
