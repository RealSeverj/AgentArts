<script setup>
import { computed, ref, useId } from "vue";
import { useRoute, useRouter } from "vue-router";
import {
  PanelRightOpen,
  PanelRightClose,
  ArrowRight,
  LogOut,
  ChevronDown,
  Check,
  Monitor,
  Sun,
  Moon,
  SlidersHorizontal,
} from "lucide-vue-next";
import { appState, setPatientPhone } from "../composables/useAppState";
import { useTheme } from "../composables/useTheme";
import AppButton from "./ui/AppButton.vue";

const route = useRoute();
const router = useRouter();
const mobileMenuId = useId();
const themePopoverId = useId();
const mobileMenuRef = ref(null);
const themePopoverRef = ref(null);
const themeTriggerRef = ref(null);
const themeOpen = ref(false);
const themeCoords = ref({ top: 56, left: 0 });

const {
  seed,
  seeds,
  setSeed,
  colorScheme,
  systemPrefersDark,
  setColorScheme,
} = useTheme();

const schemeOptions = [
  { id: "system", label: "自动", icon: Monitor },
  { id: "light", label: "浅色", icon: Sun },
  { id: "dark", label: "深色", icon: Moon },
];

const systemHint = computed(() => (systemPrefersDark.value ? "当前深色" : "当前浅色"));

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
  if (mobileMenuRef.value?.matches?.(":popover-open")) {
    mobileMenuRef.value.hidePopover?.();
  }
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

function onThemeBeforeToggle(event) {
  if (event.newState === "open" && themeTriggerRef.value) {
    const rect = themeTriggerRef.value.getBoundingClientRect();
    const panelWidth = 276;
    const left = Math.max(12, Math.min(rect.right - panelWidth, window.innerWidth - panelWidth - 12));
    themeCoords.value = { top: rect.bottom + 8, left };
  }
}

function onThemeToggle(event) {
  themeOpen.value = event.newState === "open";
}
</script>

<template>
  <header class="no-print z-30 h-[60px] shrink-0 border-b border-line-subtle bg-surface-pure">
    <div class="mx-auto flex h-full max-w-[1440px] items-center justify-between gap-4 px-5 sm:px-8">
      <!-- Left: Restrained Wordmark + Clean Inline Navigation -->
      <div class="flex h-full items-center gap-6 sm:gap-8">
        <button
          type="button"
          class="inline-flex items-baseline gap-[3px] rounded-chip py-1 text-[1.0625rem] leading-none tracking-[0.05em] text-ink-main transition-opacity hover:opacity-75"
          aria-label="视健康，返回总入口"
          @click="navigateTo(navItems[0])"
        >
          <span class="font-semibold">视</span><span class="font-normal text-ink-subtle">健康</span>
          <span class="inline-block h-[5px] w-[5px] rounded-full bg-sage-600" aria-hidden="true" />
        </button>

        <!-- Desktop / Tablet Primary Navigation -->
        <nav aria-label="主导航" class="hidden items-center gap-1 sm:flex">
          <button
            v-for="item in navItems"
            :key="item.name"
            type="button"
            :aria-current="currentItem.name === item.name ? 'page' : undefined"
            class="inline-flex h-8 items-center rounded-block px-3 text-label whitespace-nowrap transition-colors"
            :class="
              currentItem.name === item.name
                ? 'bg-sage-soft font-semibold text-sage-800'
                : 'font-medium text-ink-muted hover:bg-oat-low hover:text-ink-main'
            "
            @click="navigateTo(item)"
          >
            {{ item.label }}
          </button>
        </nav>

        <!-- Mobile Native Popover Route Selector (<640px) -->
        <div class="sm:hidden">
          <button
            type="button"
            class="inline-flex h-8.5 items-center gap-1.5 rounded-block bg-oat-low px-3 text-label font-medium text-ink-main hover:bg-oat-surface"
            :popovertarget="mobileMenuId"
            popovertargetaction="toggle"
            :aria-controls="mobileMenuId"
            aria-label="切换页面"
          >
            <span>{{ currentItem.label }}</span>
            <ChevronDown class="h-3.5 w-3.5 text-ink-muted" aria-hidden="true" />
          </button>

          <nav
            :id="mobileMenuId"
            ref="mobileMenuRef"
            popover="auto"
            aria-label="移动端主导航"
            class="top-layer-popover fixed top-[64px] left-5 m-0 w-44 rounded-card border border-line-subtle bg-surface-pure p-1.5 shadow-elevated"
          >
            <button
              v-for="item in navItems"
              :key="item.name"
              type="button"
              :aria-current="currentItem.name === item.name ? 'page' : undefined"
              class="flex w-full items-center justify-between rounded-chip px-3 py-2 text-label transition-colors"
              :class="
                currentItem.name === item.name
                  ? 'bg-sage-soft font-semibold text-sage-800'
                  : 'font-medium text-ink-main hover:bg-oat-low'
              "
              @click="navigateTo(item)"
            >
              <span>{{ item.label }}</span>
              <Check v-if="currentItem.name === item.name" class="h-3.5 w-3.5 text-sage-800" />
            </button>
          </nav>
        </div>
      </div>

      <!-- Right: Page-Specific Essential Action + Unified Appearance Trigger -->
      <div class="flex shrink-0 items-center gap-2">
        <AppButton
          v-if="route.name === 'doctor'"
          :variant="appState.doctorAssistantOpen ? 'primary' : 'secondary'"
          size="sm"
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
          size="sm"
          class="hidden sm:inline-flex"
          @click="goDoctorWithPatient"
        >
          <span>去医生工作站</span>
          <ArrowRight class="h-3.5 w-3.5" />
        </AppButton>

        <AppButton
          v-else-if="route.name === 'patient' && appState.patientPhone"
          variant="ghost"
          size="sm"
          @click="logoutPatient"
        >
          <LogOut class="h-3.5 w-3.5" />
          <span class="hidden sm:inline">切换档案</span>
        </AppButton>

        <!-- Appearance & 4-Seed Switcher Popover -->
        <button
          ref="themeTriggerRef"
          type="button"
          class="inline-flex h-8.5 items-center gap-2 rounded-block px-2.5 transition-colors"
          :class="
            themeOpen
              ? 'bg-ink-main text-surface-pure'
              : 'bg-oat-low text-ink-muted hover:bg-oat-surface hover:text-ink-main'
          "
          :popovertarget="themePopoverId"
          popovertargetaction="toggle"
          :aria-expanded="themeOpen"
          :aria-controls="themePopoverId"
          aria-label="外观与主题配色"
          title="外观与主题配色"
        >
          <span
            class="h-2 w-2 rounded-full"
            style="background-color: var(--accent); box-shadow: 0 0 0 1px color-mix(in oklab, currentColor 24%, transparent)"
            aria-hidden="true"
          />
          <SlidersHorizontal class="h-3.5 w-3.5" />
        </button>

        <div
          :id="themePopoverId"
          ref="themePopoverRef"
          popover="auto"
          class="top-layer-popover fixed m-0 w-[276px] rounded-card border border-line-subtle bg-surface-pure p-3.5 text-ink-main shadow-elevated"
          :style="{ top: `${themeCoords.top}px`, left: `${themeCoords.left}px` }"
          @beforetoggle="onThemeBeforeToggle"
          @toggle="onThemeToggle"
        >
          <div class="flex flex-col gap-3">
            <div class="flex flex-col gap-2">
              <div class="flex items-center justify-between px-0.5">
                <span class="text-caption font-semibold text-ink-subtle">外观模式</span>
                <span v-if="colorScheme === 'system'" class="text-[11px] text-ink-subtle">{{ systemHint }}</span>
              </div>
              <div class="grid grid-cols-3 gap-0.5 rounded-block bg-oat-low p-[3px]" role="radiogroup" aria-label="外观模式">
                <button
                  v-for="opt in schemeOptions"
                  :key="opt.id"
                  type="button"
                  role="radio"
                  :aria-checked="colorScheme === opt.id"
                  class="inline-flex h-[30px] items-center justify-center gap-1 rounded-chip text-caption transition-colors"
                  :class="
                    colorScheme === opt.id
                      ? 'bg-surface-thumb font-semibold text-ink-main shadow-[var(--shadow-thumb)]'
                      : 'font-medium text-ink-muted hover:text-ink-main'
                  "
                  @click="setColorScheme(opt.id, $event)"
                >
                  <component :is="opt.icon" class="h-3.5 w-3.5" aria-hidden="true" />
                  <span>{{ opt.label }}</span>
                </button>
              </div>
            </div>

            <div class="h-px bg-line-subtle" />

            <div class="flex flex-col gap-2">
              <span class="px-0.5 text-caption font-semibold text-ink-subtle">主题配色</span>
              <div class="grid grid-cols-2 gap-1.5" role="radiogroup" aria-label="主题配色">
                <button
                  v-for="item in seeds"
                  :key="item.id"
                  type="button"
                  role="radio"
                  :aria-checked="seed === item.id"
                  class="inline-flex items-center gap-2 rounded-block border-[1.5px] px-2.5 py-1.5 text-label font-medium transition-colors"
                  :class="
                    seed === item.id
                      ? 'border-sage-400 bg-sage-soft text-sage-800'
                      : 'border-transparent bg-oat-low text-ink-main hover:bg-oat-surface'
                  "
                  @click="setSeed(item.id, $event)"
                >
                  <span
                    class="inline-grid h-4 w-4 shrink-0 place-items-center rounded-full"
                    :style="{ backgroundColor: item.swatch, color: 'var(--swatch-check-ink)' }"
                    aria-hidden="true"
                  >
                    <Check v-if="seed === item.id" class="h-2.5 w-2.5 stroke-[2.6]" />
                  </span>
                  <span>{{ item.label }}</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </header>
</template>
