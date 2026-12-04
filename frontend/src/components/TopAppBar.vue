<script setup>
import { Eye, HeartHandshake, Stethoscope, Camera, Cloud, Cpu } from "lucide-vue-next";

defineProps({
  activeView: {
    type: String,
    required: true,
  },
  backend: {
    type: String,
    required: true,
  },
  cloudAvailable: {
    type: Boolean,
    default: false,
  },
  engineReady: {
    type: Boolean,
    default: false,
  },
});

const emit = defineEmits(["update:activeView", "update:backend"]);
</script>

<template>
  <header class="sticky top-0 z-30 border-b border-line-warm bg-cream-canvas/90 backdrop-blur-md">
    <div class="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
      <!-- Brand -->
      <div class="flex items-center gap-3">
        <div
          class="flex h-11 w-11 items-center justify-center rounded-2xl bg-sage-soft text-sage-700 shadow-xs"
          aria-hidden="true"
        >
          <Eye class="h-6 w-6" />
        </div>
        <div>
          <h1 class="text-base font-bold tracking-tight text-ink-main sm:text-lg">
            视健康 · 眼底筛查与随访多智能体系统
          </h1>
          <p class="text-xs text-ink-muted">
            本地六模型视觉引擎与院内 PACS · 华为云 AgentArts 多智能体协同大脑
          </p>
        </div>
      </div>

      <!-- Navigation Segmented Pills -->
      <nav aria-label="主工作区切换" class="flex flex-wrap items-center gap-2">
        <div class="inline-flex rounded-full bg-oat-surface p-1 shadow-inner">
          <button
            type="button"
            class="inline-flex min-h-10 items-center gap-1.5 rounded-full px-4 py-1.5 text-sm font-semibold transition-all"
            :class="
              activeView === 'patient'
                ? 'bg-sage-600 text-white shadow-sm'
                : 'text-ink-muted hover:text-ink-main'
            "
            :aria-pressed="activeView === 'patient'"
            @click="emit('update:activeView', 'patient')"
          >
            <HeartHandshake class="h-4 w-4" />
            <span>患者管家</span>
          </button>

          <button
            type="button"
            class="inline-flex min-h-10 items-center gap-1.5 rounded-full px-4 py-1.5 text-sm font-semibold transition-all"
            :class="
              activeView === 'doctor'
                ? 'bg-sage-600 text-white shadow-sm'
                : 'text-ink-muted hover:text-ink-main'
            "
            :aria-pressed="activeView === 'doctor'"
            @click="emit('update:activeView', 'doctor')"
          >
            <Stethoscope class="h-4 w-4" />
            <span>医生会诊台</span>
          </button>

          <button
            type="button"
            class="inline-flex min-h-10 items-center gap-1.5 rounded-full px-4 py-1.5 text-sm font-semibold transition-all"
            :class="
              activeView === 'imaging'
                ? 'bg-apricot-soft text-apricot-700 shadow-sm'
                : 'text-ink-muted hover:text-ink-main'
            "
            :aria-pressed="activeView === 'imaging'"
            @click="emit('update:activeView', 'imaging')"
          >
            <Camera class="h-4 w-4" />
            <span>医院拍片室</span>
          </button>
        </div>

        <!-- Backend & Engine Status -->
        <div v-if="activeView !== 'imaging'" class="flex items-center gap-2">
          <label for="backendSelect" class="sr-only">智能体对话引擎</label>
          <div class="inline-flex items-center gap-1.5 rounded-full border border-line-warm bg-card-warm px-3 py-1.5 text-xs font-medium text-ink-main shadow-xs">
            <Cloud v-if="backend === 'cloud'" class="h-3.5 w-3.5 text-sage-600" />
            <Cpu v-else class="h-3.5 w-3.5 text-apricot-700" />
            <select
              id="backendSelect"
              :value="backend"
              class="cursor-pointer bg-transparent pr-1 text-xs font-semibold text-ink-main focus:outline-none"
              @change="emit('update:backend', $event.target.value)"
            >
              <option value="cloud" :disabled="!cloudAvailable">
                {{ cloudAvailable ? "华为云 AgentArts（智能体大脑）" : "华为云 AgentArts（未配置）" }}
              </option>
              <option value="local">本地离线智能体（兜底）</option>
            </select>
          </div>
        </div>

        <span
          class="hidden items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-semibold md:inline-flex"
          :class="
            engineReady
              ? 'bg-sage-tint text-sage-700 border border-sage-soft'
              : 'bg-apricot-tint text-apricot-700 border border-apricot-soft'
          "
        >
          <span
            class="h-2 w-2 rounded-full"
            :class="engineReady ? 'bg-sage-600' : 'bg-apricot-500'"
            aria-hidden="true"
          />
          {{ engineReady ? "六模型引擎在线" : "档案浏览模式" }}
        </span>
      </nav>
    </div>
  </header>
</template>
