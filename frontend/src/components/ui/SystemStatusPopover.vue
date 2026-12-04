<script setup>
import { onBeforeUnmount, onMounted, ref } from "vue";
import { Cloud, Cpu, ShieldCheck, Activity } from "lucide-vue-next";
import { appState } from "../../composables/useAppState";

const open = ref(false);
const rootRef = ref(null);

function handleOutside(e) {
  if (rootRef.value && !rootRef.value.contains(e.target)) {
    open.value = false;
  }
}

onMounted(() => document.addEventListener("pointerdown", handleOutside));
onBeforeUnmount(() => document.removeEventListener("pointerdown", handleOutside));
</script>

<template>
  <div ref="rootRef" class="relative">
    <button
      type="button"
      class="inline-flex min-h-9 items-center gap-2 rounded-full border border-line-warm bg-card-warm px-3 py-1 text-xs font-medium text-ink-muted transition-colors hover:bg-oat-low hover:text-ink-main"
      :aria-expanded="open"
      aria-label="查看智能体连接与系统状态"
      @click="open = !open"
    >
      <span
        class="h-2 w-2 rounded-full"
        :class="appState.backend === 'cloud' && appState.cloudAvailable ? 'bg-sage-600' : 'bg-apricot-500'"
        aria-hidden="true"
      />
      <span class="hidden sm:inline">
        {{ appState.backend === "cloud" && appState.cloudAvailable ? "智能协同在线" : "本地离线模式" }}
      </span>
    </button>

    <Transition name="menu-pop">
      <div
        v-if="open"
        class="absolute right-0 z-50 mt-2 w-72 rounded-3xl border border-line-warm bg-card-warm p-4 text-xs shadow-xl"
      >
        <div class="mb-3 flex items-center justify-between border-b border-line-subtle pb-2.5">
          <span class="font-bold text-ink-main">系统运行与协同设置</span>
          <span class="inline-flex items-center gap-1 rounded-full bg-sage-tint px-2 py-0.5 text-[11px] font-semibold text-sage-700">
            <ShieldCheck class="h-3 w-3" />
            脱敏传输
          </span>
        </div>

        <div class="space-y-2.5">
          <div class="flex items-center justify-between rounded-2xl bg-oat-low px-3 py-2">
            <span class="flex items-center gap-1.5 text-ink-muted">
              <Activity class="h-3.5 w-3.5 text-sage-600" />
              本地视觉引擎
            </span>
            <span class="font-semibold" :class="appState.engineReady ? 'text-sage-700' : 'text-apricot-700'">
              {{ appState.engineReady ? "六模型就绪" : "档案浏览模式" }}
            </span>
          </div>

          <div>
            <p class="mb-1.5 font-semibold text-ink-muted">智能体对话大脑</p>
            <div class="grid grid-cols-2 gap-1.5 rounded-2xl bg-oat-low p-1">
              <button
                type="button"
                :disabled="!appState.cloudAvailable"
                class="flex items-center justify-center gap-1 rounded-xl py-1.5 font-semibold transition-all disabled:cursor-not-allowed disabled:opacity-45"
                :class="
                  appState.backend === 'cloud'
                    ? 'bg-sage-600 text-white shadow-xs'
                    : 'text-ink-muted hover:text-ink-main'
                "
                @click="appState.backend = 'cloud'"
              >
                <Cloud class="h-3.5 w-3.5" />
                <span>云端协同</span>
              </button>
              <button
                type="button"
                class="flex items-center justify-center gap-1 rounded-xl py-1.5 font-semibold transition-all"
                :class="
                  appState.backend === 'local'
                    ? 'bg-sage-600 text-white shadow-xs'
                    : 'text-ink-muted hover:text-ink-main'
                "
                @click="appState.backend = 'local'"
              >
                <Cpu class="h-3.5 w-3.5" />
                <span>本地兜底</span>
              </button>
            </div>
            <p class="mt-2 leading-relaxed text-[11px] text-ink-subtle">
              云端模式由华为云 AgentArts 多智能体协同处理，患者姓名与手机号仅保留在本机。
            </p>
          </div>
        </div>
      </div>
    </Transition>
  </div>
</template>
