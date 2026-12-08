<script setup>
import { computed, ref } from "vue";
import { RouterLink } from "vue-router";
import {
  ChevronDown,
  ChevronRight,
  BookOpenCheck,
  Sparkles,
  CheckCircle2,
  CircleDot,
  Circle,
} from "lucide-vue-next";

const props = defineProps({
  streaming: { type: Boolean, default: false },
  hasText: { type: Boolean, default: false },
  liveStep: { type: Object, default: null },
  liveSteps: { type: Array, default: () => [] },
  agentTrace: { type: Array, default: () => [] },
  citations: { type: Array, default: () => [] },
  compact: { type: Boolean, default: false },
  role: { type: String, default: "patient" },
});

const expanded = ref(false);

const stages = computed(() => [
  { key: "A1", short: "导诊守门", prefixes: ["H1", "A1"] },
  { key: "K1", short: props.role === "doctor" ? "指南检索" : "科普问诊库", prefixes: ["K1"] },
  { key: "M1", short: props.role === "doctor" ? "权威文献" : "科普资源", prefixes: ["M1"] },
  { key: "CORE", short: props.role === "doctor" ? "循证分析" : "管家回复", prefixes: ["V1", "B1", "A2", "A3", "A4"] },
  { key: "S1", short: "安全护栏", prefixes: ["S1"] },
]);

const traceSteps = computed(() => {
  if (props.agentTrace?.length) return props.agentTrace;
  return props.liveSteps || [];
});

const seenPrefixes = computed(() => {
  const out = new Set();
  for (const st of traceSteps.value) {
    const label = String(st?.agent || st?.label || "");
    const m = /^([A-Z]\d)/.exec(label.trim());
    if (m) out.add(m[1]);
  }
  return out;
});

const activeStageIndex = computed(() => {
  if (!props.streaming) return stages.value.length;
  const current = String(props.liveStep?.agent || props.liveStep?.label || "");
  const m = /^([A-Z]\d)/.exec(current.trim());
  if (!m) return 0;
  const code = m[1];
  const idx = stages.value.findIndex((s) => s.prefixes.includes(code));
  return idx >= 0 ? idx : 0;
});

const activeStage = computed(() => stages.value[Math.min(activeStageIndex.value, stages.value.length - 1)] || stages.value[0]);

function stageStatus(idx, stage) {
  const matched = stage.prefixes.some((p) => seenPrefixes.value.has(p));
  if (props.streaming) {
    if (idx < activeStageIndex.value || matched) {
      if (idx === activeStageIndex.value) return "active";
      return "done";
    }
    if (idx === activeStageIndex.value) return "active";
    return "pending";
  }
  if (matched) return "done";
  return stage.key === "M1" ? "skipped" : "done";
}

const liveLabel = computed(() => {
  if (props.liveStep?.label) return props.liveStep.label;
  if (props.liveStep?.summary) return props.liveStep.summary;
  return "多智能体协同推理中...";
});
</script>

<template>
  <!-- Phase A: Before text arrives -> Live breathing status capsule + progress nodes -->
  <div
    v-if="streaming && !hasText"
    class="space-y-2 rounded-block border border-sage-200 bg-sage-tint/70 px-3.5 py-2.5 text-caption text-sage-800 transition-all duration-300"
  >
    <div class="flex items-center justify-between gap-2">
      <div class="flex min-w-0 items-center gap-2">
        <span class="relative flex h-2.5 w-2.5 shrink-0">
          <span class="absolute inline-flex h-full w-full animate-ping rounded-full bg-sage-500 opacity-65" />
          <span class="relative inline-flex h-2.5 w-2.5 rounded-full bg-sage-600" />
        </span>
        <Sparkles class="h-3.5 w-3.5 shrink-0 text-sage-700" />
        <span class="truncate font-medium">{{ liveLabel }}</span>
      </div>
      <span
        v-if="compact"
        class="tabular-nums shrink-0 rounded-full bg-surface-pure px-2 py-0.5 text-caption font-semibold text-sage-700 ring-1 ring-sage-200"
      >
        {{ activeStage.short }} · {{ Math.min(activeStageIndex + 1, stages.length) }}/{{ stages.length }}
      </span>
    </div>

    <div v-if="!compact" class="flex flex-wrap items-center gap-1 gap-y-1.5 pt-0.5">
      <template v-for="(st, idx) in stages" :key="st.key">
        <span
          class="inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-caption font-semibold transition-all"
          :class="
            stageStatus(idx, st) === 'done'
              ? 'bg-surface-pure text-sage-700 ring-1 ring-sage-200'
              : stageStatus(idx, st) === 'active'
                ? 'bg-sage-600 text-white shadow-2xs'
                : 'bg-surface-pure/60 text-ink-subtle'
          "
        >
          <CheckCircle2 v-if="stageStatus(idx, st) === 'done'" class="h-3 w-3 shrink-0" />
          <CircleDot v-else-if="stageStatus(idx, st) === 'active'" class="h-3 w-3 shrink-0 animate-pulse" />
          <Circle v-else class="h-3 w-3 shrink-0 opacity-60" />
          <span>{{ st.short }}</span>
        </span>
        <span v-if="idx < stages.length - 1" class="h-px w-2 bg-sage-300" aria-hidden="true" />
      </template>
    </div>
  </div>

  <!-- Phase B: Reply exists -> Compact collapsible multi-agent trace & citations drawer -->
  <div
    v-else-if="hasText && (traceSteps.length || citations.length)"
    class="mt-3 border-t border-line-subtle pt-2.5"
  >
    <button
      type="button"
      class="m3-pressable inline-flex flex-wrap items-center gap-1.5 rounded-full bg-oat-low px-3 py-1.5 text-caption font-medium text-ink-muted transition-colors hover:bg-sage-tint hover:text-sage-800"
      @click="expanded = !expanded"
    >
      <BookOpenCheck class="h-3.5 w-3.5 shrink-0 text-sage-700" />
      <span>{{ streaming ? "正在整理临床依据..." : "推理过程与依据" }}</span>
      <span
        v-if="!streaming && traceSteps.length"
        class="tabular-nums rounded-full bg-surface-pure px-2 py-0.5 text-caption font-semibold text-ink-main ring-1 ring-line-subtle"
      >
        {{ traceSteps.length }} 步
      </span>
      <span
        v-if="!streaming && citations.length"
        class="tabular-nums rounded-full bg-sage-tint px-2 py-0.5 text-caption font-semibold text-sage-700 ring-1 ring-sage-200"
      >
        {{ citations.length }} 条引用
      </span>
      <ChevronDown
        class="h-3.5 w-3.5 shrink-0 transition-transform duration-300"
        :class="expanded ? 'rotate-180' : ''"
      />
    </button>

    <div
      class="grid transition-all duration-300 ease-[cubic-bezier(0.2,0,0,1)]"
      :class="expanded ? 'mt-2.5 grid-rows-[1fr] opacity-100' : 'grid-rows-[0fr] opacity-0'"
      :inert="!expanded || undefined"
    >
      <div class="overflow-hidden">
        <div
          class="space-y-3 rounded-block border border-line-subtle bg-oat-low/80 text-caption text-ink-muted"
          :class="compact ? 'p-2.5' : 'p-3.5'"
        >
          <!-- 5-Node Visual Agent Topology Bar -->
          <div class="flex flex-wrap items-center gap-1 border-b border-line-subtle pb-2.5">
            <template v-for="(st, idx) in stages" :key="st.key">
              <div
                class="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-caption font-semibold"
                :class="
                  stageStatus(idx, st) === 'done'
                    ? 'bg-sage-soft text-sage-800'
                    : stageStatus(idx, st) === 'active'
                      ? 'bg-sage-600 text-white'
                      : 'bg-surface-pure text-ink-subtle ring-1 ring-line-subtle'
                "
              >
                <CheckCircle2 v-if="stageStatus(idx, st) === 'done'" class="h-3 w-3 shrink-0" />
                <CircleDot v-else-if="stageStatus(idx, st) === 'active'" class="h-3 w-3 shrink-0 animate-pulse" />
                <Circle v-else class="h-3 w-3 shrink-0 opacity-50" />
                <span>{{ st.short }}</span>
              </div>
              <ChevronRight
                v-if="idx < stages.length - 1"
                class="h-3 w-3 shrink-0 text-ink-subtle"
                aria-hidden="true"
              />
            </template>
          </div>

          <div v-if="traceSteps.length">
            <div class="mb-2 text-label font-semibold text-ink-main">协同推理链路</div>
            <ol class="relative space-y-2 pl-1">
              <li
                v-for="(st, idx) in traceSteps"
                :key="idx"
                class="relative flex items-start gap-2.5"
              >
                <span
                  v-if="idx < traceSteps.length - 1"
                  aria-hidden="true"
                  class="absolute top-5 bottom-[-0.5rem] left-2 w-px bg-sage-300"
                />
                <span
                  class="tabular-nums relative z-10 mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-sage-600 text-caption font-bold text-white"
                >
                  {{ idx + 1 }}
                </span>
                <div class="min-w-0 flex-1 rounded-chip bg-surface-pure px-2.5 py-1.5 ring-1 ring-line-subtle">
                  <span class="font-semibold text-ink-main">{{ st.agent || `步骤 ${idx + 1}` }}：</span>
                  <span class="text-ink-muted">{{ st.summary || st.label }}</span>
                </div>
              </li>
            </ol>
          </div>

          <div v-if="citations.length" class="border-t border-line-subtle pt-2.5">
            <div class="mb-2 text-label font-semibold text-ink-main">
              {{ role === "doctor" ? "权威临床参考条款" : "参考科普与问诊依据" }}
            </div>
            <div class="flex flex-wrap gap-1.5">
              <RouterLink
                v-for="c in citations"
                :key="c.code"
                :to="{ path: '/knowledge', query: { q: c.code, role } }"
                class="m3-pressable inline-flex items-center gap-1.5 rounded-full bg-surface-pure px-2.5 py-1 text-caption font-medium text-sage-800 ring-1 ring-line-subtle transition-colors hover:border-sage-400 hover:bg-sage-tint"
                title="点击前往眼科知识库查看对应条目"
              >
                <code class="font-bold text-sage-700">[{{ c.code }}]</code>
                <span>{{ c.title }}</span>
              </RouterLink>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
