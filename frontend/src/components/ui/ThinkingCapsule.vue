<script setup>
import { computed, ref } from "vue";
import { ChevronDown, BookOpenCheck, Sparkles, CheckCircle2, CircleDot, Circle } from "lucide-vue-next";

const props = defineProps({
  streaming: { type: Boolean, default: false },
  hasText: { type: Boolean, default: false },
  liveStep: { type: Object, default: null },
  liveSteps: { type: Array, default: () => [] },
  agentTrace: { type: Array, default: () => [] },
  citations: { type: Array, default: () => [] },
  compact: { type: Boolean, default: false },
});

const expanded = ref(false);

const stages = [
  { key: "A1", short: "导诊守门", prefixes: ["H1", "A1"] },
  { key: "K1", short: "知识检索", prefixes: ["K1"] },
  { key: "M1", short: "富媒体", prefixes: ["M1"] },
  { key: "CORE", short: "临床分析", prefixes: ["V1", "B1", "A2", "A3", "A4"] },
  { key: "S1", short: "安全护栏", prefixes: ["S1"] },
];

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
  if (!props.streaming) return stages.length;
  const current = String(props.liveStep?.agent || props.liveStep?.label || "");
  const m = /^([A-Z]\d)/.exec(current.trim());
  if (!m) return 0;
  const code = m[1];
  const idx = stages.findIndex((s) => s.prefixes.includes(code));
  return idx >= 0 ? idx : 0;
});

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

const summaryLabel = computed(() => {
  const stepCount = traceSteps.value.length;
  const citeCount = props.citations?.length || 0;
  if (citeCount > 0) {
    return `多智能体协同完成（${stepCount || 4} 步 · 引用 ${citeCount} 条医学知识）`;
  }
  return `多智能体协同完成（${stepCount || 4} 步可追溯链路）`;
});
</script>

<template>
  <!-- Phase A: Before text arrives -> Live breathing status capsule + mini progress nodes -->
  <div
    v-if="streaming && !hasText"
    class="space-y-2 rounded-2xl border border-sage-200 bg-sage-tint/65 px-3.5 py-2.5 text-xs text-sage-800 transition-all duration-300"
  >
    <div class="flex items-center gap-2.5">
      <span class="relative flex h-2.5 w-2.5 shrink-0">
        <span class="absolute inline-flex h-full w-full animate-ping rounded-full bg-sage-500 opacity-65" />
        <span class="relative inline-flex h-2.5 w-2.5 rounded-full bg-sage-600" />
      </span>
      <Sparkles class="h-3.5 w-3.5 shrink-0 text-sage-700" />
      <span class="truncate font-medium">{{ liveLabel }}</span>
    </div>

    <div class="flex items-center gap-1 pt-0.5">
      <template v-for="(st, idx) in stages" :key="st.key">
        <span
          class="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold transition-all"
          :class="
            stageStatus(idx, st) === 'done'
              ? 'bg-white text-sage-700 ring-1 ring-sage-200'
              : stageStatus(idx, st) === 'active'
                ? 'bg-sage-600 text-white shadow-2xs'
                : 'bg-white/50 text-ink-subtle'
          "
        >
          <CheckCircle2 v-if="stageStatus(idx, st) === 'done'" class="h-2.5 w-2.5" />
          <CircleDot v-else-if="stageStatus(idx, st) === 'active'" class="h-2.5 w-2.5 animate-pulse" />
          <Circle v-else class="h-2.5 w-2.5 opacity-60" />
          <span>{{ st.short }}</span>
        </span>
        <span v-if="idx < stages.length - 1" class="h-px w-2 bg-sage-300/70" />
      </template>
    </div>
  </div>

  <!-- Phase B: Reply exists -> Compact collapsible multi-agent trace & citations drawer -->
  <div
    v-else-if="hasText && (traceSteps.length || citations.length)"
    class="mt-2.5 border-t border-line-subtle pt-2.5"
  >
    <button
      type="button"
      class="m3-pressable inline-flex items-center gap-1.5 rounded-full bg-oat-low px-3 py-1 text-[11.5px] font-medium text-ink-muted transition-colors hover:bg-sage-tint hover:text-sage-800"
      @click="expanded = !expanded"
    >
      <BookOpenCheck class="h-3.5 w-3.5 text-sage-700" />
      <span>{{ streaming ? "正在实时整理临床依据..." : summaryLabel }}</span>
      <ChevronDown
        class="h-3.5 w-3.5 transition-transform duration-300"
        :class="expanded ? 'rotate-180' : ''"
      />
    </button>

    <div
      class="grid transition-all duration-300 ease-[cubic-bezier(0.2,0,0,1)]"
      :class="expanded ? 'mt-2.5 grid-rows-[1fr] opacity-100' : 'grid-rows-[0fr] opacity-0'"
    >
      <div class="overflow-hidden">
        <div
          class="space-y-2.5 rounded-2xl border border-line-subtle bg-oat-low/80 p-3 text-xs text-ink-muted"
          :class="compact ? 'p-2.5' : 'p-3.5'"
        >
          <!-- 5-Node Visual Agent Topology Bar -->
          <div class="flex flex-wrap items-center gap-1.5 border-b border-line-subtle pb-2.5">
            <template v-for="(st, idx) in stages" :key="st.key">
              <div
                class="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10.5px] font-semibold"
                :class="
                  stageStatus(idx, st) === 'done'
                    ? 'bg-sage-soft text-sage-800'
                    : stageStatus(idx, st) === 'active'
                      ? 'bg-sage-600 text-white'
                      : 'bg-white text-ink-subtle ring-1 ring-line-subtle'
                "
              >
                <CheckCircle2 v-if="stageStatus(idx, st) === 'done'" class="h-3 w-3" />
                <CircleDot v-else-if="stageStatus(idx, st) === 'active'" class="h-3 w-3 animate-pulse" />
                <Circle v-else class="h-3 w-3 opacity-50" />
                <span>{{ st.short }}</span>
              </div>
              <span v-if="idx < stages.length - 1" class="text-[10px] text-ink-subtle">-></span>
            </template>
          </div>

          <div v-if="traceSteps.length">
            <div class="mb-1.5 font-semibold text-ink-main">协同推理链路</div>
            <ul class="space-y-1.5">
              <li
                v-for="(st, idx) in traceSteps"
                :key="idx"
                class="flex items-start gap-2 rounded-xl bg-white/80 px-2.5 py-1.5"
              >
                <span class="mt-0.5 inline-block h-1.5 w-1.5 shrink-0 rounded-full bg-sage-600" />
                <div class="min-w-0">
                  <span class="font-semibold text-ink-main">{{ st.agent || `步骤 ${idx + 1}` }}：</span>
                  <span>{{ st.summary || st.label }}</span>
                </div>
              </li>
            </ul>
          </div>

          <div v-if="citations.length" class="border-t border-line-subtle pt-2">
            <div class="mb-1.5 font-semibold text-ink-main">引用医学知识条款</div>
            <div class="flex flex-wrap gap-1.5">
              <span
                v-for="c in citations"
                :key="c.code"
                class="inline-flex items-center gap-1 rounded-full bg-white px-2.5 py-0.5 text-[11px] font-medium text-sage-800 ring-1 ring-line-subtle"
              >
                <code class="text-[10px] font-bold text-sage-700">[{{ c.code }}]</code>
                <span>{{ c.title }}</span>
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
