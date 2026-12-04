<script setup>
import { computed } from "vue";
import { Loader2 } from "lucide-vue-next";

const props = defineProps({
  step: {
    type: Number,
    default: 1,
  },
  total: {
    type: Number,
    default: 4,
  },
  label: {
    type: String,
    default: "正在处理中，请稍候...",
  },
  compact: {
    type: Boolean,
    default: false,
  },
});

const percent = computed(() => {
  if (!props.total) return 20;
  return Math.min(100, Math.max(12, Math.round((props.step / props.total) * 100)));
});
</script>

<template>
  <div
    role="status"
    aria-live="polite"
    class="rounded-2xl border border-line-warm bg-oat-low/80 text-ink-main"
    :class="compact ? 'px-3.5 py-2.5' : 'px-4 py-3.5'"
  >
    <div class="flex items-center justify-between gap-3">
      <div class="flex min-w-0 items-center gap-2">
        <Loader2 class="h-4 w-4 shrink-0 animate-spin text-sage-600" />
        <span class="truncate text-xs font-semibold text-ink-main">{{ label }}</span>
      </div>
      <span class="shrink-0 rounded-full bg-card-warm px-2 py-0.5 text-[11px] font-bold text-sage-700">
        {{ step }}/{{ total }}
      </span>
    </div>

    <div class="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-oat-surface">
      <div
        class="h-full rounded-full bg-gradient-to-r from-sage-600 to-apricot-500 transition-all duration-300 ease-out"
        :style="{ width: `${percent}%` }"
      />
    </div>
  </div>
</template>
