<script setup>
import { computed } from "vue";

const props = defineProps({
  level: {
    type: String,
    default: "L0",
  },
  title: {
    type: String,
    default: "",
  },
  size: {
    type: String,
    default: "sm", // sm | md
  },
});

const normalized = computed(() => (/^L[0-4]$/.test(props.level || "") ? props.level : "L0"));

const cleanTitle = computed(() => {
  const raw = (props.title || "").trim();
  if (!raw) return "";
  return raw.endsWith("级") && raw.length > 2 ? raw.slice(0, -1) : raw;
});

const styleClass = computed(() => {
  const map = {
    L4: "bg-[#FDECEB] text-[#9E2A2B] border-[#F6C8C5]",
    L3: "bg-[#FDF1E6] text-[#9A4B1C] border-[#F3D1B3]",
    L2: "bg-[#FBF6E2] text-[#7D6014] border-[#ECE0AE]",
    L1: "bg-sage-tint text-sage-700 border-[#C9DEC9]",
    L0: "bg-oat-low text-ink-muted border-line-warm",
  };
  return map[normalized.value] || map.L0;
});
</script>

<template>
  <span
    class="inline-flex items-center gap-1 rounded-full border font-bold whitespace-nowrap"
    :class="[styleClass, size === 'md' ? 'px-3 py-1 text-xs' : 'px-2.5 py-0.5 text-[11px]']"
  >
    <span>{{ normalized }}</span>
    <span v-if="cleanTitle" class="font-semibold">· {{ cleanTitle }}</span>
  </span>
</template>
