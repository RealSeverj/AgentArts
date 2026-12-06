<script setup>
import { computed } from "vue";
import { getLevelMeta } from "../../utils/levelTone";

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

const meta = computed(() => getLevelMeta(props.level));

const cleanTitle = computed(() => {
  const raw = (props.title || "").trim();
  if (raw) {
    return raw.endsWith("级") && raw.length > 2 ? raw.slice(0, -1) : raw;
  }
  return meta.value.level === "L0" ? meta.value.defaultTitle : "";
});
</script>

<template>
  <span
    class="inline-flex items-center gap-1 rounded-full border font-semibold whitespace-nowrap"
    :class="[meta.badgeClass, size === 'md' ? 'px-3 py-1 text-caption' : 'px-2.5 py-0.5 text-caption']"
  >
    <component :is="meta.icon" class="h-3 w-3 shrink-0" />
    <span class="font-bold">{{ meta.level }}</span>
    <span v-if="cleanTitle" class="font-medium">· {{ cleanTitle }}</span>
  </span>
</template>
