<script setup>
import { computed } from "vue";

const props = defineProps({
  modelValue: {
    type: [String, Number],
    required: true,
  },
  options: {
    type: Array,
    default: () => [],
  },
  size: {
    type: String,
    default: "md", // sm | md
  },
  surface: {
    type: String,
    default: "oat", // oat | card
  },
  semantics: {
    type: String,
    default: "tabs", // tabs | nav | group
  },
  ariaLabel: {
    type: String,
    default: "",
  },
  hideLabelOnMobile: {
    type: Boolean,
    default: false,
  },
});

const emit = defineEmits(["update:modelValue", "select"]);

const activeIndex = computed(() => {
  const idx = props.options.findIndex((o) => String(o.value) === String(props.modelValue));
  return idx >= 0 ? idx : 0;
});

const itemCount = computed(() => Math.max(1, props.options.length));

function pick(opt) {
  if (opt.disabled) return;
  emit("update:modelValue", opt.value);
  emit("select", opt);
}
</script>

<template>
  <component
    :is="semantics === 'nav' ? 'nav' : 'div'"
    :aria-label="ariaLabel || undefined"
    :role="semantics === 'tabs' ? 'tablist' : semantics === 'group' ? 'group' : undefined"
    class="relative grid shrink-0 rounded-full border p-1"
    :class="
      surface === 'card'
        ? 'border-line-subtle bg-card-warm shadow-2xs'
        : 'border-line-warm bg-oat-low'
    "
    :style="{ gridTemplateColumns: `repeat(${itemCount}, minmax(0, 1fr))` }"
  >
    <span
      aria-hidden="true"
      class="pointer-events-none absolute top-1 bottom-1 left-1 rounded-full bg-sage-600 shadow-xs motion-safe:transition-transform motion-safe:duration-300 motion-safe:ease-[cubic-bezier(0.2,0,0,1)]"
      :style="{
        width: `calc((100% - 8px) / ${itemCount})`,
        transform: `translateX(${activeIndex * 100}%)`,
      }"
    />
    <button
      v-for="(opt, idx) in options"
      :key="String(opt.value)"
      type="button"
      :disabled="opt.disabled"
      :title="opt.title || opt.label"
      :aria-label="opt.ariaLabel || opt.label"
      :role="semantics === 'tabs' ? 'tab' : undefined"
      :aria-selected="semantics === 'tabs' ? activeIndex === idx : undefined"
      :aria-current="semantics === 'nav' && activeIndex === idx ? 'page' : undefined"
      :aria-pressed="semantics === 'group' ? activeIndex === idx : undefined"
      class="relative z-10 inline-flex items-center justify-center gap-1.5 rounded-full font-semibold whitespace-nowrap transition-colors duration-200 disabled:cursor-not-allowed disabled:opacity-45"
      :class="[
        size === 'sm' ? 'min-h-7 px-2.5 text-caption sm:px-3' : 'min-h-8 px-3 text-label sm:px-3.5',
        activeIndex === idx
          ? 'text-white'
          : 'text-ink-muted hover:bg-surface-pure/65 hover:text-ink-main',
      ]"
      @click="pick(opt)"
    >
      <component :is="opt.icon" v-if="opt.icon" class="h-3.5 w-3.5 shrink-0" />
      <span :class="hideLabelOnMobile ? 'hidden sm:inline' : ''">{{ opt.label }}</span>
      <span
        v-if="opt.dot"
        class="h-2 w-2 shrink-0 rounded-full bg-apricot-500 ring-2 ring-white"
        :title="opt.dotTitle || '有待处理项'"
      />
    </button>
  </component>
</template>
