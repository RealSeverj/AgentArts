<script setup>
import { onBeforeUnmount, ref, watch } from "vue";

const props = defineProps({
  visible: {
    type: Boolean,
    default: false,
  },
  label: {
    type: String,
    default: "正在同步眼健康档案...",
  },
  sublabel: {
    type: String,
    default: "",
  },
  fullscreen: {
    type: Boolean,
    default: false,
  },
  translucent: {
    type: Boolean,
    default: false,
  },
  delayMs: {
    type: Number,
    default: 150,
  },
});

const shown = ref(Boolean(props.visible));
let delayTimer = 0;

watch(
  () => props.visible,
  (val) => {
    clearTimeout(delayTimer);
    if (!val) {
      shown.value = false;
      return;
    }
    if (props.delayMs <= 0) {
      shown.value = true;
      return;
    }
    delayTimer = window.setTimeout(() => {
      if (props.visible) shown.value = true;
    }, props.delayMs);
  }
);

onBeforeUnmount(() => clearTimeout(delayTimer));
</script>

<template>
  <Transition name="loader-fade">
    <div
      v-if="shown"
      role="status"
      aria-live="polite"
      class="z-40 flex flex-col items-center justify-center px-6 text-center"
      :class="[
        fullscreen ? 'fixed inset-0' : 'absolute inset-0',
        translucent ? 'bg-cream-canvas/80 backdrop-blur-sm' : 'bg-cream-canvas/95 backdrop-blur-md',
      ]"
    >
      <!-- Dual-ring organic iris loader -->
      <div class="relative flex h-16 w-16 items-center justify-center" aria-hidden="true">
        <span
          class="absolute inset-0 rounded-full border-2 border-sage-soft border-t-sage-600 animate-spin"
          style="animation-duration: 1.25s"
        />
        <span
          class="absolute inset-2 rounded-full border-2 border-apricot-soft border-b-apricot-500 animate-spin"
          style="animation-duration: 1.9s; animation-direction: reverse"
        />
        <span class="h-3 w-3 rounded-full bg-sage-600 animate-pulse" />
      </div>

      <p class="mt-4 text-body-sm font-semibold tracking-wide text-ink-main">
        {{ label }}
      </p>
      <p v-if="sublabel" class="mt-1 text-caption text-ink-muted">
        {{ sublabel }}
      </p>
    </div>
  </Transition>
</template>
