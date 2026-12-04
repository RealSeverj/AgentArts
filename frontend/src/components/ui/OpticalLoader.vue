<script setup>
defineProps({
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
});
</script>

<template>
  <Transition name="loader-fade">
    <div
      v-if="visible"
      role="status"
      aria-live="polite"
      class="z-40 flex flex-col items-center justify-center px-6 text-center"
      :class="[
        fullscreen ? 'fixed inset-0' : 'absolute inset-0',
        translucent ? 'bg-cream-canvas/75 backdrop-blur-sm' : 'bg-cream-canvas/94 backdrop-blur-md',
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

      <p class="mt-4 text-sm font-bold tracking-wide text-ink-main">
        {{ label }}
      </p>
      <p v-if="sublabel" class="mt-1 text-xs text-ink-muted">
        {{ sublabel }}
      </p>
    </div>
  </Transition>
</template>
