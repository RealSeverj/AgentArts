<script setup>
defineProps({
  variant: {
    type: String,
    default: "report", // report | queue | archive | search | auth
  },
  title: {
    type: String,
    default: "暂无内容",
  },
  description: {
    type: String,
    default: "",
  },
  dark: {
    type: Boolean,
    default: false,
  },
});
</script>

<template>
  <div
    class="flex flex-col items-center justify-center px-6 py-10 text-center"
    :class="dark ? 'text-stone-200' : 'text-ink-main'"
  >
    <div
      class="mb-4 flex h-16 w-16 items-center justify-center rounded-full border"
      :class="
        dark
          ? 'border-white/15 bg-white/5 text-sage-400'
          : 'border-sage-200 bg-sage-tint/70 text-sage-700'
      "
      aria-hidden="true"
    >
      <!-- Report / Retinal scan -->
      <svg v-if="variant === 'report'" viewBox="0 0 40 40" class="h-8 w-8" fill="none">
        <circle cx="20" cy="20" r="12" stroke="currentColor" stroke-width="1.8" stroke-dasharray="3 3" />
        <circle cx="20" cy="20" r="6" stroke="currentColor" stroke-width="1.8" />
        <circle cx="20" cy="20" r="2" fill="currentColor" />
        <path d="M9 12V9H12M28 9H31V12M31 28V31H28M12 31H9V28" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" />
      </svg>

      <!-- Search -->
      <svg v-else-if="variant === 'search'" viewBox="0 0 40 40" class="h-8 w-8" fill="none">
        <circle cx="18" cy="18" r="9" stroke="currentColor" stroke-width="1.8" />
        <path d="M24.8 24.8L31 31" stroke="currentColor" stroke-width="2" stroke-linecap="round" />
        <path d="M14.5 18H21.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" />
      </svg>

      <!-- Archive / Timeline -->
      <svg v-else-if="variant === 'archive'" viewBox="0 0 40 40" class="h-8 w-8" fill="none">
        <rect x="8" y="10" width="24" height="20" rx="4" stroke="currentColor" stroke-width="1.8" />
        <path d="M14 17H26M14 23H22" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" />
      </svg>

      <!-- Queue / Auth -->
      <svg v-else viewBox="0 0 40 40" class="h-8 w-8" fill="none">
        <circle cx="20" cy="14" r="5" stroke="currentColor" stroke-width="1.8" />
        <path d="M10.5 30C12.2 25 15.8 22.8 20 22.8C24.2 22.8 27.8 25 29.5 30" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" />
      </svg>
    </div>

    <h3 class="text-title-sm font-semibold" :class="dark ? 'text-stone-100' : 'text-ink-main'">
      {{ title }}
    </h3>
    <p
      v-if="description"
      class="mt-1.5 max-w-md text-body-sm leading-relaxed"
      :class="dark ? 'text-stone-300' : 'text-ink-muted'"
    >
      {{ description }}
    </p>
    <div v-if="$slots.default" class="mt-4">
      <slot />
    </div>
  </div>
</template>
