<script setup>
import { computed } from "vue";

const props = defineProps({
  variant: {
    type: String,
    default: "primary", // primary | accent | secondary | tonal | ghost | danger
  },
  size: {
    type: String,
    default: "md", // sm | md | lg
  },
  iconOnly: {
    type: Boolean,
    default: false,
  },
  as: {
    type: String,
    default: "button", // button | a
  },
  type: {
    type: String,
    default: "button",
  },
  disabled: {
    type: Boolean,
    default: false,
  },
});

const variantClasses = computed(() => {
  const map = {
    primary: "bg-sage-600 text-white shadow-xs hover:bg-sage-700",
    accent: "bg-apricot-600 text-white shadow-xs hover:bg-apricot-700",
    secondary: "border border-line-warm bg-surface-pure text-ink-main hover:bg-oat-low",
    tonal: "border border-sage-200 bg-sage-tint text-sage-800 hover:bg-sage-soft",
    ghost: "bg-transparent text-ink-muted hover:bg-oat-low hover:text-ink-main",
    danger: "bg-rose-600 text-white shadow-xs hover:bg-rose-700",
  };
  return map[props.variant] || map.primary;
});

const sizeClasses = computed(() => {
  if (props.iconOnly) {
    return {
      sm: "h-8 w-8 text-caption",
      md: "h-10 w-10 text-label",
      lg: "h-11 w-11 text-body-sm",
    }[props.size] || "h-10 w-10";
  }
  return {
    sm: "min-h-8 px-3 text-caption",
    md: "min-h-10 px-4 text-label",
    lg: "min-h-11 px-5 text-body-sm",
  }[props.size] || "min-h-10 px-4 text-label";
});
</script>

<template>
  <component
    :is="as"
    :type="as === 'button' ? type : undefined"
    :disabled="as === 'button' ? disabled : undefined"
    :aria-disabled="as !== 'button' && disabled ? 'true' : undefined"
    class="m3-pressable inline-flex shrink-0 items-center justify-center gap-1.5 rounded-full font-semibold whitespace-nowrap transition-colors disabled:cursor-not-allowed disabled:opacity-50"
    :class="[variantClasses, sizeClasses]"
  >
    <slot />
  </component>
</template>
