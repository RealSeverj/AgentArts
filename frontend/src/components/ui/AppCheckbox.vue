<script setup>
import { Check } from "lucide-vue-next";

const props = defineProps({
  modelValue: {
    type: Boolean,
    default: false,
  },
  label: {
    type: String,
    default: "",
  },
  id: {
    type: String,
    default: "",
  },
  disabled: {
    type: Boolean,
    default: false,
  },
});

const emit = defineEmits(["update:modelValue"]);

function toggle() {
  if (props.disabled) return;
  emit("update:modelValue", !props.modelValue);
}
</script>

<template>
  <label
    :for="id || undefined"
    class="inline-flex cursor-pointer items-center gap-2.5 select-none text-label font-medium text-ink-main"
    :class="disabled ? 'cursor-not-allowed opacity-50' : ''"
  >
    <input
      :id="id || undefined"
      type="checkbox"
      class="peer sr-only"
      :checked="modelValue"
      :disabled="disabled"
      @change="toggle"
    />
    <span
      class="flex h-5 w-5 items-center justify-center rounded-chip border transition-all duration-150 peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-sage-700"
      :class="
        modelValue
          ? 'border-sage-600 bg-sage-600 text-white shadow-xs'
          : 'border-line-strong bg-surface-pure hover:border-sage-600'
      "
      aria-hidden="true"
    >
      <Check
        class="h-3.5 w-3.5 stroke-[2.8] transition-transform duration-150"
        :class="modelValue ? 'scale-100 opacity-100' : 'scale-50 opacity-0'"
      />
    </span>
    <span v-if="label">{{ label }}</span>
    <slot />
  </label>
</template>
