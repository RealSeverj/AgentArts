<script setup>
import { nextTick, ref, watch } from "vue";
import { Send } from "lucide-vue-next";

const props = defineProps({
  modelValue: {
    type: String,
    default: "",
  },
  placeholder: {
    type: String,
    default: "输入想咨询的问题，Enter 发送，Shift+Enter 换行...",
  },
  disabled: {
    type: Boolean,
    default: false,
  },
  quickPrompts: {
    type: Array,
    default: () => [],
  },
  compact: {
    type: Boolean,
    default: false,
  },
  inputId: {
    type: String,
    default: "chatComposerInput",
  },
});

const emit = defineEmits(["update:modelValue", "submit", "pick-prompt"]);
const textareaRef = ref(null);
const supportsFieldSizing = typeof CSS !== "undefined" && CSS.supports?.("field-sizing", "content");

function resizeFallback() {
  if (supportsFieldSizing) return;
  const el = textareaRef.value;
  if (!el) return;
  el.style.height = "auto";
  el.style.height = `${Math.min(el.scrollHeight, 144)}px`;
}

function onInput(event) {
  emit("update:modelValue", event.target.value);
  resizeFallback();
}

function onKeydown(event) {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    if (event.isComposing || event.keyCode === 229) return;
    submit();
  }
}

function submit() {
  if (props.disabled || !props.modelValue.trim()) return;
  emit("submit");
  nextTick(resizeFallback);
}

watch(
  () => props.modelValue,
  () => nextTick(resizeFallback)
);
</script>

<template>
  <div class="border-t border-line-subtle bg-card-warm/95" :class="compact ? 'px-3 py-3' : 'px-4 py-3.5 sm:px-5'">
    <div
      v-if="quickPrompts?.length"
      class="mb-2.5 flex snap-x gap-1.5 overflow-x-auto pb-0.5"
    >
      <button
        v-for="item in quickPrompts"
        :key="item.label"
        type="button"
        :disabled="disabled"
        class="m3-pressable shrink-0 snap-start rounded-full border border-line-warm bg-oat-low px-3 py-1 text-xs font-medium text-ink-main transition-colors hover:border-sage-500/40 hover:bg-sage-soft hover:text-sage-800 disabled:opacity-50"
        @click="emit('pick-prompt', item)"
      >
        {{ item.label }}
      </button>
    </div>

    <form
      class="flex items-end gap-2 rounded-[24px] border border-line-warm bg-white px-3.5 py-2 shadow-2xs transition-all focus-within:border-sage-600 focus-within:ring-3 focus-within:ring-sage-600/12"
      @submit.prevent="submit"
    >
      <label :for="inputId" class="sr-only">{{ placeholder }}</label>
      <textarea
        :id="inputId"
        ref="textareaRef"
        :value="modelValue"
        :disabled="disabled"
        :placeholder="placeholder"
        rows="1"
        class="m3-composer-textarea flex-1"
        :class="compact ? '!text-xs !min-block-size-[2rem]' : ''"
        @input="onInput"
        @keydown="onKeydown"
      />
      <button
        type="submit"
        :disabled="disabled || !modelValue.trim()"
        class="m3-pressable inline-flex shrink-0 items-center justify-center gap-1.5 rounded-full bg-sage-600 font-bold text-white transition-all hover:bg-sage-700 disabled:opacity-45"
        :class="compact ? 'h-9 w-9' : 'h-10 px-4 text-xs'"
        aria-label="发送消息"
      >
        <Send class="h-4 w-4" />
        <span v-if="!compact">发送</span>
      </button>
    </form>
  </div>
</template>
