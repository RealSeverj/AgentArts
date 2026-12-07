<script setup>
import { nextTick, ref, watch } from "vue";
import { Send } from "lucide-vue-next";
import { appState } from "../../composables/useAppState";

const props = defineProps({
  modelValue: {
    type: String,
    default: "",
  },
  placeholder: {
    type: String,
    default: "输入问题...",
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
  frameless: {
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

function toggleBackend() {
  if (!appState.cloudAvailable) return;
  appState.backend = appState.backend === "cloud" ? "local" : "cloud";
}

watch(
  () => props.modelValue,
  () => nextTick(resizeFallback)
);
</script>

<template>
  <div
    :class="
      frameless
        ? 'bg-surface-pure px-4 pt-2 pb-4 sm:px-8 sm:pb-5'
        : compact
          ? 'border-t border-line-subtle bg-surface-pure px-3 py-3'
          : 'border-t border-line-subtle bg-surface-pure px-4 py-3.5 sm:px-5'
    "
  >
    <div :class="frameless ? 'mx-auto w-full max-w-[720px]' : ''">
      <div
        v-if="quickPrompts?.length"
        class="scroll-fade-x mb-2.5 flex snap-x gap-1.5 overflow-x-auto px-1 pb-0.5"
        :class="frameless ? 'lg:hidden' : ''"
      >
        <button
          v-for="item in quickPrompts"
          :key="item.label"
          type="button"
          :disabled="disabled"
          class="m3-pressable shrink-0 snap-start rounded-chip bg-oat-low px-3 py-1.5 text-label font-medium text-ink-muted transition-colors hover:bg-oat-surface hover:text-ink-main disabled:cursor-not-allowed disabled:opacity-50"
          @click="emit('pick-prompt', item)"
        >
          {{ item.label }}
        </button>
      </div>

      <form
        class="flex items-end gap-2 rounded-card-compact border-[1.5px] border-transparent bg-oat-low px-3.5 py-2 transition-all focus-within:border-sage-600 focus-within:bg-surface-pure focus-within:ring-3 focus-within:ring-sage-600/15"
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
          :class="compact ? '!min-h-8 !text-body-sm' : ''"
          @input="onInput"
          @keydown="onKeydown"
        />
        <button
          v-if="appState.cloudAvailable"
          type="button"
          class="mb-0.5 shrink-0 rounded-chip px-2.5 py-1 text-caption font-medium text-ink-muted transition-colors hover:bg-oat-surface hover:text-ink-main"
          :title="appState.backend === 'cloud' ? '当前使用云端协同，点击切换本地模式' : '当前使用本地模式，点击切换云端协同'"
          @click="toggleBackend"
        >
          {{ appState.backend === "cloud" ? "云端" : "本地" }}
        </button>
        <button
          type="submit"
          :disabled="disabled || !modelValue.trim()"
          class="m3-pressable inline-flex h-8.5 w-8.5 shrink-0 items-center justify-center rounded-block bg-sage-600 text-accent-ink transition-all hover:bg-sage-700 disabled:cursor-not-allowed disabled:opacity-40"
          aria-label="发送消息"
        >
          <Send class="h-4 w-4" />
        </button>
      </form>
    </div>
  </div>
</template>
