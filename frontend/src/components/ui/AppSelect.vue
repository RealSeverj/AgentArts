<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from "vue";
import { ChevronDown, Check } from "lucide-vue-next";

const props = defineProps({
  modelValue: {
    type: [String, Number],
    default: "",
  },
  options: {
    type: Array,
    default: () => [],
  },
  id: {
    type: String,
    default: "",
  },
  label: {
    type: String,
    default: "",
  },
  placeholder: {
    type: String,
    default: "请选择",
  },
  disabled: {
    type: Boolean,
    default: false,
  },
  size: {
    type: String,
    default: "md", // sm | md
  },
});

const emit = defineEmits(["update:modelValue"]);

const open = ref(false);
const rootRef = ref(null);
const activeIdx = ref(-1);

const selectedOption = computed(() =>
  props.options.find((opt) => String(opt.value) === String(props.modelValue))
);

function toggle() {
  if (props.disabled) return;
  open.value = !open.value;
  if (open.value) {
    activeIdx.value = props.options.findIndex((o) => String(o.value) === String(props.modelValue));
  }
}

function choose(opt) {
  if (opt.disabled) return;
  emit("update:modelValue", opt.value);
  open.value = false;
}

function onKeydown(event) {
  if (props.disabled) return;
  if (!open.value && (event.key === "ArrowDown" || event.key === "Enter" || event.key === " ")) {
    event.preventDefault();
    toggle();
    return;
  }
  if (!open.value) return;

  if (event.key === "Escape") {
    event.preventDefault();
    open.value = false;
  } else if (event.key === "ArrowDown") {
    event.preventDefault();
    activeIdx.value = (activeIdx.value + 1) % props.options.length;
  } else if (event.key === "ArrowUp") {
    event.preventDefault();
    activeIdx.value = (activeIdx.value - 1 + props.options.length) % props.options.length;
  } else if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    const target = props.options[activeIdx.value];
    if (target && !target.disabled) choose(target);
  }
}

function handleOutside(event) {
  if (rootRef.value && !rootRef.value.contains(event.target)) {
    open.value = false;
  }
}

onMounted(() => document.addEventListener("pointerdown", handleOutside));
onBeforeUnmount(() => document.removeEventListener("pointerdown", handleOutside));
</script>

<template>
  <div ref="rootRef" class="relative w-full">
    <label
      v-if="label"
      :for="id || undefined"
      class="mb-1.5 block text-label font-medium text-ink-main"
    >
      {{ label }}
    </label>

    <button
      :id="id || undefined"
      type="button"
      role="combobox"
      :aria-expanded="open"
      aria-haspopup="listbox"
      :disabled="disabled"
      class="flex w-full items-center justify-between gap-2 rounded-block border-[1.5px] text-left text-ink-main transition-all duration-150 disabled:cursor-not-allowed disabled:opacity-50"
      :class="[
        size === 'sm' ? 'min-h-9 px-3 py-1.5 text-label' : 'min-h-10.5 px-3.5 py-2 text-body',
        open
          ? 'border-sage-600 bg-surface-pure ring-3 ring-sage-600/15'
          : 'border-transparent bg-oat-low hover:bg-oat-surface',
      ]"
      @click="toggle"
      @keydown="onKeydown"
    >
      <span class="truncate" :class="selectedOption ? 'font-medium text-ink-main' : 'text-ink-subtle'">
        {{ selectedOption ? selectedOption.label : placeholder }}
      </span>
      <ChevronDown
        class="h-4 w-4 shrink-0 text-ink-muted transition-transform duration-200"
        :class="open ? 'rotate-180 text-sage-700' : ''"
      />
    </button>

    <Transition name="menu-pop">
      <ul
        v-if="open"
        role="listbox"
        class="absolute left-0 right-0 z-50 mt-1.5 max-h-64 overflow-y-auto rounded-card border border-line-subtle bg-card-warm p-1.5 shadow-elevated"
      >
        <li
          v-for="(opt, idx) in options"
          :key="String(opt.value)"
          role="option"
          :aria-selected="String(opt.value) === String(modelValue)"
          class="flex cursor-pointer items-center justify-between gap-2 rounded-chip px-3 py-2 text-body-sm transition-colors"
          :class="[
            opt.disabled ? 'cursor-not-allowed opacity-45' : '',
            String(opt.value) === String(modelValue)
              ? 'bg-sage-tint font-semibold text-sage-800'
              : activeIdx === idx
                ? 'bg-oat-low text-ink-main'
                : 'text-ink-main hover:bg-oat-low',
            activeIdx === idx ? 'ring-1 ring-inset ring-sage-600/35' : '',
          ]"
          @mouseenter="activeIdx = idx"
          @click="choose(opt)"
        >
          <div class="min-w-0">
            <div class="truncate" :class="size === 'sm' ? 'text-label' : 'text-body-sm'">{{ opt.label }}</div>
            <div v-if="opt.hint" class="truncate text-caption font-normal text-ink-subtle">{{ opt.hint }}</div>
          </div>
          <Check
            v-if="String(opt.value) === String(modelValue)"
            class="h-4 w-4 shrink-0 text-sage-700"
          />
        </li>
      </ul>
    </Transition>
  </div>
</template>
