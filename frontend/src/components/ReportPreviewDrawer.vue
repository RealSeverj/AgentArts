<script setup>
import { ref, watch } from "vue";
import { X, ExternalLink, Printer } from "lucide-vue-next";
import { useDialogAnimation } from "../composables/useDialogAnimation";
import { useTheme } from "../composables/useTheme";
import OpticalLoader from "./ui/OpticalLoader.vue";
import AppButton from "./ui/AppButton.vue";

const props = defineProps({
  open: {
    type: Boolean,
    default: false,
  },
  url: {
    type: String,
    default: "",
  },
  title: {
    type: String,
    default: "眼健康检查报告",
  },
});

const emit = defineEmits(["close"]);
const dialogRef = ref(null);
const frameRef = ref(null);
const frameLoading = ref(false);
const { seed, scheme } = useTheme();

function syncIframeTheme() {
  try {
    frameRef.value?.contentWindow?.postMessage(
      { type: "retina-theme", seed: seed.value, scheme: scheme.value },
      "*"
    );
  } catch {
    // Ignore cross-origin frames if any
  }
}

watch([seed, scheme], () => {
  if (props.open) syncIframeTheme();
});

function handleFrameLoad() {
  frameLoading.value = false;
  syncIframeTheme();
}

watch(
  () => [props.open, props.url],
  ([isOpen, url]) => {
    if (isOpen && url) {
      frameLoading.value = true;
    } else {
      frameLoading.value = false;
    }
  }
);

const { onDialogBackdropClick } = useDialogAnimation(
  dialogRef,
  () => props.open,
  null,
  () => emit("close")
);

function printReport() {
  try {
    const win = frameRef.value?.contentWindow;
    if (win && typeof win.exportPdf === "function") {
      win.exportPdf();
    } else if (win) {
      win.print();
    }
  } catch {
    if (props.url) window.open(props.url, "_blank", "noopener,noreferrer");
  }
}
</script>

<template>
  <dialog
    ref="dialogRef"
    closedby="any"
    :aria-label="title"
    class="m3-drawer m-0 ml-auto h-dvh max-h-dvh w-full max-w-none border-0 bg-cream-canvas p-0 text-ink-main shadow-2xl sm:w-[min(960px,92vw)] sm:rounded-l-card sm:border-l sm:border-line-warm"
    @click="onDialogBackdropClick"
    @close="emit('close')"
    @cancel.prevent="emit('close')"
  >
    <div class="flex h-full flex-col overflow-hidden sm:rounded-l-card">
      <header class="flex items-center justify-between gap-3 border-b border-line-warm bg-card-warm px-4 py-3 sm:px-5 sm:py-3.5">
        <h2 class="min-w-0 truncate text-title-sm font-semibold text-ink-main">{{ title }}</h2>
        <div class="flex shrink-0 items-center gap-2">
          <AppButton variant="primary" size="sm" @click="printReport">
            <Printer class="h-4 w-4" />
            <span>打印 / 导出 PDF</span>
          </AppButton>
          <AppButton
            v-if="url"
            as="a"
            :href="url"
            target="_blank"
            rel="noopener noreferrer"
            variant="secondary"
            size="sm"
            aria-label="新窗口打开报告"
            title="新窗口打开报告"
          >
            <ExternalLink class="h-4 w-4" />
            <span class="hidden sm:inline">新窗口打开</span>
          </AppButton>
          <AppButton
            variant="ghost"
            size="sm"
            icon-only
            aria-label="关闭报告预览"
            @click="emit('close')"
          >
            <X class="h-5 w-5" />
          </AppButton>
        </div>
      </header>

      <div class="relative flex-1 bg-surface-pure">
        <OpticalLoader
          :visible="frameLoading"
          translucent
          :delay-ms="0"
          label="正在载入标准 A4 报告..."
        />
        <iframe
          v-if="open && url"
          ref="frameRef"
          :src="url"
          :title="title"
          class="h-full w-full border-0"
          @load="handleFrameLoad"
        />
      </div>
    </div>
  </dialog>
</template>
