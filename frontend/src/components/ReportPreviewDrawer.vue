<script setup>
import { ref, watch } from "vue";
import { X, ExternalLink, Printer } from "lucide-vue-next";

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

watch(
  () => props.open,
  (isOpen) => {
    const dlg = dialogRef.value;
    if (!dlg) return;
    if (isOpen && !dlg.open) {
      dlg.showModal();
    } else if (!isOpen && dlg.open) {
      dlg.close();
    }
  }
);

function printReport() {
  try {
    frameRef.value?.contentWindow?.print();
  } catch {
    if (props.url) window.open(props.url, "_blank", "noopener,noreferrer");
  }
}
</script>

<template>
  <dialog
    ref="dialogRef"
    :aria-label="title"
    class="m-auto h-[90vh] w-[94vw] max-w-5xl rounded-3xl border border-line-warm bg-cream-canvas p-0 text-ink-main shadow-2xl backdrop:bg-ink-main/40 backdrop:backdrop-blur-xs"
    @close="emit('close')"
    @cancel.prevent="emit('close')"
  >
    <div class="flex h-full flex-col">
      <header class="flex flex-wrap items-center justify-between gap-2 border-b border-line-warm bg-card-warm px-5 py-3.5">
        <div>
          <h2 class="text-base font-bold text-ink-main">{{ title }}</h2>
          <p class="text-xs text-ink-muted">支持直接打印或导出标准化 A4 PDF 报告</p>
        </div>
        <div class="flex items-center gap-2">
          <button
            type="button"
            class="inline-flex min-h-10 items-center gap-1.5 rounded-full bg-sage-600 px-4 text-xs font-semibold text-white hover:bg-sage-700"
            @click="printReport"
          >
            <Printer class="h-4 w-4" />
            <span>打印 / 导出 PDF</span>
          </button>
          <a
            v-if="url"
            :href="url"
            target="_blank"
            rel="noopener noreferrer"
            class="inline-flex min-h-10 items-center gap-1.5 rounded-full border border-line-warm bg-white px-3.5 text-xs font-semibold text-ink-main hover:bg-oat-surface"
          >
            <ExternalLink class="h-3.5 w-3.5" />
            <span>新窗口打开</span>
          </a>
          <button
            type="button"
            aria-label="关闭报告预览"
            class="inline-flex h-10 w-10 items-center justify-center rounded-full bg-oat-surface text-ink-main hover:bg-oat-hover"
            @click="emit('close')"
          >
            <X class="h-5 w-5" />
          </button>
        </div>
      </header>

      <div class="flex-1 bg-white">
        <iframe
          v-if="open && url"
          ref="frameRef"
          :src="url"
          :title="title"
          class="h-full w-full border-0"
        />
      </div>
    </div>
  </dialog>
</template>
