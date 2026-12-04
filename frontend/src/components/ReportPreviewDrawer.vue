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

let supportsDisplayTransition;
function canTransitionDisplay() {
  if (supportsDisplayTransition !== undefined) return supportsDisplayTransition;
  if (!window.CSS?.supports?.("transition-behavior", "allow-discrete") || !document.body) {
    supportsDisplayTransition = false;
    return false;
  }
  const probe = document.createElement("div");
  probe.style.cssText = "transition: display 1s allow-discrete !important; display: block;";
  document.body.appendChild(probe);
  getComputedStyle(probe).display;
  probe.style.display = "none";
  supportsDisplayTransition = getComputedStyle(probe).display === "block";
  probe.remove();
  return supportsDisplayTransition;
}

function supportsTopLayerExit() {
  return Boolean(window.CSS?.supports?.("overlay", "auto") && canTransitionDisplay());
}

async function closeWithAnimation(dlg) {
  if (!dlg || !dlg.open) return;
  if (!supportsTopLayerExit()) {
    dlg.setAttribute("data-closing", "");
    const anims = dlg.getAnimations?.({ subtree: true }) || [];
    if (anims.length > 0) {
      await Promise.race([
        Promise.allSettled(anims.map((a) => a.finished)),
        new Promise((resolve) => setTimeout(resolve, 350)),
      ]);
    }
    dlg.removeAttribute("data-closing");
  }
  if (dlg.open) dlg.close();
}

watch(
  () => props.open,
  (isOpen) => {
    const dlg = dialogRef.value;
    if (!dlg) return;
    if (isOpen && !dlg.open) {
      dlg.removeAttribute("data-closing");
      dlg.showModal();
    } else if (!isOpen && dlg.open) {
      closeWithAnimation(dlg);
    }
  }
);

function onDialogClick(event) {
  const dlg = dialogRef.value;
  if (!dlg || "closedBy" in HTMLDialogElement.prototype) return;
  if (event.target !== dlg) return;
  const rect = dlg.getBoundingClientRect();
  const inside =
    rect.top <= event.clientY &&
    event.clientY <= rect.top + rect.height &&
    rect.left <= event.clientX &&
    event.clientX <= rect.left + rect.width;
  if (!inside) {
    emit("close");
  }
}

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
    closedby="any"
    :aria-label="title"
    class="m3-dialog m-auto h-[90vh] w-[94vw] max-w-5xl rounded-[28px] border border-line-warm bg-cream-canvas p-0 text-ink-main shadow-2xl"
    @click="onDialogClick"
    @close="emit('close')"
    @cancel.prevent="emit('close')"
  >
    <div class="flex h-full flex-col overflow-hidden rounded-[28px]">
      <header class="flex flex-wrap items-center justify-between gap-2 border-b border-line-warm bg-card-warm px-5 py-3.5">
        <div>
          <h2 class="text-base font-bold text-ink-main">{{ title }}</h2>
          <p class="text-xs text-ink-muted">支持直接打印或导出标准化 A4 PDF 报告</p>
        </div>
        <div class="flex items-center gap-2">
          <button
            type="button"
            class="m3-pressable inline-flex min-h-10 items-center gap-1.5 rounded-full bg-sage-600 px-4 text-xs font-semibold text-white hover:bg-sage-700"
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
            class="m3-pressable inline-flex min-h-10 items-center gap-1.5 rounded-full border border-line-warm bg-white px-3.5 text-xs font-semibold text-ink-main hover:bg-oat-surface"
          >
            <ExternalLink class="h-3.5 w-3.5" />
            <span>新窗口打开</span>
          </a>
          <button
            type="button"
            aria-label="关闭报告预览"
            class="m3-pressable inline-flex h-10 w-10 items-center justify-center rounded-full bg-oat-surface text-ink-main hover:bg-oat-hover"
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
