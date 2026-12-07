<script setup>
import { computed, ref, watch } from "vue";
import { Columns2, Image as ImageIcon, Layers, SlidersHorizontal, ZoomIn } from "lucide-vue-next";
import { LESION_SWATCH_CLASS } from "../utils/levelTone";

const props = defineProps({
  originalUrl: {
    type: String,
    default: "",
  },
  overlayUrl: {
    type: String,
    default: "",
  },
  hasOverlay: {
    type: Boolean,
    default: false,
  },
  title: {
    type: String,
    default: "眼底影像检视",
  },
  subtitle: {
    type: String,
    default: "",
  },
  legend: {
    type: Array,
    default: () => [],
  },
  defaultMode: {
    type: String,
    default: "curtain", // curtain | split | original | overlay
  },
  size: {
    type: String,
    default: "lg", // lg | md
  },
  compactRadius: {
    type: Boolean,
    default: false,
  },
});

const mode = ref(props.hasOverlay ? props.defaultMode : "original");
const splitPercent = ref(50);
const zoomScale = ref(1);
const zoomOrigin = ref("50% 50%");
const stageRef = ref(null);
const dragging = ref(false);

watch(
  () => [props.hasOverlay, props.originalUrl],
  ([hasOv]) => {
    if (!hasOv) {
      mode.value = "original";
    } else if (mode.value === "original") {
      mode.value = props.defaultMode || "curtain";
    }
    zoomScale.value = 1;
    zoomOrigin.value = "50% 50%";
    splitPercent.value = 50;
  }
);

const availableModes = computed(() => {
  if (!props.hasOverlay || !props.overlayUrl) {
    return [{ id: "original", label: "眼底原图", icon: ImageIcon }];
  }
  return [
    { id: "curtain", label: "幕帘对比", icon: SlidersHorizontal },
    { id: "split", label: "双图并排", icon: Columns2 },
    { id: "original", label: "原图", icon: ImageIcon },
    { id: "overlay", label: "病灶热区", icon: Layers },
  ];
});

const stageMaxHeightClass = computed(() =>
  props.size === "md" ? "max-h-[400px]" : "max-h-[min(62vh,600px)]"
);

const splitMaxHeightClass = computed(() =>
  props.size === "md" ? "max-h-[340px]" : "max-h-[min(52vh,500px)]"
);

const zoomStyle = computed(() => ({
  transform: `scale(${zoomScale.value})`,
  transformOrigin: zoomScale.value > 1 ? zoomOrigin.value : "50% 50%",
}));

function updateZoomOriginFromEvent(event) {
  if (zoomScale.value <= 1) return;
  const rect = event.currentTarget?.getBoundingClientRect?.();
  if (!rect?.width || !rect?.height) return;
  const x = Math.min(100, Math.max(0, ((event.clientX - rect.left) / rect.width) * 100));
  const y = Math.min(100, Math.max(0, ((event.clientY - rect.top) / rect.height) * 100));
  zoomOrigin.value = `${x.toFixed(1)}% ${y.toFixed(1)}%`;
}

function updateSplitFromClientX(clientX) {
  const el = stageRef.value;
  if (!el) return;
  const rect = el.getBoundingClientRect();
  if (!rect.width) return;
  const pct = ((clientX - rect.left) / rect.width) * 100;
  splitPercent.value = Math.min(96, Math.max(4, Math.round(pct * 10) / 10));
}

function onPointerDown(event) {
  dragging.value = true;
  event.currentTarget.setPointerCapture?.(event.pointerId);
  updateSplitFromClientX(event.clientX);
}

function onPointerMove(event) {
  if (dragging.value) {
    updateSplitFromClientX(event.clientX);
    return;
  }
  updateZoomOriginFromEvent(event);
}

function onPointerUp(event) {
  dragging.value = false;
  event.currentTarget.releasePointerCapture?.(event.pointerId);
}

function onSliderKeydown(event) {
  const step = event.shiftKey ? 10 : 3;
  if (event.key === "ArrowLeft") {
    event.preventDefault();
    splitPercent.value = Math.max(4, splitPercent.value - step);
  } else if (event.key === "ArrowRight") {
    event.preventDefault();
    splitPercent.value = Math.min(96, splitPercent.value + step);
  }
}

function cycleZoom() {
  zoomScale.value = zoomScale.value === 1 ? 1.5 : zoomScale.value === 1.5 ? 2 : 1;
  if (zoomScale.value === 1) {
    zoomOrigin.value = "50% 50%";
  }
}

function swatchClass(code) {
  return LESION_SWATCH_CLASS[code] || "bg-apricot-500";
}
</script>

<template>
  <section
    class="overflow-hidden bg-night-stage text-white ring-1 ring-black/10 shadow-soft"
    :class="compactRadius ? 'rounded-card-compact' : 'rounded-card'"
  >
    <!-- Toolbar -->
    <div class="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 px-5 py-3">
      <div class="flex flex-wrap items-center gap-2 text-label font-semibold text-stone-200">
        <span>{{ title }}</span>
        <span v-if="subtitle" class="tabular-nums text-caption font-normal text-stone-400">· {{ subtitle }}</span>
      </div>

      <div class="flex flex-wrap items-center gap-2">
        <button
          type="button"
          class="m3-pressable inline-flex min-h-8 items-center gap-1.5 rounded-full bg-white/10 px-3 py-1 text-caption font-medium text-stone-200 transition-colors hover:bg-white/20"
          :title="`切换放大倍率（当前 ${zoomScale}x）`"
          @click="cycleZoom"
        >
          <ZoomIn class="h-3.5 w-3.5 text-sage-soft" />
          <span class="tabular-nums">{{ zoomScale }}x</span>
        </button>

        <div class="inline-flex flex-wrap rounded-full bg-white/10 p-0.5 text-caption">
          <button
            v-for="m in availableModes"
            :key="m.id"
            type="button"
            class="m3-pressable inline-flex min-h-7 items-center gap-1 rounded-full px-3 py-1 transition-all"
            :class="
              mode === m.id
                ? m.id === 'overlay'
                  ? 'bg-apricot-600 font-semibold text-white'
                  : 'bg-sage-600 font-semibold text-accent-ink'
                : 'text-stone-300 hover:bg-white/10 hover:text-white'
            "
            @click="mode = m.id"
          >
            <component :is="m.icon" class="h-3.5 w-3.5" />
            <span>{{ m.label }}</span>
          </button>
        </div>
      </div>
    </div>

    <!-- Image Stage -->
    <div class="p-4 sm:p-5">
      <!-- Mode 1: Interactive Curtain Wipe Comparator -->
      <div v-if="mode === 'curtain' && hasOverlay && overlayUrl" class="flex flex-col items-center">
        <div
          ref="stageRef"
          class="relative mx-auto inline-block select-none overflow-hidden rounded-block bg-black touch-none"
          :class="stageMaxHeightClass"
          @pointerdown="onPointerDown"
          @pointermove="onPointerMove"
          @pointerup="onPointerUp"
          @pointercancel="onPointerUp"
        >
          <!-- Base layer: Overlay -->
          <img
            :src="overlayUrl"
            alt="四类病灶候选热区叠加图"
            draggable="false"
            class="block w-auto object-contain transition-transform duration-150 ease-out"
            :class="stageMaxHeightClass"
            :style="zoomStyle"
          />

          <!-- Top layer: Clipped Original -->
          <img
            :src="originalUrl"
            alt="眼底原图"
            draggable="false"
            class="pointer-events-none absolute inset-0 h-full w-full object-contain transition-transform duration-150 ease-out"
            :style="{
              clipPath: `inset(0 ${100 - splitPercent}% 0 0)`,
              ...zoomStyle,
            }"
          />

          <!-- Subtle Corner Tags (auto fade when curtain approaches edges) -->
          <span
            class="pointer-events-none absolute top-3 left-3 rounded-full bg-black/65 px-2.5 py-0.5 text-caption font-medium text-stone-100 backdrop-blur-xs transition-opacity duration-200"
            :class="splitPercent < 18 ? 'opacity-20' : 'opacity-100'"
          >
            原图
          </span>
          <span
            class="pointer-events-none absolute top-3 right-3 rounded-full bg-apricot-700/85 px-2.5 py-0.5 text-caption font-medium text-white backdrop-blur-xs transition-opacity duration-200"
            :class="splitPercent > 82 ? 'opacity-20' : 'opacity-100'"
          >
            病灶热区
          </span>

          <!-- Curtain Divider & Tactile Handle -->
          <div
            role="slider"
            tabindex="0"
            aria-label="左右拖动对比眼底原图与病灶热区"
            aria-valuemin="4"
            aria-valuemax="96"
            :aria-valuenow="Math.round(splitPercent)"
            class="absolute inset-y-0 z-10 w-0.5 -translate-x-1/2 cursor-ew-resize bg-white/90 shadow-lg"
            :style="{ left: `${splitPercent}%` }"
            @keydown="onSliderKeydown"
          >
            <div class="absolute top-1/2 left-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-white/60 bg-sage-700/90 text-accent-ink shadow-lg backdrop-blur-md">
              <SlidersHorizontal class="h-4 w-4" />
            </div>
          </div>
        </div>
      </div>

      <!-- Mode 2: Side-by-Side Split -->
      <div
        v-else-if="mode === 'split' && hasOverlay && overlayUrl"
        class="grid grid-cols-1 gap-4 md:grid-cols-2"
      >
        <figure
          class="overflow-hidden rounded-block bg-black/50 p-2 text-center"
          @pointermove="updateZoomOriginFromEvent"
        >
          <img
            :src="originalUrl"
            alt="眼底原图"
            class="mx-auto rounded-chip object-contain transition-transform duration-150 ease-out"
            :class="splitMaxHeightClass"
            :style="zoomStyle"
          />
          <figcaption class="mt-2 text-caption text-stone-400">眼底原图</figcaption>
        </figure>
        <figure
          class="overflow-hidden rounded-block bg-black/50 p-2 text-center"
          @pointermove="updateZoomOriginFromEvent"
        >
          <img
            :src="overlayUrl"
            alt="四类病灶候选热区叠加图"
            class="mx-auto rounded-chip object-contain transition-transform duration-150 ease-out"
            :class="splitMaxHeightClass"
            :style="zoomStyle"
          />
          <figcaption class="mt-2 text-caption text-stone-400">四类病灶候选热区叠加图</figcaption>
        </figure>
      </div>

      <!-- Mode 3 / 4: Single View -->
      <div
        v-else
        class="overflow-hidden rounded-block bg-black/40 p-2 text-center"
        @pointermove="updateZoomOriginFromEvent"
      >
        <img
          :src="mode === 'overlay' && hasOverlay && overlayUrl ? overlayUrl : originalUrl"
          :alt="mode === 'overlay' ? '病灶候选热区图' : '眼底检查原图'"
          class="mx-auto rounded-chip object-contain transition-transform duration-150 ease-out"
          :class="stageMaxHeightClass"
          :style="zoomStyle"
        />
      </div>

      <!-- Lesion Legend -->
      <div
        v-if="legend?.length"
        class="mt-3.5 flex flex-wrap items-center justify-center gap-2 border-t border-white/10 pt-3"
      >
        <span
          v-for="lg in legend"
          :key="lg.code || lg.name"
          class="inline-flex items-center gap-1.5 rounded-full bg-white/10 px-2.5 py-0.5 text-caption font-medium text-stone-200"
        >
          <span
            class="h-2 w-2 shrink-0 rounded-full ring-1 ring-white/30"
            :class="lg.color ? '' : swatchClass(lg.code)"
            :style="lg.color ? { backgroundColor: lg.color } : undefined"
            aria-hidden="true"
          />
          <span>{{ lg.name }}</span>
        </span>
      </div>
    </div>
  </section>
</template>
