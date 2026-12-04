<script setup>
import { computed, reactive, ref, watch } from "vue";
import { X, Grid3x3, Droplets, RotateCcw, Sparkles, CheckCircle2 } from "lucide-vue-next";

const props = defineProps({
  open: {
    type: Boolean,
    default: false,
  },
  initialTool: {
    type: String,
    default: "amsler", // amsler | dryeye
  },
  initialEye: {
    type: String,
    default: "left",
  },
});

const emit = defineEmits(["close", "submit-check"]);

const dialogRef = ref(null);
const activeTool = ref(props.initialTool); // amsler | dryeye

// Tool 1: Amsler Grid (16 x 16 cells)
const GRID_N = 16;
const amslerEye = ref(props.initialEye);
const amslerDark = ref(false);
const markedCells = reactive(new Set());
const isPainting = ref(false);
const paintMode = ref("mark"); // mark | unmark

// Tool 2: 5-item OSDI-mini Dry Eye & Visual Fatigue Assessment
const dryQuestions = [
  { id: "dry", text: "眼睛是否经常觉得干涩、有沙砾感或异物感？" },
  { id: "strain", text: "连续看手机/电脑 30 分钟后，是否容易酸胀或短暂模糊？" },
  { id: "light", text: "迎风吹或看到强光时，是否觉得刺眼、流泪或不适？" },
  { id: "morning", text: "晨起或傍晚时，眼角是否容易有粘连感或分泌物偏多？" },
  { id: "relief", text: "闭目休息一会后，眼睛的不适感是否仍难完全消退？" },
];
const dryScores = reactive({ dry: 0, strain: 0, light: 0, morning: 0, relief: 0 });
const scoreOptions = [
  { val: 0, label: "几乎没有" },
  { val: 1, label: "偶尔" },
  { val: 2, label: "经常" },
  { val: 3, label: "持续" },
];

watch(
  () => props.open,
  (isOpen) => {
    const dlg = dialogRef.value;
    if (!dlg) return;
    if (isOpen) {
      activeTool.value = props.initialTool || "amsler";
      amslerEye.value = props.initialEye || "left";
      if (!dlg.open) {
        dlg.removeAttribute("data-closing");
        dlg.showModal();
      }
    } else if (dlg.open) {
      dlg.close();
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
  if (!inside) emit("close");
}

function cellIndexList() {
  return Array.from({ length: GRID_N * GRID_N }, (_, i) => i);
}

function toggleCell(idx, forceMode = null) {
  const mode = forceMode || (markedCells.has(idx) ? "unmark" : "mark");
  if (mode === "mark") {
    markedCells.add(idx);
  } else {
    markedCells.delete(idx);
  }
}

function startPaint(idx) {
  isPainting.value = true;
  paintMode.value = markedCells.has(idx) ? "unmark" : "mark";
  toggleCell(idx, paintMode.value);
}

function hoverPaint(idx) {
  if (!isPainting.value) return;
  toggleCell(idx, paintMode.value);
}

function stopPaint() {
  isPainting.value = false;
}

function clearAmsler() {
  markedCells.clear();
}

const amslerRegions = computed(() => {
  if (markedCells.size === 0) return [];
  const zones = new Set();
  for (const idx of markedCells) {
    const row = Math.floor(idx / GRID_N);
    const col = idx % GRID_N;
    if (row >= 6 && row <= 9 && col >= 6 && col <= 9) {
      zones.add("中心注视区");
    } else {
      const v = row < GRID_N / 2 ? "上方" : "下方";
      const h = col < GRID_N / 2 ? "左侧" : "右侧";
      zones.add(`${h}${v}`);
    }
  }
  return Array.from(zones);
});

const dryTotal = computed(() =>
  Object.values(dryScores).reduce((sum, v) => sum + Number(v || 0), 0)
);

const dryEvaluation = computed(() => {
  const s = dryTotal.value;
  if (s <= 3) {
    return {
      level: "舒适平稳",
      tone: "bg-sage-tint text-sage-800 border-[#c9dec9]",
      hint: "眼表与调节状态整体平稳，继续保持用眼 40 分钟远眺休息的好习惯即可。",
    };
  }
  if (s <= 8) {
    return {
      level: "轻度视疲劳 / 泪膜波动",
      tone: "bg-apricot-tint text-apricot-700 border-apricot-soft",
      hint: "存在轻度干眼或用眼疲劳倾向，建议减少关灯看屏、适当热敷眼睑，必要时咨询医生选用无防腐剂人工泪液。",
    };
  }
  return {
    level: "中重度干眼倾向关注",
    tone: "bg-[#FDECEB] text-[#9E2A2B] border-[#F6C8C5]",
    hint: "干眼与眼表刺激症状较明显，建议门诊加做泪液分泌试验（Schirmer）及睑板腺红外成像排查。",
  };
});

function submitAmslerToAgent() {
  const eyeCn = amslerEye.value === "left" ? "左眼" : "右眼";
  let query;
  if (markedCells.size === 0) {
    query = `我刚刚完成了${eyeCn}阿姆斯勒方格表自测，注视中心点时四周网格线条均笔直清晰，没有发弯或黑影遮挡，请结合我的眼底检查档案给我一些日常护眼建议。`;
  } else {
    const zoneText = amslerRegions.value.join("、");
    query = `我刚刚完成了${eyeCn}阿姆斯勒方格表自测，标记出在${zoneText}（共 ${markedCells.size} 处网格）看线条有些发弯或发暗，请问这需要做哪些进一步检查（如黄斑 OCT）？请结合我的档案解读一下。`;
  }
  emit("submit-check", {
    action: markedCells.size > 0 ? "symptom" : "education",
    eye: amslerEye.value,
    query,
  });
  emit("close");
}

function submitDryEyeToAgent() {
  const details = dryQuestions
    .map((q) => `${q.text.replace(/[？?]/g, "")}=${scoreOptions[dryScores[q.id]]?.label}`)
    .join("；");
  const query = `我刚做了干眼与视疲劳 5 维快速自评，总分 ${dryTotal.value}/15 分（评估：${dryEvaluation.value.level}），具体情况：${details}。请结合我的档案给些眼科排查建议与日常护眼方法。`;
  emit("submit-check", {
    action: "symptom",
    eye: "auto",
    query,
  });
  emit("close");
}
</script>

<template>
  <dialog
    ref="dialogRef"
    closedby="any"
    aria-label="居家视功能互动自测舱"
    class="m3-dialog m-auto max-h-[92vh] w-[94vw] max-w-2xl overflow-hidden rounded-[30px] border border-line-warm bg-cream-canvas p-0 text-ink-main shadow-2xl"
    @click="onDialogClick"
    @close="emit('close')"
    @cancel.prevent="emit('close')"
    @pointerup="stopPaint"
  >
    <div class="flex max-h-[92vh] flex-col">
      <!-- Header -->
      <header class="flex items-center justify-between gap-3 border-b border-line-warm bg-card-warm px-5 py-3.5">
        <div>
          <h2 class="text-base font-bold text-ink-main">居家视功能互动自测舱</h2>
          <p class="text-[11px] text-ink-muted">涵盖黄斑变形筛查与眼表干眼自评，结果可一键交由健康管家综合解读</p>
        </div>
        <button
          type="button"
          aria-label="关闭自测窗口"
          class="m3-pressable inline-flex h-9 w-9 items-center justify-center rounded-full bg-oat-low text-ink-main hover:bg-oat-hover"
          @click="emit('close')"
        >
          <X class="h-4 w-4" />
        </button>
      </header>

      <!-- Tool Switcher Pill -->
      <div class="border-b border-line-subtle bg-oat-low/65 px-5 py-2.5">
        <div class="relative mx-auto grid max-w-md grid-cols-2 rounded-full bg-card-warm p-1 shadow-2xs">
          <span
            aria-hidden="true"
            class="pointer-events-none absolute top-1 bottom-1 left-1 w-[calc(50%-4px)] rounded-full bg-sage-600 shadow-xs transition-transform duration-250 ease-[cubic-bezier(0.2,0,0,1)]"
            :style="{ transform: activeTool === 'dryeye' ? 'translateX(100%)' : 'translateX(0%)' }"
          />
          <button
            type="button"
            class="relative z-10 inline-flex min-h-8 items-center justify-center gap-1.5 rounded-full text-xs font-bold transition-colors"
            :class="activeTool === 'amsler' ? 'text-white' : 'text-ink-muted hover:text-ink-main'"
            @click="activeTool = 'amsler'"
          >
            <Grid3x3 class="h-3.5 w-3.5" />
            <span>黄斑阿姆斯勒方格表</span>
          </button>
          <button
            type="button"
            class="relative z-10 inline-flex min-h-8 items-center justify-center gap-1.5 rounded-full text-xs font-bold transition-colors"
            :class="activeTool === 'dryeye' ? 'text-white' : 'text-ink-muted hover:text-ink-main'"
            @click="activeTool = 'dryeye'"
          >
            <Droplets class="h-3.5 w-3.5" />
            <span>干眼与视疲劳自评</span>
          </button>
        </div>
      </div>

      <!-- Body -->
      <div class="stable-scroll flex-1 overflow-y-auto p-5">
        <!-- TOOL 1: AMSLER GRID -->
        <div v-if="activeTool === 'amsler'" class="space-y-4">
          <div class="flex flex-wrap items-center justify-between gap-2 rounded-2xl bg-card-warm px-4 py-3 text-xs border border-line-subtle">
            <div class="inline-flex rounded-full bg-oat-low p-0.5">
              <button
                type="button"
                class="rounded-full px-3 py-1 font-semibold transition-colors"
                :class="amslerEye === 'left' ? 'bg-sage-600 text-white' : 'text-ink-muted'"
                @click="amslerEye = 'left'"
              >
                测左眼（请遮住右眼）
              </button>
              <button
                type="button"
                class="rounded-full px-3 py-1 font-semibold transition-colors"
                :class="amslerEye === 'right' ? 'bg-sage-600 text-white' : 'text-ink-muted'"
                @click="amslerEye = 'right'"
              >
                测右眼（请遮住左眼）
              </button>
            </div>

            <div class="flex items-center gap-2">
              <button
                type="button"
                class="rounded-full border border-line-warm bg-oat-low px-3 py-1 font-medium text-ink-main hover:bg-oat-surface"
                @click="amslerDark = !amslerDark"
              >
                {{ amslerDark ? "切换白底黑线" : "切换暗室亮线" }}
              </button>
              <button
                type="button"
                class="inline-flex items-center gap-1 rounded-full border border-line-warm bg-white px-3 py-1 font-medium text-ink-muted hover:bg-oat-low"
                @click="clearAmsler"
              >
                <RotateCcw class="h-3 w-3" />
                <span>清空</span>
              </button>
            </div>
          </div>

          <p class="text-center text-xs leading-relaxed text-ink-muted">
            请佩戴日常阅读眼镜，距屏幕约 30 厘米，单眼紧盯中央圆点。若余光看到方格有<strong class="text-ink-main">弯曲、波浪、缺损或发暗</strong>，请直接点击或涂抹对应格子。
          </p>

          <!-- Interactive 16x16 Amsler Grid -->
          <div class="flex justify-center">
            <div
              class="relative grid aspect-square w-full max-w-[320px] select-none grid-cols-16 overflow-hidden rounded-2xl border-2 touch-none"
              :class="amslerDark ? 'border-stone-600 bg-[#181715]' : 'border-[#8b8378] bg-[#fffdf9]'"
              @pointerleave="stopPaint"
            >
              <button
                v-for="idx in cellIndexList()"
                :key="idx"
                type="button"
                :aria-label="`网格第 ${Math.floor(idx / GRID_N) + 1} 行第 ${(idx % GRID_N) + 1} 列`"
                class="border-[0.5px] transition-colors"
                :class="[
                  amslerDark ? 'border-stone-600/80' : 'border-stone-400/75',
                  markedCells.has(idx)
                    ? 'bg-apricot-500/65'
                    : 'hover:bg-sage-500/15',
                ]"
                @pointerdown.prevent="startPaint(idx)"
                @pointerenter="hoverPaint(idx)"
              />

              <!-- Center Fixation Dot -->
              <span
                aria-hidden="true"
                class="pointer-events-none absolute top-1/2 left-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2"
                :class="amslerDark ? 'bg-apricot-500 ring-white' : 'bg-ink-main ring-white'"
              />
            </div>
          </div>

          <div class="rounded-2xl border border-line-subtle bg-card-warm px-4 py-3 text-xs">
            <div v-if="markedCells.size === 0" class="flex items-center gap-2 text-sage-800">
              <CheckCircle2 class="h-4 w-4 text-sage-600" />
              <span>当前未标记变形或暗点区域（若线条全部笔直清晰，可直接点击下方提交留存基线）。</span>
            </div>
            <div v-else class="text-apricot-700 font-semibold">
              已标记 {{ markedCells.size }} 处异常网格，主要位于：{{ amslerRegions.join("、") }}
            </div>
          </div>

          <button
            type="button"
            class="m3-pressable flex min-h-11 w-full items-center justify-center gap-2 rounded-2xl bg-sage-600 px-5 text-sm font-bold text-white hover:bg-sage-700"
            @click="submitAmslerToAgent"
          >
            <Sparkles class="h-4 w-4" />
            <span>请眼健康管家结合档案解读自测结果</span>
          </button>
        </div>

        <!-- TOOL 2: DRY EYE & VISUAL FATIGUE -->
        <div v-else class="space-y-4">
          <div class="space-y-3">
            <div
              v-for="(q, qIdx) in dryQuestions"
              :key="q.id"
              class="rounded-2xl border border-line-subtle bg-card-warm p-4"
            >
              <p class="text-xs font-bold text-ink-main">{{ qIdx + 1 }}. {{ q.text }}</p>
              <div class="mt-2.5 grid grid-cols-4 gap-2">
                <button
                  v-for="opt in scoreOptions"
                  :key="opt.val"
                  type="button"
                  class="m3-pressable rounded-xl border py-1.5 text-xs font-semibold transition-all"
                  :class="
                    dryScores[q.id] === opt.val
                      ? 'border-sage-600 bg-sage-600 text-white shadow-2xs'
                      : 'border-line-warm bg-oat-low text-ink-muted hover:bg-oat-surface hover:text-ink-main'
                  "
                  @click="dryScores[q.id] = opt.val"
                >
                  {{ opt.label }}
                </button>
              </div>
            </div>
          </div>

          <div class="rounded-2xl border p-4 text-xs" :class="dryEvaluation.tone">
            <div class="flex items-center justify-between font-bold">
              <span>评估倾向：{{ dryEvaluation.level }}</span>
              <span class="tabular-nums">{{ dryTotal }} / 15 分</span>
            </div>
            <p class="mt-1.5 leading-relaxed">{{ dryEvaluation.hint }}</p>
          </div>

          <button
            type="button"
            class="m3-pressable flex min-h-11 w-full items-center justify-center gap-2 rounded-2xl bg-sage-600 px-5 text-sm font-bold text-white hover:bg-sage-700"
            @click="submitDryEyeToAgent"
          >
            <Sparkles class="h-4 w-4" />
            <span>请眼健康管家定制护眼与排查建议</span>
          </button>
        </div>
      </div>
    </div>
  </dialog>
</template>
