<script setup>
import { onBeforeUnmount, onMounted, ref } from "vue";
import { useRouter } from "vue-router";
import {
  Stethoscope,
  Camera,
  BookOpen,
  ArrowRight,
  Eye,
} from "lucide-vue-next";
import { getPatientOverview, listPatients } from "../api/portal";
import { appState, setPatientPhone } from "../composables/useAppState";
import AppButton from "../components/ui/AppButton.vue";
import MedicalBackdrop from "../components/landing/MedicalBackdrop.vue";

const router = useRouter();
const phone = ref(appState.patientPhone || "");
const errorMsg = ref("");
const checking = ref(false);
const demoPatients = ref([]);
const backdropRef = ref(null);

// 指针视差：将指针相对位置写入背景层 CSS 变量（-1 ~ 1）
let parallaxFrame = 0;
function onPointerMove(event) {
  if (event.pointerType && event.pointerType !== "mouse") return;
  const el = backdropRef.value?.$el;
  if (!el || parallaxFrame) return;
  const { clientX, clientY } = event;
  parallaxFrame = requestAnimationFrame(() => {
    parallaxFrame = 0;
    const rect = el.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * 2 - 1;
    const py = ((clientY - rect.top) / rect.height) * 2 - 1;
    el.style.setProperty("--px", px.toFixed(3));
    el.style.setProperty("--py", py.toFixed(3));
  });
}

onBeforeUnmount(() => {
  if (parallaxFrame) cancelAnimationFrame(parallaxFrame);
});

const portalEntries = [
  {
    path: "/doctor",
    icon: Stethoscope,
    title: "眼科医生工作站",
    desc: "双图幕帘对照阅片、糖网自动分期与 L0–L4 转诊复核，支持暗色阅片环境与临床会诊追问。",
  },
  {
    path: "/imaging",
    icon: Camera,
    title: "医院眼科拍片室",
    desc: "受检者档案建档、左右眼双目眼底照相采集与院内 PACS 待分析队列同步。",
  },
  {
    path: "/knowledge",
    icon: BookOpen,
    title: "眼科知识库",
    desc: "患者端医学科普与智能问诊，医生端知识问答与条目维护。",
  },
];

const previewStages = [
  { level: "L4", label: "急诊评估", desc: "疑似急性渗出或增殖风险", tone: "bg-rose-soft text-rose-700" },
  { level: "L3", label: "限期复核", desc: "中重度病灶建议专科面诊", tone: "bg-apricot-tint text-apricot-700" },
  { level: "L2", label: "重点关注", desc: "微血管瘤或轻度黄斑提示", tone: "bg-ochre-tint text-ochre-700" },
  { level: "L1", label: "常规随访", desc: "眼底状态平稳，按期复查", tone: "bg-sage-soft text-sage-800" },
];

async function enterPatientSpace(targetPhone = phone.value) {
  const clean = (targetPhone || "").trim();
  if (!/^1[3-9]\d{9}$/.test(clean)) {
    errorMsg.value = "请输入正确的 11 位建档手机号。";
    return;
  }
  phone.value = clean;
  checking.value = true;
  errorMsg.value = "";
  try {
    const overview = await getPatientOverview(clean);
    if (!overview) {
      errorMsg.value = "暂未查到该手机号的健康档案，请先在拍片室建档。";
      return;
    }
    setPatientPhone(clean);
    router.push("/patient");
  } catch {
    errorMsg.value = "无法连接本地健康档案服务，请确认后端已启动。";
  } finally {
    checking.value = false;
  }
}

onMounted(async () => {
  try {
    demoPatients.value = await listPatients();
  } catch {
    demoPatients.value = [];
  }
});
</script>

<template>
  <div class="landing-root relative h-full overflow-hidden bg-surface-pure" @pointermove="onPointerMove">
    <MedicalBackdrop ref="backdropRef" />

    <div class="stable-scroll relative z-10 h-full overflow-y-auto overflow-x-hidden">
    <div class="mx-auto flex min-h-full w-full max-w-[1080px] flex-col justify-between px-6 py-12 sm:px-10 sm:py-16">
      <!-- Top Hero + Patient Access & Clinical Preview -->
      <div class="grid grid-cols-1 items-center gap-12 lg:grid-cols-12 lg:gap-14">
        <!-- Left: Editorial Hero + Direct Patient Lookup -->
        <section aria-label="患者与家属入口" class="landing-intro lg:col-span-7">
          <div class="landing-eyebrow mb-5 inline-flex items-center gap-2 rounded-chip px-3 py-1.5 text-caption font-medium">
            <span class="live-dot" />
            <span>视网膜影像智能辅助筛查 · 分级随访</span>
          </div>
          <h1 class="text-display font-bold text-ink-main">
            清晰的<span class="title-shimmer">眼底洞察</span>，<br />安心的日常陪伴。
          </h1>
          <p class="landing-lede mt-4 max-w-lg text-body text-ink-muted">
            覆盖院内双目眼底采集、辅助分期阅片与个人长期随访。输入医院建档手机号即可查看双眼报告、影像对比或向眼健康管家提问。
          </p>

          <form class="landing-form mt-8 max-w-lg space-y-2.5" @submit.prevent="enterPatientSpace()">
            <label for="landingPhone" class="sr-only">输入医院建档手机号</label>
            <div class="flex flex-col gap-2.5 sm:flex-row">
              <input
                id="landingPhone"
                v-model="phone"
                type="tel"
                autocomplete="tel"
                placeholder="输入 11 位建档手机号"
                class="m3-field tabular-nums sm:flex-1"
                :class="errorMsg ? 'm3-field-error' : ''"
                @input="errorMsg = ''"
              />
              <AppButton
                type="submit"
                variant="primary"
                size="lg"
                :disabled="checking"
              >
                <span>{{ checking ? "核验中..." : "进入个人空间" }}</span>
                <ArrowRight class="h-4 w-4" />
              </AppButton>
            </div>

            <p v-if="errorMsg" role="alert" class="text-label font-medium text-rose-700">
              {{ errorMsg }}
            </p>
          </form>

          <!-- Sample patient quick-pick (clean borderless chips) -->
          <div v-if="demoPatients.length" class="landing-chips mt-6 flex flex-wrap items-center gap-2">
            <span class="mr-1 text-caption text-ink-subtle">示例档案</span>
            <button
              v-for="p in demoPatients"
              :key="p.phone"
              type="button"
              class="m3-pressable tabular-nums inline-flex h-8 items-center gap-1.5 rounded-chip bg-oat-low px-2.5 text-caption font-medium text-ink-main transition-colors hover:bg-oat-surface"
              @click="enterPatientSpace(p.phone)"
            >
              <span>{{ p.name }}</span>
              <span class="text-ink-subtle">{{ p.phone.slice(-4) }}</span>
              <span
                v-if="p.pending_count > 0"
                class="h-1.5 w-1.5 rounded-full bg-apricot-500"
                :title="`${p.pending_count} 张新片待解读`"
              />
            </button>
          </div>
        </section>

        <!-- Right: Hero Focal Specimen (subtle accent glow + two-layer depth ONLY here) -->
        <div class="lg:col-span-5">
          <div class="hero-stage">
            <div class="hero-specimen" aria-label="临床分期体系一览">
              <div class="flex items-center justify-between border-b border-line-subtle px-5 py-3.5">
                <div class="flex items-center gap-2 text-label font-semibold text-ink-main">
                  <Eye class="h-4 w-4 text-sage-600" />
                  <span>双眼随访分期</span>
                </div>
                <span class="tabular-nums text-caption text-ink-subtle">L1 – L4</span>
              </div>

              <ul class="divide-y divide-line-subtle px-5 py-1">
                <li
                  v-for="(row, index) in previewStages"
                  :key="row.level"
                  :style="{ '--row-index': index }"
                  class="preview-row flex items-center justify-between gap-3 py-3"
                >
                  <div class="flex min-w-0 items-center gap-2.5">
                    <span
                      class="inline-flex h-6 w-8 shrink-0 items-center justify-center rounded-chip text-caption font-semibold tabular-nums"
                      :class="[row.tone, row.level === 'L4' ? 'level-alert' : '']"
                    >
                      {{ row.level }}
                    </span>
                    <span class="text-label font-medium text-ink-main">{{ row.label }}</span>
                  </div>
                  <span class="truncate text-caption text-ink-subtle">{{ row.desc }}</span>
                </li>
              </ul>

              <div class="flex items-center justify-between border-t border-line-subtle bg-cream-canvas px-5 py-3 text-caption text-ink-subtle">
                <span>支持左右眼独立阅片与病灶叠加</span>
                <button
                  type="button"
                  class="inline-flex items-center gap-1 font-medium text-ink-main transition-opacity hover:opacity-75"
                  @click="router.push('/doctor')"
                >
                  <span>进入阅片</span>
                  <ArrowRight class="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- Borderless 3-column Role Navigation (replaces 4 heavy bordered cards + icon squares) -->
      <section aria-label="临床与知识库入口" class="mt-14 border-t border-line-subtle pt-10">
        <div class="grid grid-cols-1 gap-8 md:grid-cols-3 md:gap-10">
          <button
            v-for="(entry, index) in portalEntries"
            :key="entry.path"
            type="button"
            :style="{ '--entry-index': index }"
            class="portal-entry group -mx-3 flex flex-col items-start rounded-block p-3 text-left transition-colors hover:bg-oat-low"
            @click="router.push(entry.path)"
          >
            <div class="flex w-full items-center justify-between">
              <div class="flex items-center gap-2 text-body font-semibold text-ink-main">
                <span class="portal-icon">
                  <component :is="entry.icon" class="h-4 w-4 text-ink-muted transition-colors group-hover:text-sage-600" />
                </span>
                <span>{{ entry.title }}</span>
              </div>
              <ArrowRight class="h-4 w-4 text-ink-subtle transition-transform duration-150 group-hover:translate-x-0.5 group-hover:text-ink-main" />
            </div>
            <p class="mt-2.5 text-body-sm leading-relaxed text-ink-muted">
              {{ entry.desc }}
            </p>
          </button>
        </div>
      </section>

      <footer class="mt-12 border-t border-line-subtle pt-5 text-caption text-ink-subtle">
        本系统提供眼底辅助筛查与随访参考，最终诊断与治疗方案请遵从执业眼科医生意见。
      </footer>
    </div>
    </div>
  </div>
</template>

<style scoped>
.hero-stage {
  padding: 24px;
  margin: -24px;
  background: radial-gradient(
    64% 58% at 50% 45%,
    color-mix(in oklab, var(--accent) 11%, transparent),
    transparent 74%
  );
}

.hero-specimen {
  position: relative;
  border-radius: var(--radius-card);
  background-color: var(--surface-elevated);
  box-shadow: var(--shadow-showcase);
  overflow: hidden;
}

/* 顶部状态胶囊 */
.landing-eyebrow {
  color: var(--accent-soft-ink);
  background: color-mix(in oklab, var(--accent-soft) 80%, transparent);
  box-shadow: inset 0 0 0 1px color-mix(in oklab, var(--accent) 18%, transparent);
  backdrop-filter: blur(6px);
}

.live-dot {
  position: relative;
  width: 7px;
  height: 7px;
  border-radius: 9999px;
  background: var(--accent);
}

.live-dot::after {
  content: "";
  position: absolute;
  inset: 0;
  border-radius: inherit;
  background: var(--accent);
  opacity: 0;
}

/* 标题强调词 */
.title-shimmer {
  background-image: linear-gradient(
    100deg,
    var(--accent) 0%,
    color-mix(in oklab, var(--accent) 55%, oklch(0.68 0.12 215)) 40%,
    var(--accent) 60%,
    var(--accent) 100%
  );
  background-size: 220% 100%;
  background-position: 100% 0;
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}

.portal-entry {
  position: relative;
}

.portal-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border-radius: 9999px;
  background: color-mix(in oklab, var(--accent) 8%, transparent);
  transition: background-color 200ms var(--ease-m3), transform 260ms var(--ease-emphasized);
}

.portal-entry:hover .portal-icon,
.portal-entry:focus-visible .portal-icon {
  background: color-mix(in oklab, var(--accent) 16%, transparent);
  transform: scale(1.08);
}

.portal-entry::after {
  content: "";
  position: absolute;
  left: 12px;
  right: 12px;
  bottom: 4px;
  height: 2px;
  border-radius: 9999px;
  background: linear-gradient(90deg, var(--accent), transparent);
  transform: scaleX(0);
  transform-origin: left;
  transition: transform 320ms var(--ease-emphasized);
}

.portal-entry:hover::after,
.portal-entry:focus-visible::after {
  transform: scaleX(1);
}

@media (prefers-reduced-motion: no-preference) {
  .landing-eyebrow {
    animation: landing-enter 420ms var(--ease-emphasized) backwards;
  }

  .landing-intro h1 {
    animation: landing-enter 480ms var(--ease-emphasized) 60ms backwards;
  }

  .landing-lede {
    animation: landing-enter 480ms var(--ease-emphasized) 120ms backwards;
  }

  .landing-form {
    animation: landing-enter 480ms var(--ease-emphasized) 180ms backwards;
  }

  .landing-chips {
    animation: landing-enter 480ms var(--ease-emphasized) 240ms backwards;
  }

  .live-dot::after {
    animation: live-ping 1.8s var(--ease-m3) infinite;
  }

  .title-shimmer {
    animation: title-shimmer 5.5s ease-in-out 600ms infinite;
  }

  .hero-specimen {
    animation: landing-enter 460ms var(--ease-emphasized) 70ms backwards;
  }

  .preview-row {
    animation: landing-enter 300ms var(--ease-emphasized) backwards;
    animation-delay: calc(140ms + var(--row-index) * 55ms);
  }

  .hero-specimen::after {
    content: "";
    position: absolute;
    inset: 0;
    pointer-events: none;
    background: linear-gradient(
      112deg,
      transparent 29%,
      color-mix(in oklab, var(--accent) 15%, transparent) 50%,
      transparent 71%
    );
    animation: specimen-sweep 1.25s var(--ease-m3) 260ms both;
  }

  .level-alert {
    animation: level-pulse 2.6s var(--ease-m3) 900ms infinite;
  }

  .portal-entry {
    animation: landing-enter 460ms var(--ease-emphasized) backwards;
    animation-delay: calc(320ms + var(--entry-index) * 80ms);
  }

  .portal-entry {
    transition: background-color 180ms var(--ease-m3), transform 180ms var(--ease-m3);
  }

  .portal-entry:focus-visible {
    transform: translateY(-3px);
  }

  @media (hover: hover) {
    .portal-entry:hover {
      transform: translateY(-3px);
    }
  }
}

@keyframes live-ping {
  0% {
    opacity: 0.6;
    transform: scale(1);
  }
  80%, 100% {
    opacity: 0;
    transform: scale(2.6);
  }
}

@keyframes title-shimmer {
  0% {
    background-position: 100% 0;
  }
  55%, 100% {
    background-position: -20% 0;
  }
}

@keyframes landing-enter {
  from {
    opacity: 0;
    transform: translateY(10px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

@keyframes specimen-sweep {
  0% {
    opacity: 0;
    transform: translateX(-100%);
  }
  20%, 78% {
    opacity: 1;
  }
  100% {
    opacity: 0;
    transform: translateX(100%);
  }
}

@keyframes level-pulse {
  0% {
    box-shadow: 0 0 0 0 color-mix(in oklab, var(--rose-600) 40%, transparent);
  }
  70%, 100% {
    box-shadow: 0 0 0 6px color-mix(in oklab, var(--rose-600) 0%, transparent);
  }
}
</style>
