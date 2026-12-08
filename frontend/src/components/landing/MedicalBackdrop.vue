<script setup>
import {
  Activity,
  Dna,
  HeartPulse,
  Microscope,
  Pill,
  Plus,
  ScanEye,
  Stethoscope,
  Syringe,
} from "lucide-vue-next";

// 心电图波形：基线 y=60，每 300 单位一个 PQRST 周期
function buildEcgPath(beats = 4, period = 300) {
  let d = "M0 60";
  for (let i = 0; i < beats; i += 1) {
    const x = i * period;
    d += ` L${x + 80} 60`;
    d += ` Q${x + 95} 48 ${x + 110} 60`; // P 波
    d += ` L${x + 132} 60`;
    d += ` L${x + 140} 68`; // Q
    d += ` L${x + 150} 12`; // R
    d += ` L${x + 160} 88`; // S
    d += ` L${x + 168} 60`;
    d += ` L${x + 196} 60`;
    d += ` Q${x + 220} 40 ${x + 244} 60`; // T 波
    d += ` L${x + period} 60`;
  }
  return d;
}

const ecgPath = buildEcgPath();

// 眼底血管：自视盘向颞侧上下血管弓与鼻侧分支走行
const vessels = [
  { d: "M392 268 C 340 196, 252 168, 150 192", w: 3.2 },
  { d: "M392 312 C 340 392, 252 420, 150 400", w: 3.2 },
  { d: "M384 274 C 330 214, 262 194, 176 214 C 140 222, 110 238, 82 262", w: 2 },
  { d: "M384 306 C 330 370, 262 392, 176 378 C 140 370, 110 352, 82 330", w: 2 },
  { d: "M300 200 C 272 152, 236 122, 186 98", w: 1.6 },
  { d: "M300 394 C 272 442, 236 472, 186 498", w: 1.6 },
  { d: "M238 182 C 214 206, 186 222, 120 236", w: 1.2 },
  { d: "M238 412 C 214 388, 186 372, 120 360", w: 1.2 },
  { d: "M412 274 C 452 226, 492 196, 544 176", w: 2.4 },
  { d: "M412 308 C 456 354, 492 384, 544 414", w: 2.4 },
  { d: "M424 290 C 470 292, 512 286, 556 292", w: 1.4 },
  { d: "M470 214 C 482 170, 500 138, 520 110", w: 1.2 },
  { d: "M470 378 C 482 422, 500 454, 520 484", w: 1.2 },
];

// 漂浮医学图标
const floaters = [
  { icon: Plus, top: "12%", left: "6%", size: 30, dur: 14, delay: 0, tone: "accent" },
  { icon: Dna, top: "74%", left: "9%", size: 36, dur: 18, delay: -4, tone: "accent" },
  { icon: HeartPulse, top: "22%", left: "46%", size: 28, dur: 16, delay: -7, tone: "rose" },
  { icon: Pill, top: "82%", left: "38%", size: 26, dur: 15, delay: -2, tone: "accent" },
  { icon: Microscope, top: "8%", left: "78%", size: 30, dur: 20, delay: -9, tone: "accent" },
  { icon: Syringe, top: "88%", left: "88%", size: 26, dur: 17, delay: -5, tone: "accent", hideSm: true },
  { icon: Stethoscope, top: "50%", left: "92%", size: 30, dur: 19, delay: -11, tone: "accent", hideSm: true },
  { icon: ScanEye, top: "7%", left: "44%", size: 28, dur: 21, delay: -3, tone: "accent", hideSm: true },
  { icon: Activity, top: "60%", left: "56%", size: 26, dur: 16, delay: -8, tone: "rose", hideSm: true },
  { icon: Plus, top: "30%", left: "64%", size: 18, dur: 12, delay: -6, tone: "accent", hideSm: true },
];

const helixRungs = Array.from({ length: 16 }, (_, i) => i);
</script>

<template>
  <div class="medical-backdrop" aria-hidden="true">
    <!-- 柔和光晕 -->
    <div class="aurora aurora-a" />
    <div class="aurora aurora-b" />

    <!-- 心电图纸网格 -->
    <div class="ecg-grid parallax-far" />

    <!-- 眼底结构示意：视盘、黄斑、血管弓与扫描环 -->
    <div class="fundus-wrap parallax-mid">
      <svg class="fundus" viewBox="0 0 600 600" fill="none">
        <defs>
          <radialGradient id="mbFundusGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stop-color="var(--accent)" stop-opacity="0.16" />
            <stop offset="70%" stop-color="var(--accent)" stop-opacity="0.05" />
            <stop offset="100%" stop-color="var(--accent)" stop-opacity="0" />
          </radialGradient>
          <radialGradient id="mbMacula" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stop-color="var(--accent)" stop-opacity="0.45" />
            <stop offset="100%" stop-color="var(--accent)" stop-opacity="0" />
          </radialGradient>
          <linearGradient id="mbSweep" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stop-color="var(--accent)" stop-opacity="0" />
            <stop offset="100%" stop-color="var(--accent)" stop-opacity="0.22" />
          </linearGradient>
          <clipPath id="mbFundusClip">
            <circle cx="300" cy="300" r="258" />
          </clipPath>
        </defs>

        <circle cx="300" cy="300" r="260" fill="url(#mbFundusGlow)" class="stroke-accent" stroke-width="1.2" />

        <g clip-path="url(#mbFundusClip)">
          <path class="fundus-sweep" d="M300 300 L558 300 A258 258 0 0 0 482.4 117.6 Z" fill="url(#mbSweep)" />
          <path
            v-for="(v, i) in vessels"
            :key="i"
            :d="v.d"
            :stroke-width="v.w"
            :style="{ '--vessel-index': i }"
            pathLength="1"
            class="vessel stroke-accent"
            stroke-linecap="round"
          />
        </g>

        <!-- 视盘 -->
        <circle cx="398" cy="290" r="34" class="optic-disc stroke-accent" stroke-width="1.6" />
        <circle cx="400" cy="290" r="15" class="stroke-accent" stroke-width="1" stroke-dasharray="3 4" />

        <!-- 黄斑与中心凹 -->
        <circle cx="250" cy="300" r="34" fill="url(#mbMacula)" class="macula" />
        <circle cx="250" cy="300" r="4" class="fill-accent" />

        <!-- 外层扫描环与刻度 -->
        <circle cx="300" cy="300" r="284" class="ring-dots stroke-accent" stroke-width="1.4" stroke-dasharray="1.5 9" />
        <circle cx="300" cy="300" r="300" class="ring-arcs stroke-accent" stroke-width="2" stroke-dasharray="70 400" stroke-linecap="round" />
        <g class="stroke-accent" stroke-width="1.4" stroke-linecap="round">
          <line x1="300" y1="2" x2="300" y2="22" />
          <line x1="300" y1="578" x2="300" y2="598" />
          <line x1="2" y1="300" x2="22" y2="300" />
          <line x1="578" y1="300" x2="598" y2="300" />
        </g>
      </svg>
    </div>

    <!-- DNA 双螺旋 -->
    <div class="helix parallax-mid">
      <div
        v-for="i in helixRungs"
        :key="i"
        class="helix-rung"
        :style="{ '--rung-index': i }"
      >
        <span class="helix-dot helix-dot-a" />
        <span class="helix-bar" />
        <span class="helix-dot helix-dot-b" />
      </div>
    </div>

    <!-- 漂浮医学图标 -->
    <div class="parallax-near absolute inset-0">
      <div
        v-for="(f, i) in floaters"
        :key="i"
        class="floater"
        :class="[f.tone === 'rose' ? 'floater-rose' : 'floater-accent', f.hideSm ? 'hidden md:block' : '']"
        :style="{ top: f.top, left: f.left, '--float-dur': `${f.dur}s`, '--float-delay': `${f.delay}s` }"
      >
        <component :is="f.icon" :size="f.size" :stroke-width="1.5" />
      </div>
    </div>

    <!-- 心电监护波形 -->
    <svg class="ecg-line" viewBox="0 0 1200 100" preserveAspectRatio="none" fill="none">
      <path :d="ecgPath" class="ecg-base" vector-effect="non-scaling-stroke" />
      <path :d="ecgPath" class="ecg-pulse" pathLength="1" vector-effect="non-scaling-stroke" />
    </svg>

    <!-- 边缘渐隐，保证正文可读 -->
    <div class="vignette" />
  </div>
</template>

<style scoped>
.medical-backdrop {
  position: absolute;
  inset: 0;
  overflow: hidden;
  pointer-events: none;
  z-index: 0;
  --px: 0;
  --py: 0;
}

.stroke-accent {
  stroke: var(--accent);
}

.fill-accent {
  fill: var(--accent);
}

/* 光晕 */
.aurora {
  position: absolute;
  border-radius: 9999px;
  will-change: transform;
}

.aurora-a {
  width: 62vmax;
  height: 62vmax;
  top: -24vmax;
  right: -18vmax;
  background: radial-gradient(closest-side, color-mix(in oklab, var(--accent) 16%, transparent), transparent);
}

.aurora-b {
  width: 52vmax;
  height: 52vmax;
  bottom: -26vmax;
  left: -16vmax;
  background: radial-gradient(closest-side, color-mix(in oklab, oklch(0.7 0.11 215) 14%, transparent), transparent);
}

/* 心电图纸网格：大格 + 小格 */
.ecg-grid {
  position: absolute;
  inset: -40px;
  --grid-minor: color-mix(in oklab, var(--accent) 5%, transparent);
  --grid-major: color-mix(in oklab, var(--accent) 10%, transparent);
  background-image:
    linear-gradient(var(--grid-major) 1px, transparent 1px),
    linear-gradient(90deg, var(--grid-major) 1px, transparent 1px),
    linear-gradient(var(--grid-minor) 1px, transparent 1px),
    linear-gradient(90deg, var(--grid-minor) 1px, transparent 1px);
  background-size: 120px 120px, 120px 120px, 24px 24px, 24px 24px;
  mask-image: radial-gradient(ellipse 80% 70% at 60% 40%, #000 30%, transparent 85%);
}

/* 眼底示意 */
.fundus-wrap {
  position: absolute;
  top: 50%;
  right: -10%;
  width: min(78vmin, 760px);
  aspect-ratio: 1;
  margin-top: calc(min(78vmin, 760px) / -2);
  opacity: 0.55;
}

.fundus {
  width: 100%;
  height: 100%;
  overflow: visible;
}

.fundus .vessel {
  stroke-opacity: 0.32;
  stroke-dasharray: 1;
  stroke-dashoffset: 0;
}

.fundus .optic-disc {
  fill: color-mix(in oklab, var(--accent) 10%, transparent);
}

.fundus g line,
.fundus .ring-dots,
.fundus .ring-arcs {
  stroke-opacity: 0.35;
}

.fundus-sweep,
.ring-dots,
.ring-arcs {
  transform-box: view-box;
  transform-origin: 300px 300px;
}

.fundus-sweep {
  opacity: 0;
}

/* DNA 双螺旋 */
.helix {
  position: absolute;
  left: 3.5%;
  top: 50%;
  display: none;
  flex-direction: column;
  gap: 10px;
  transform: translateY(-50%);
  opacity: 0.28;
}

@media (min-width: 1024px) {
  .helix {
    display: flex;
  }
}

.helix-rung {
  display: flex;
  align-items: center;
  width: 64px;
  height: 6px;
}

.helix-bar {
  flex: 1;
  height: 1px;
  background: color-mix(in oklab, var(--accent) 60%, transparent);
}

.helix-dot {
  width: 6px;
  height: 6px;
  border-radius: 9999px;
  flex-shrink: 0;
}

.helix-dot-a {
  background: var(--accent);
}

.helix-dot-b {
  background: oklch(0.68 0.12 215);
}

/* 漂浮图标 */
.floater {
  position: absolute;
  opacity: 0.16;
}

.floater-accent {
  color: var(--accent);
}

.floater-rose {
  color: var(--rose-600);
}

/* 心电波形 */
.ecg-line {
  position: absolute;
  left: 0;
  right: 0;
  bottom: 9%;
  width: 100%;
  height: 90px;
  mask-image: linear-gradient(90deg, transparent, #000 12%, #000 88%, transparent);
}

.ecg-base {
  stroke: var(--accent);
  stroke-opacity: 0.1;
  stroke-width: 1.2;
  stroke-linejoin: round;
}

.ecg-pulse {
  stroke: var(--accent);
  stroke-opacity: 0;
  stroke-width: 2;
  stroke-linejoin: round;
  stroke-linecap: round;
}

.vignette {
  position: absolute;
  inset: 0;
  background: radial-gradient(
    ellipse 120% 100% at 50% 50%,
    transparent 60%,
    color-mix(in oklab, var(--surface-elevated) 70%, transparent) 100%
  );
}

/* 指针视差 */
.parallax-far,
.parallax-mid,
.parallax-near {
  transition: transform 900ms cubic-bezier(0.2, 0, 0, 1);
}

@media (prefers-reduced-motion: no-preference) {
  .parallax-far {
    transform: translate3d(calc(var(--px) * -6px), calc(var(--py) * -6px), 0);
  }

  .fundus-wrap.parallax-mid {
    transform: translate3d(calc(var(--px) * -16px), calc(var(--py) * -16px), 0);
  }

  .helix.parallax-mid {
    transform: translate3d(calc(var(--px) * -12px), calc(-50% + var(--py) * -12px), 0);
  }

  .parallax-near {
    transform: translate3d(calc(var(--px) * -28px), calc(var(--py) * -28px), 0);
  }

  .aurora-a {
    animation: aurora-drift 22s ease-in-out infinite alternate;
  }

  .aurora-b {
    animation: aurora-drift 26s ease-in-out -8s infinite alternate-reverse;
  }

  .fundus-wrap {
    animation: fundus-enter 1.2s var(--ease-emphasized) both;
  }

  .fundus .vessel {
    animation: vessel-draw 2.2s var(--ease-m3) both;
    animation-delay: calc(300ms + var(--vessel-index) * 90ms);
  }

  .fundus-sweep {
    opacity: 1;
    animation: spin 9s linear infinite;
  }

  .ring-dots {
    animation: spin 80s linear infinite;
  }

  .ring-arcs {
    animation: spin 28s linear infinite reverse;
  }

  .macula {
    transform-box: fill-box;
    transform-origin: center;
    animation: macula-pulse 4.2s ease-in-out infinite;
  }

  .helix-rung {
    animation: helix-twist 4.8s ease-in-out infinite;
    animation-delay: calc(var(--rung-index) * -0.3s);
  }

  .floater {
    animation: float-y var(--float-dur) ease-in-out var(--float-delay) infinite;
  }

  .ecg-pulse {
    stroke-opacity: 0.45;
    stroke-dasharray: 0.14 0.86;
    filter: drop-shadow(0 0 4px color-mix(in oklab, var(--accent) 60%, transparent));
    animation: ecg-run 6s linear infinite;
  }
}

@keyframes aurora-drift {
  from {
    transform: translate3d(0, 0, 0) scale(1);
  }
  to {
    transform: translate3d(-4vmax, 3vmax, 0) scale(1.08);
  }
}

@keyframes fundus-enter {
  from {
    opacity: 0;
    scale: 0.92;
  }
  to {
    opacity: 0.55;
    scale: 1;
  }
}

@keyframes vessel-draw {
  from {
    stroke-dashoffset: 1;
  }
  to {
    stroke-dashoffset: 0;
  }
}

@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}

@keyframes macula-pulse {
  0%, 100% {
    transform: scale(0.9);
    opacity: 0.7;
  }
  50% {
    transform: scale(1.15);
    opacity: 1;
  }
}

@keyframes helix-twist {
  0%, 100% {
    transform: scaleX(1);
  }
  50% {
    transform: scaleX(-1);
  }
}

@keyframes float-y {
  0%, 100% {
    translate: 0 0;
    rotate: 0deg;
  }
  33% {
    translate: 6px -14px;
    rotate: 6deg;
  }
  66% {
    translate: -6px 8px;
    rotate: -5deg;
  }
}

@keyframes ecg-run {
  from {
    stroke-dashoffset: 1;
  }
  to {
    stroke-dashoffset: 0;
  }
}
</style>
