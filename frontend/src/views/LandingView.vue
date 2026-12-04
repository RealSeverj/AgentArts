<script setup>
import { onMounted, ref } from "vue";
import { useRouter } from "vue-router";
import { HeartHandshake, Stethoscope, Camera, BookOpen, ArrowRight, ShieldCheck, Sparkles, Clock } from "lucide-vue-next";
import { getPatientOverview, listPatients } from "../api/portal";
import { appState, setActivePatientPhone, setPatientPhone } from "../composables/useAppState";

const router = useRouter();
const phone = ref(appState.patientPhone || "");
const errorMsg = ref("");
const checking = ref(false);
const demoPatients = ref([]);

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
      errorMsg.value = "暂未查询到该手机号的眼健康档案，请先前往医院拍片室完成建档。";
      return;
    }
    setPatientPhone(clean);
    router.push("/patient");
  } catch {
    errorMsg.value = "无法连接到本地健康档案服务，请确认后端已启动。";
  } finally {
    checking.value = false;
  }
}

function quickEnterDemo(p) {
  phone.value = p.phone;
  errorMsg.value = "";
  setActivePatientPhone(p.phone);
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
  <div class="stable-scroll relative h-full overflow-y-auto overflow-x-hidden bg-cream-canvas">
    <!-- Subtle Material You organic tonal glow -->
    <div
      class="pointer-events-none absolute -top-28 -left-24 h-[420px] w-[420px] rounded-full bg-sage-soft/50 blur-3xl"
      aria-hidden="true"
    />
    <div
      class="pointer-events-none absolute -right-24 bottom-0 h-[420px] w-[420px] rounded-full bg-apricot-soft/45 blur-3xl"
      aria-hidden="true"
    />

    <div class="relative z-10 mx-auto flex min-h-full w-full max-w-6xl flex-col justify-center px-5 py-8 sm:px-6">
      <div class="mb-8 max-w-2xl">
        <span class="inline-flex items-center gap-1.5 rounded-full border border-[#cde0d3] bg-sage-tint px-3.5 py-1 text-xs font-semibold text-sage-700">
          <ShieldCheck class="h-3.5 w-3.5" />
          温和守护每一双眼睛 · 医患协同随访平台
        </span>
        <h1 class="mt-4 text-3xl font-bold tracking-tight text-ink-main sm:text-4xl">
          清晰的眼底洞察，安心的日常陪伴
        </h1>
        <p class="mt-3 text-sm leading-relaxed text-ink-muted sm:text-base">
          连接医院拍片室双目采集、眼科六模型辅助阅片与患者个人随访管家。支持顶部一键切换任意工作台。
        </p>
      </div>

      <div class="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <!-- Patient / Caregiver Primary Card -->
        <section
          aria-label="患者与家属登录入口"
          class="m3-surface flex flex-col justify-between rounded-[32px] p-7 lg:col-span-7"
        >
          <div>
            <div class="flex items-center justify-between gap-3">
              <div class="inline-flex h-12 w-12 items-center justify-center rounded-2xl bg-apricot-soft text-apricot-700">
                <HeartHandshake class="h-6 w-6" />
              </div>
              <span class="rounded-full bg-apricot-tint px-3 py-1 text-[11px] font-semibold text-apricot-700">
                支持流式 AI 眼健康管家
              </span>
            </div>
            <h2 class="mt-4 text-xl font-bold text-ink-main">我是患者 / 家属</h2>
            <p class="mt-1.5 text-sm text-ink-muted">
              查看左右眼最新筛查解读、复查提醒与影像对比，或随时向眼健康管家咨询日常护眼与眼部不适。
            </p>

            <form class="mt-6 space-y-3" @submit.prevent="enterPatientSpace()">
              <div>
                <label for="landingPhone" class="mb-1.5 block text-xs font-semibold text-ink-muted">
                  输入医院建档手机号
                </label>
                <div class="flex flex-col gap-2.5 sm:flex-row">
                  <input
                    id="landingPhone"
                    v-model="phone"
                    type="tel"
                    autocomplete="tel"
                    placeholder="例如：13800138001"
                    class="m3-field sm:flex-1"
                    @input="errorMsg = ''"
                  />
                  <button
                    type="submit"
                    :disabled="checking"
                    class="m3-pressable inline-flex min-h-11 shrink-0 items-center justify-center gap-2 rounded-2xl bg-sage-600 px-6 text-sm font-bold text-white shadow-xs hover:bg-sage-700 disabled:opacity-55"
                  >
                    <span>{{ checking ? "核验中..." : "进入个人空间" }}</span>
                    <ArrowRight class="h-4 w-4" />
                  </button>
                </div>
              </div>

              <p v-if="errorMsg" role="alert" class="min-h-4 text-xs font-medium text-red-700">
                {{ errorMsg }}
              </p>
            </form>
          </div>

          <div class="mt-6 min-h-[58px] border-t border-line-subtle pt-4">
            <div class="mb-2 flex items-center gap-1.5 text-xs font-semibold text-ink-subtle">
              <Sparkles class="h-3.5 w-3.5 text-apricot-500" />
              <span>体验档案一键填入（双击直接进入）：</span>
            </div>
            <div class="flex min-h-[30px] flex-wrap gap-2">
              <button
                v-for="p in demoPatients"
                :key="p.phone"
                type="button"
                class="m3-pressable inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium transition-all"
                :class="
                  phone === p.phone
                    ? 'border-sage-600 bg-sage-tint text-sage-800 font-semibold'
                    : 'border-line-warm bg-oat-low text-ink-muted hover:bg-oat-surface hover:text-ink-main'
                "
                @click="quickEnterDemo(p)"
                @dblclick="enterPatientSpace(p.phone)"
              >
                <span>{{ p.name }}（{{ p.phone.slice(-4) }}）</span>
                <span
                  v-if="p.pending_count > 0"
                  class="inline-flex items-center gap-0.5 rounded-full bg-apricot-soft px-1.5 py-0.5 text-[10px] font-bold text-apricot-700"
                >
                  <Clock class="h-2.5 w-2.5" />
                  {{ p.pending_count }}待阅
                </span>
              </button>
            </div>
          </div>
        </section>

        <!-- Clinician & Imaging Room Cards -->
        <div class="flex flex-col gap-5 lg:col-span-5">
          <button
            type="button"
            class="m3-surface m3-pressable m3-card-interactive group relative flex flex-1 flex-col justify-between overflow-hidden rounded-[32px] p-6 text-left hover:border-sage-500/50"
            @click="router.push('/doctor')"
          >
            <div
              class="pointer-events-none absolute -top-10 -right-10 h-32 w-32 rounded-full bg-sage-soft/45 transition-transform duration-300 group-hover:scale-125"
              aria-hidden="true"
            />
            <div class="relative z-10">
              <div class="flex items-center justify-between">
                <div class="inline-flex h-11 w-11 items-center justify-center rounded-2xl bg-sage-soft text-sage-700">
                  <Stethoscope class="h-5 w-5" />
                </div>
                <ArrowRight class="h-5 w-5 text-ink-subtle transition-transform duration-200 group-hover:translate-x-1 group-hover:text-sage-700" />
              </div>
              <h2 class="mt-4 text-lg font-bold text-ink-main">眼科医生临床工作站</h2>
              <p class="mt-1.5 text-xs leading-relaxed text-ink-muted">
                接诊队列管理、幕帘滑块原图与四类病灶热区对照、DR 分期与 L0–L4 转诊依据复核，及实时流式 AI 临床会诊助手。
              </p>
            </div>
          </button>

          <button
            type="button"
            class="m3-surface m3-pressable m3-card-interactive group relative flex flex-1 flex-col justify-between overflow-hidden rounded-[32px] p-6 text-left hover:border-apricot-500/50"
            @click="router.push('/imaging')"
          >
            <div
              class="pointer-events-none absolute -top-10 -right-10 h-32 w-32 rounded-full bg-apricot-soft/45 transition-transform duration-300 group-hover:scale-125"
              aria-hidden="true"
            />
            <div class="relative z-10">
              <div class="flex items-center justify-between">
                <div class="inline-flex h-11 w-11 items-center justify-center rounded-2xl bg-oat-surface text-apricot-700">
                  <Camera class="h-5 w-5" />
                </div>
                <ArrowRight class="h-5 w-5 text-ink-subtle transition-transform duration-200 group-hover:translate-x-1 group-hover:text-apricot-700" />
              </div>
              <h2 class="mt-4 text-lg font-bold text-ink-main">医院眼科拍片室</h2>
              <p class="mt-1.5 text-xs leading-relaxed text-ink-muted">
                患者建档与身份检索、OS/OD 双目取景采集上传，实时同步至院内 PACS 待分析队列。
              </p>
            </div>
          </button>
        </div>
      </div>

      <button
        type="button"
        class="m3-surface m3-pressable m3-card-interactive group mt-5 flex w-full flex-wrap items-center justify-between gap-4 rounded-[28px] bg-gradient-to-r from-card-warm via-card-warm to-sage-tint/45 p-5 text-left hover:border-sage-500/50"
        @click="router.push('/knowledge')"
      >
        <div class="flex min-w-0 items-center gap-4">
          <div class="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl bg-sage-soft text-sage-700">
            <BookOpen class="h-5 w-5" />
          </div>
          <div class="min-w-0">
            <div class="flex flex-wrap items-center gap-2">
              <h2 class="text-base font-bold text-ink-main">Agent 共管医患双视角眼科知识库</h2>
              <span class="rounded-full bg-sage-tint px-2.5 py-0.5 text-[11px] font-semibold text-sage-800">
                富媒体科普 + 文献直连
              </span>
            </div>
            <p class="mt-1 text-xs leading-relaxed text-ink-muted">
              查看内置临床诊疗指南与 Agent 实时检索整理的科普视频及文献，发布的条目会同步接入患者管家与医生会诊助手引用链。
            </p>
          </div>
        </div>
        <ArrowRight class="h-5 w-5 shrink-0 text-ink-subtle transition-transform duration-200 group-hover:translate-x-1 group-hover:text-sage-700" />
      </button>

      <footer class="mt-8 text-center text-xs text-ink-subtle">
        本系统承担眼底辅助筛查、结构化证据整合与随访提醒职责，最终临床诊断与治疗方案请遵从执业眼科医生意见。
      </footer>
    </div>
  </div>
</template>
