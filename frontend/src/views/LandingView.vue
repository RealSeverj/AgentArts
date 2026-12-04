<script setup>
import { onMounted, ref } from "vue";
import { useRouter } from "vue-router";
import { Eye, HeartHandshake, Stethoscope, Camera, ArrowRight, ShieldCheck } from "lucide-vue-next";
import { getPatientOverview, listPatients } from "../api/portal";
import { appState, setPatientPhone } from "../composables/useAppState";
import SystemStatusPopover from "../components/ui/SystemStatusPopover.vue";

const router = useRouter();
const phone = ref(appState.patientPhone || "");
const errorMsg = ref("");
const checking = ref(false);
const demoPatients = ref([]);

async function enterPatientSpace() {
  const clean = phone.value.trim();
  if (!/^1[3-9]\d{9}$/.test(clean)) {
    errorMsg.value = "请输入正确的 11 位建档手机号。";
    return;
  }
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

function fillDemo(p) {
  phone.value = p.phone;
  errorMsg.value = "";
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
  <div class="relative flex min-h-screen flex-col overflow-hidden bg-cream-canvas">
    <!-- Subtle Material You organic tonal glow -->
    <div
      class="pointer-events-none absolute -top-32 -left-24 h-96 w-96 rounded-full bg-sage-soft/45 blur-3xl"
      aria-hidden="true"
    />
    <div
      class="pointer-events-none absolute -right-24 bottom-0 h-96 w-96 rounded-full bg-apricot-soft/45 blur-3xl"
      aria-hidden="true"
    />

    <!-- Minimal Top Header -->
    <header class="relative z-10 mx-auto flex w-full max-w-6xl items-center justify-between px-6 py-5">
      <div class="flex items-center gap-3">
        <div class="flex h-11 w-11 items-center justify-center rounded-2xl bg-sage-soft text-sage-700 shadow-xs">
          <Eye class="h-6 w-6" />
        </div>
        <div>
          <span class="block text-base font-bold tracking-tight text-ink-main">视健康</span>
          <span class="block text-xs text-ink-muted">眼底筛查与全流程随访系统</span>
        </div>
      </div>

      <SystemStatusPopover />
    </header>

    <!-- Main Entry Content -->
    <main class="relative z-10 mx-auto flex w-full max-w-6xl flex-1 flex-col justify-center px-6 py-8">
      <div class="mb-10 max-w-2xl">
        <span class="inline-flex items-center gap-1.5 rounded-full bg-sage-tint px-3.5 py-1 text-xs font-semibold text-sage-700">
          <ShieldCheck class="h-3.5 w-3.5" />
          温和守护每一双眼睛 · 医患协同随访平台
        </span>
        <h1 class="mt-4 text-3xl font-bold tracking-tight text-ink-main sm:text-4xl">
          清晰的眼底洞察，安心的日常陪伴
        </h1>
        <p class="mt-3 text-sm leading-relaxed text-ink-muted sm:text-base">
          连接医院眼底拍片室、眼科临床辅助阅片与患者个人随访管家。请选择您的使用身份进入对应工作空间。
        </p>
      </div>

      <div class="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <!-- Patient / Caregiver Primary Card -->
        <section
          aria-label="患者与家属登录入口"
          class="flex flex-col justify-between rounded-[28px] border border-line-warm bg-card-warm p-7 shadow-sm lg:col-span-7"
        >
          <div>
            <div class="inline-flex h-12 w-12 items-center justify-center rounded-2xl bg-apricot-soft text-apricot-700">
              <HeartHandshake class="h-6 w-6" />
            </div>
            <h2 class="mt-4 text-xl font-bold text-ink-main">我是患者 / 家属</h2>
            <p class="mt-1.5 text-sm text-ink-muted">
              查看左右眼最新筛查解读、复查提醒、历史变化对比，或随时向眼健康管家咨询日常护眼与眼部不适。
            </p>

            <form class="mt-6 space-y-3" @submit.prevent="enterPatientSpace">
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
                    class="inline-flex min-h-11 shrink-0 items-center justify-center gap-2 rounded-2xl bg-sage-600 px-6 text-sm font-bold text-white transition-all hover:bg-sage-700 disabled:opacity-55"
                  >
                    <span>{{ checking ? "核验中..." : "进入个人空间" }}</span>
                    <ArrowRight class="h-4 w-4" />
                  </button>
                </div>
              </div>

              <p v-if="errorMsg" role="alert" class="text-xs font-medium text-red-700">
                {{ errorMsg }}
              </p>
            </form>
          </div>

          <div v-if="demoPatients.length" class="mt-6 border-t border-line-subtle pt-4">
            <div class="flex flex-wrap items-center gap-2 text-xs text-ink-subtle">
              <span>体验档案快速填入：</span>
              <button
                v-for="p in demoPatients"
                :key="p.phone"
                type="button"
                class="rounded-full bg-oat-low px-2.5 py-1 text-xs font-medium text-ink-muted transition-colors hover:bg-oat-surface hover:text-ink-main"
                @click="fillDemo(p)"
              >
                {{ p.name }}（{{ p.phone.slice(-4) }}）
              </button>
            </div>
          </div>
        </section>

        <!-- Clinician & Imaging Room Cards -->
        <div class="flex flex-col gap-5 lg:col-span-5">
          <button
            type="button"
            class="group flex flex-1 flex-col justify-between rounded-[28px] border border-line-warm bg-card-warm p-6 text-left shadow-sm transition-all duration-200 hover:-translate-y-0.5 hover:border-sage-500/50 hover:shadow-md"
            @click="router.push('/doctor')"
          >
            <div>
              <div class="flex items-center justify-between">
                <div class="inline-flex h-11 w-11 items-center justify-center rounded-2xl bg-sage-soft text-sage-700">
                  <Stethoscope class="h-5 w-5" />
                </div>
                <ArrowRight class="h-5 w-5 text-ink-subtle transition-transform duration-200 group-hover:translate-x-1 group-hover:text-sage-700" />
              </div>
              <h2 class="mt-4 text-lg font-bold text-ink-main">眼科医生临床工作站</h2>
              <p class="mt-1.5 text-xs leading-relaxed text-ink-muted">
                接诊队列管理、眼底原图与四类病灶热区同屏对比、DR 分期与 L0–L4 转诊依据复核，及可折叠 AI 临床会诊助手。
              </p>
            </div>
          </button>

          <button
            type="button"
            class="group flex flex-1 flex-col justify-between rounded-[28px] border border-line-warm bg-card-warm p-6 text-left shadow-sm transition-all duration-200 hover:-translate-y-0.5 hover:border-apricot-500/50 hover:shadow-md"
            @click="router.push('/imaging')"
          >
            <div>
              <div class="flex items-center justify-between">
                <div class="inline-flex h-11 w-11 items-center justify-center rounded-2xl bg-oat-surface text-apricot-700">
                  <Camera class="h-5 w-5" />
                </div>
                <ArrowRight class="h-5 w-5 text-ink-subtle transition-transform duration-200 group-hover:translate-x-1 group-hover:text-apricot-700" />
              </div>
              <h2 class="mt-4 text-lg font-bold text-ink-main">医院眼科拍片室</h2>
              <p class="mt-1.5 text-xs leading-relaxed text-ink-muted">
                患者建档与身份检索、左眼/右眼双目槽位采集上传、实时影像预览并自动同步至院内 PACS 待分析队列。
              </p>
            </div>
          </button>
        </div>
      </div>
    </main>

    <footer class="relative z-10 mx-auto w-full max-w-6xl px-6 py-4 text-center text-xs text-ink-subtle">
      本系统承担眼底辅助筛查、结构化证据整合与随访提醒职责，最终临床诊断与治疗方案请遵从执业眼科医生意见。
    </footer>
  </div>
</template>
