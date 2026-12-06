<script setup>
import { onMounted, ref } from "vue";
import { useRouter } from "vue-router";
import {
  HeartHandshake,
  Stethoscope,
  Camera,
  BookOpen,
  ArrowRight,
} from "lucide-vue-next";
import { getPatientOverview, listPatients } from "../api/portal";
import { appState, setPatientPhone } from "../composables/useAppState";
import AppButton from "../components/ui/AppButton.vue";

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
  <div class="stable-scroll relative h-full overflow-y-auto overflow-x-hidden bg-cream-canvas">
    <div
      class="pointer-events-none absolute -top-24 -left-24 size-[min(420px,80vw)] rounded-full bg-sage-soft/45 blur-3xl"
      aria-hidden="true"
    />
    <div
      class="pointer-events-none absolute -right-24 bottom-0 size-[min(420px,80vw)] rounded-full bg-apricot-soft/40 blur-3xl"
      aria-hidden="true"
    />

    <div class="relative z-10 mx-auto flex min-h-full w-full max-w-6xl flex-col justify-center px-5 py-10 sm:px-8">
      <!-- Clean Hero -->
      <div class="mb-9 grid grid-cols-1 items-center gap-6 lg:grid-cols-12">
        <div class="lg:col-span-8">
          <h1 class="text-display font-bold tracking-tight text-ink-main">
            清晰的眼底洞察，安心的日常陪伴
          </h1>
          <p class="mt-3 max-w-xl text-body text-ink-muted">
            覆盖院内双目采集、辅助分期阅片与个人长期随访。
          </p>
        </div>

        <!-- Pure Symmetrical Optical Iris Diagram (No stray arcs) -->
        <div class="hidden justify-end lg:col-span-4 lg:flex" aria-hidden="true">
          <div class="relative flex h-40 w-40 items-center justify-center">
            <svg viewBox="0 0 180 180" class="h-full w-full" fill="none">
              <circle cx="90" cy="90" r="80" class="stroke-sage-200" stroke-width="1.25" stroke-dasharray="3 6" />
              <circle cx="90" cy="90" r="62" class="fill-card-warm stroke-sage-300" stroke-width="1.25" />
              <circle cx="90" cy="90" r="42" class="fill-sage-tint/85 stroke-sage-500/40" stroke-width="1.25" />
              <circle cx="90" cy="90" r="23" class="fill-apricot-tint stroke-apricot-500/45" stroke-width="1.25" />
              <circle cx="90" cy="90" r="8.5" class="fill-sage-700" />
              <circle cx="99" cy="81" r="3" class="fill-apricot-500/80" />
              <path
                d="M90 20V26M90 154V160M20 90H26M154 90H160"
                class="stroke-sage-400/70"
                stroke-width="1.5"
                stroke-linecap="round"
              />
            </svg>
          </div>
        </div>
      </div>

      <div class="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <!-- Patient / Caregiver Primary Card -->
        <section
          aria-label="患者与家属入口"
          class="m3-surface flex flex-col justify-between rounded-card p-7 sm:p-8 lg:col-span-7"
        >
          <div>
            <div class="inline-flex h-12 w-12 items-center justify-center rounded-block bg-apricot-soft text-apricot-700">
              <HeartHandshake class="h-6 w-6" />
            </div>

            <h2 class="mt-5 text-title font-semibold text-ink-main">我是患者 / 家属</h2>
            <p class="mt-1.5 text-body-sm text-ink-muted">
              查看眼底解读、复查时间与影像对比，或向眼健康管家提问。
            </p>

            <form class="mt-6 space-y-2.5" @submit.prevent="enterPatientSpace()">
              <label for="landingPhone" class="sr-only">输入医院建档手机号</label>
              <div class="flex flex-col gap-3 sm:flex-row">
                <input
                  id="landingPhone"
                  v-model="phone"
                  type="tel"
                  autocomplete="tel"
                  placeholder="输入 11 位建档手机号"
                  class="m3-field sm:flex-1"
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
          </div>

          <div v-if="demoPatients.length" class="mt-7 flex flex-wrap items-center gap-2 border-t border-line-subtle pt-4">
            <span class="mr-1 text-label text-ink-subtle">示例档案</span>
            <button
              v-for="p in demoPatients"
              :key="p.phone"
              type="button"
              class="m3-pressable tabular-nums inline-flex min-h-8 items-center gap-1.5 rounded-full border border-line-warm bg-oat-low px-3.5 py-1 text-label font-medium text-ink-main transition-colors hover:border-sage-600 hover:bg-sage-tint hover:text-sage-800"
              @click="enterPatientSpace(p.phone)"
            >
              <span>{{ p.name }}</span>
              <span class="text-caption text-ink-subtle">{{ p.phone.slice(-4) }}</span>
              <span
                v-if="p.pending_count > 0"
                class="h-1.5 w-1.5 rounded-full bg-apricot-500"
                :title="`${p.pending_count} 张新片待解读`"
              />
            </button>
          </div>
        </section>

        <!-- Clinician & Imaging Room Cards -->
        <div class="flex flex-col gap-5 lg:col-span-5">
          <button
            type="button"
            class="m3-surface m3-pressable m3-card-interactive group relative flex flex-1 flex-col justify-between overflow-hidden rounded-card p-6 text-left hover:border-sage-500/50"
            @click="router.push('/doctor')"
          >
            <div class="flex items-start justify-between gap-3">
              <div class="inline-flex h-11 w-11 items-center justify-center rounded-block bg-sage-soft text-sage-700">
                <Stethoscope class="h-5 w-5" />
              </div>
              <ArrowRight class="mt-1 h-5 w-5 text-ink-subtle transition-transform duration-200 group-hover:translate-x-1 group-hover:text-sage-700" />
            </div>
            <div class="mt-6">
              <h2 class="text-title-sm font-semibold text-ink-main">眼科医生工作站</h2>
              <p class="mt-1.5 text-body-sm leading-relaxed text-ink-muted">
                双图幕帘对照阅片、糖网分期与 L0–L4 转诊复核。
              </p>
            </div>
          </button>

          <button
            type="button"
            class="m3-surface m3-pressable m3-card-interactive group relative flex flex-1 flex-col justify-between overflow-hidden rounded-card p-6 text-left hover:border-apricot-500/50"
            @click="router.push('/imaging')"
          >
            <div class="flex items-start justify-between gap-3">
              <div class="inline-flex h-11 w-11 items-center justify-center rounded-block bg-oat-surface text-apricot-700">
                <Camera class="h-5 w-5" />
              </div>
              <ArrowRight class="mt-1 h-5 w-5 text-ink-subtle transition-transform duration-200 group-hover:translate-x-1 group-hover:text-apricot-700" />
            </div>
            <div class="mt-6">
              <h2 class="text-title-sm font-semibold text-ink-main">医院眼科拍片室</h2>
              <p class="mt-1.5 text-body-sm leading-relaxed text-ink-muted">
                受检者建档、左右眼双目采集与院内 PACS 同步。
              </p>
            </div>
          </button>
        </div>
      </div>

      <button
        type="button"
        class="m3-surface m3-pressable m3-card-interactive group mt-5 flex w-full items-center justify-between gap-4 rounded-card bg-card-warm px-6 py-5 text-left hover:border-sage-500/50"
        @click="router.push('/knowledge')"
      >
        <div class="flex min-w-0 items-center gap-4">
          <div class="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-block bg-sage-soft text-sage-700">
            <BookOpen class="h-5 w-5" />
          </div>
          <div class="min-w-0">
            <h2 class="text-title-sm font-semibold text-ink-main">眼科知识库</h2>
            <p class="mt-0.5 truncate text-body-sm text-ink-muted">
              临床诊疗指南、患者护眼科普与文献检索。
            </p>
          </div>
        </div>
        <ArrowRight class="h-5 w-5 shrink-0 text-ink-subtle transition-transform duration-200 group-hover:translate-x-1 group-hover:text-sage-700" />
      </button>

      <footer class="mx-auto mt-8 max-w-2xl text-center text-caption text-ink-subtle">
        本系统提供眼底辅助筛查与随访参考，最终诊断与治疗方案请遵从执业眼科医生意见。
      </footer>
    </div>
  </div>
</template>
