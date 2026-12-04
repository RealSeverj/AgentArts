<script setup>
import { UserRoundSearch, FileText, Clock, CheckCircle2 } from "lucide-vue-next";
import { normalizeLocalReportUrl } from "../utils/safeMarkdown";

const props = defineProps({
  role: {
    type: String,
    required: true,
  },
  patients: {
    type: Array,
    default: () => [],
  },
  phone: {
    type: String,
    required: true,
  },
  eye: {
    type: String,
    required: true,
  },
  overview: {
    type: Object,
    default: null,
  },
  busy: {
    type: Boolean,
    default: false,
  },
});

const emit = defineEmits(["update:phone", "update:eye", "bind", "selectSeed", "openReport"]);

function levelBadgeStyle(level) {
  const map = {
    L4: "bg-red-100 text-red-900 border-red-200",
    L3: "bg-orange-100 text-orange-900 border-orange-200",
    L2: "bg-amber-100 text-amber-900 border-amber-200",
    L1: "bg-sage-soft text-sage-700 border-sage-soft",
    L0: "bg-oat-surface text-ink-muted border-line-warm",
  };
  return map[level] || map.L0;
}

function getReportUrl(img) {
  const raw =
    props.role === "doctor"
      ? img.report_urls?.doctor_report_url
      : img.report_urls?.patient_report_url;
  return normalizeLocalReportUrl(raw);
}

function findReportMeta(img) {
  const reports = props.overview?.reports || [];
  return reports.find((r) => r.report_id === img.latest_report_id) || null;
}
</script>

<template>
  <aside aria-label="患者档案与院内影像同步状态" class="space-y-4">
    <!-- Identity & Binding Card -->
    <section class="rounded-3xl border border-line-warm bg-card-warm p-5 shadow-xs">
      <div class="mb-3 flex items-center gap-2 text-sage-700">
        <UserRoundSearch class="h-5 w-5" />
        <h2 class="text-base font-bold text-ink-main">
          {{ role === "doctor" ? "1. 会诊患者检索" : "1. 手机号关联个人档案" }}
        </h2>
      </div>

      <p class="mb-3 text-xs text-ink-muted">
        {{
          role === "doctor"
            ? "点击预置病例或输入患者手机号，自动调取院内拍片室同步影像。"
            : "无需重复上传眼底照片，关联手机号即可随时追踪您的左右眼报告。"
        }}
      </p>

      <!-- Seed Patients -->
      <div class="mb-3 flex flex-wrap gap-1.5">
        <button
          v-for="p in patients"
          :key="p.phone"
          type="button"
          :disabled="busy"
          class="min-h-8 rounded-full border px-3 py-1 text-xs font-medium transition-colors"
          :class="
            phone === p.phone
              ? 'border-sage-600 bg-sage-soft text-sage-700 font-semibold'
              : 'border-line-warm bg-oat-surface text-ink-main hover:bg-oat-hover'
          "
          @click="emit('selectSeed', p.phone)"
        >
          {{ p.name }} · {{ p.phone }}
        </button>
      </div>

      <!-- Phone Form -->
      <form class="space-y-3" @submit.prevent="emit('bind')">
        <div>
          <label for="portalPhoneInput" class="mb-1 block text-xs font-semibold text-ink-muted">
            {{ role === "doctor" ? "会诊患者手机号" : "您的建档手机号" }}
          </label>
          <div class="flex gap-2">
            <input
              id="portalPhoneInput"
              :value="phone"
              type="tel"
              autocomplete="tel"
              placeholder="输入 11 位手机号"
              class="min-h-11 w-full rounded-2xl border border-line-warm bg-white px-3.5 text-base text-ink-main placeholder:text-ink-subtle"
              @input="emit('update:phone', $event.target.value)"
            />
            <button
              type="submit"
              :disabled="busy || !phone.trim()"
              class="min-h-11 shrink-0 rounded-2xl bg-sage-600 px-4 text-sm font-semibold text-white transition-colors hover:bg-sage-700 disabled:opacity-50"
            >
              关联
            </button>
          </div>
        </div>

        <div>
          <label for="portalEyeSelect" class="mb-1 block text-xs font-semibold text-ink-muted">
            关注眼别（默认智能匹配待分析新片）
          </label>
          <select
            id="portalEyeSelect"
            :value="eye"
            class="min-h-11 w-full rounded-2xl border border-line-warm bg-white px-3.5 text-sm text-ink-main"
            @change="emit('update:eye', $event.target.value)"
          >
            <option value="auto">智能匹配（优先待分析新片或最新记录）</option>
            <option value="left">左眼（OS）</option>
            <option value="right">右眼（OD）</option>
          </select>
        </div>
      </form>

      <!-- Patient Profile Summary -->
      <div
        v-if="overview?.patient"
        class="mt-4 rounded-2xl border border-apricot-soft bg-apricot-tint p-3.5 text-xs text-ink-main"
      >
        <div class="flex items-center justify-between gap-2">
          <span class="text-sm font-bold text-ink-main">{{ overview.patient.name }}</span>
          <span class="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-semibold text-apricot-700">
            {{ overview.patient.gender }} · {{ overview.patient.age }} 岁
          </span>
        </div>
        <p class="mt-1.5 text-ink-muted">
          <span class="font-semibold text-ink-main">慢病背景：</span>
          {{ overview.patient.chronic_history || "暂无特殊慢病记录" }}
        </p>
        <p class="mt-0.5 text-ink-muted">
          <span class="font-semibold text-ink-main">眼科记录：</span>
          {{ overview.patient.eye_history || "暂无特殊既往记录" }}
        </p>
      </div>
    </section>

    <!-- Synchronized PACS Images Card -->
    <section class="rounded-3xl border border-line-warm bg-card-warm p-5 shadow-xs">
      <div class="mb-3 flex items-center justify-between">
        <h2 class="text-base font-bold text-ink-main">2. 院内影像同步队列</h2>
        <span class="text-xs font-medium text-ink-muted">来自拍片室</span>
      </div>

      <div v-if="!overview?.images?.length" class="rounded-2xl bg-oat-surface/70 p-4 text-center text-xs text-ink-muted">
        暂无院内眼底图像，可前往顶部「医院拍片室」上传或同步样片。
      </div>

      <ul v-else class="space-y-2.5">
        <li
          v-for="img in overview.images"
          :key="img.image_id"
          class="rounded-2xl border border-line-warm bg-white p-3.5 transition-shadow hover:shadow-xs"
        >
          <div class="flex items-start justify-between gap-2">
            <div>
              <div class="flex items-center gap-1.5 text-sm font-bold text-ink-main">
                <span>{{ img.eye === "left" ? "左眼（OS）" : "右眼（OD）" }}</span>
                <span
                  v-if="img.status === 'pending'"
                  class="inline-flex items-center gap-1 rounded-full bg-apricot-soft px-2.5 py-0.5 text-[11px] font-semibold text-apricot-700"
                >
                  <Clock class="h-3 w-3" />
                  今日新片 · 待分析
                </span>
                <span
                  v-else
                  class="inline-flex items-center gap-1 rounded-full bg-sage-tint px-2.5 py-0.5 text-[11px] font-semibold text-sage-700"
                >
                  <CheckCircle2 class="h-3 w-3" />
                  已归档
                </span>
              </div>
              <p class="mt-1 text-xs text-ink-muted">{{ img.note }}</p>
              <p class="mt-0.5 text-[11px] text-ink-subtle">
                {{ img.captured_utc?.slice(0, 19).replace("T", " ") }}
              </p>
            </div>

            <span
              v-if="role === 'doctor' && findReportMeta(img)"
              class="shrink-0 rounded-full border px-2.5 py-0.5 text-xs font-bold"
              :class="levelBadgeStyle(findReportMeta(img).clinical_level ?? 'L0')"
            >
              {{ findReportMeta(img).clinical_level ?? "L0" }}
            </span>
          </div>

          <div v-if="getReportUrl(img)" class="mt-2.5 flex justify-end">
            <button
              type="button"
              class="inline-flex min-h-9 items-center gap-1.5 rounded-full bg-oat-surface px-3.5 py-1 text-xs font-semibold text-sage-700 transition-colors hover:bg-sage-soft"
              @click="emit('openReport', { url: getReportUrl(img), title: `${overview?.patient?.name || ''} ${img.eye === 'left' ? '左眼' : '右眼'}健康报告` })"
            >
              <FileText class="h-3.5 w-3.5" />
              <span>{{ role === "doctor" ? "预览临床报告 / PDF" : "打开专属报告 / PDF" }}</span>
            </button>
          </div>
        </li>
      </ul>
    </section>
  </aside>
</template>
