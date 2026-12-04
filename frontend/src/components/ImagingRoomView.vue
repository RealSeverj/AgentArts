<script setup>
import { onMounted, ref } from "vue";
import { Camera, CheckCircle2, Clock, FileText, ArrowRight, Upload } from "lucide-vue-next";
import { getPatientOverview, listPatients, uploadHospitalImage } from "../api/portal";
import { normalizeLocalReportUrl } from "../utils/safeMarkdown";

const emit = defineEmits(["openReport", "goPortal"]);

const patients = ref([]);
const phone = ref("13800138001");
const name = ref("张建国");
const age = ref(62);
const gender = ref("男");
const eye = ref("left");
const chronicHistory = ref("2型糖尿病8年，高血压5年");
const eyeHistory = ref("半年前左眼曾查出中度糖网");
const source = ref("sample");
const sampleId = ref("public_proxy");
const note = ref("门诊眼科拍片室最新采集眼底照");
const uploadB64 = ref("");
const previewUrl = ref("");

const overview = ref(null);
const busy = ref(false);
const statusMessage = ref({ type: "", text: "" });

async function loadSeeds() {
  patients.value = await listPatients();
}

async function lookupPatient(targetPhone = phone.value) {
  const clean = (targetPhone || "").trim();
  if (!clean) return;
  phone.value = clean;
  const data = await getPatientOverview(clean);
  if (data) {
    overview.value = data;
    const p = data.patient;
    name.value = p.name || "";
    age.value = p.age || 50;
    gender.value = p.gender || "未知";
    chronicHistory.value = p.chronic_history || "";
    eyeHistory.value = p.eye_history || "";
    statusMessage.value = { type: "", text: "" };
  } else {
    overview.value = null;
    statusMessage.value = {
      type: "info",
      text: `系统暂未查到 ${clean} 的档案，填写姓名后拍片将自动为该患者建档。`,
    };
  }
}

function handleFileChange(event) {
  const file = event.target.files?.[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const res = String(reader.result || "");
    uploadB64.value = res;
    previewUrl.value = res;
  };
  reader.readAsDataURL(file);
}

async function submitCapture() {
  if (busy.value) return;
  if (!/^1[3-9]\d{9}$/.test(phone.value.trim())) {
    statusMessage.value = { type: "err", text: "请输入有效的 11 位患者手机号。" };
    return;
  }
  if (source.value === "upload" && !uploadB64.value) {
    statusMessage.value = { type: "err", text: "请先从本机选择一张眼底彩色照片。" };
    return;
  }

  busy.value = true;
  statusMessage.value = { type: "", text: "" };
  try {
    const payload = {
      phone: phone.value.trim(),
      eye: eye.value,
      source: source.value,
      sample_id: source.value === "sample" ? sampleId.value : null,
      image_base64: source.value === "upload" ? uploadB64.value : null,
      note: note.value.trim() || "眼科拍片室常规眼底照相",
      name: name.value.trim() || null,
      age: Number(age.value) || 50,
      gender: gender.value,
      chronic_history: chronicHistory.value.trim(),
      eye_history: eyeHistory.value.trim(),
    };
    const { ok, data } = await uploadHospitalImage(payload);
    if (!ok || !data?.ok) {
      statusMessage.value = {
        type: "err",
        text: data?.detail || data?.message || "影像同步失败，请检查必填字段。",
      };
      return;
    }
    overview.value = data.overview;
    statusMessage.value = {
      type: "ok",
      text: data.message || "拍片影像已成功同步至患者档案与待分析队列。",
    };
    await loadSeeds();
  } catch {
    statusMessage.value = { type: "err", text: "网络或服务请求失败，请检查后端服务状态。" };
  } finally {
    busy.value = false;
  }
}

onMounted(async () => {
  await loadSeeds();
  await lookupPatient(phone.value);
});
</script>

<template>
  <main class="mx-auto grid max-w-[1400px] grid-cols-1 gap-5 px-4 py-5 sm:px-6 lg:grid-cols-[460px_1fr]">
    <!-- Left Capture Form -->
    <section class="rounded-3xl border border-line-warm bg-card-warm p-6 shadow-xs">
      <div class="mb-4 flex items-center gap-2.5 text-apricot-700">
        <div class="flex h-10 w-10 items-center justify-center rounded-2xl bg-apricot-soft">
          <Camera class="h-5 w-5" />
        </div>
        <div>
          <h2 class="text-base font-bold text-ink-main">1. 患者建档与眼底采集同步</h2>
          <p class="text-xs text-ink-muted">同步后的新片将自动进入患者管家与医生会诊队列</p>
        </div>
      </div>

      <div class="mb-4 flex flex-wrap gap-1.5">
        <button
          v-for="p in patients"
          :key="p.phone"
          type="button"
          class="rounded-full border border-line-warm bg-oat-surface px-3 py-1 text-xs font-medium text-ink-main hover:bg-apricot-soft"
          @click="lookupPatient(p.phone)"
        >
          {{ p.name }} ({{ p.phone }})
        </button>
      </div>

      <form class="space-y-3" @submit.prevent="submitCapture">
        <div>
          <label for="imgPhone" class="mb-1 block text-xs font-semibold text-ink-muted">患者手机号（唯一档案键）</label>
          <div class="flex gap-2">
            <input
              id="imgPhone"
              v-model="phone"
              type="tel"
              required
              class="min-h-11 w-full rounded-2xl border border-line-warm bg-white px-3.5 text-base text-ink-main"
            />
            <button
              type="button"
              class="min-h-11 shrink-0 rounded-2xl bg-oat-surface px-4 text-xs font-bold text-ink-main hover:bg-oat-hover"
              @click="lookupPatient(phone)"
            >
              检索档案
            </button>
          </div>
        </div>

        <div class="grid grid-cols-2 gap-3">
          <div>
            <label for="imgName" class="mb-1 block text-xs font-semibold text-ink-muted">患者姓名（新手机号必填）</label>
            <input
              id="imgName"
              v-model="name"
              type="text"
              class="min-h-11 w-full rounded-2xl border border-line-warm bg-white px-3 text-sm"
            />
          </div>
          <div>
            <label for="imgAge" class="mb-1 block text-xs font-semibold text-ink-muted">年龄</label>
            <input
              id="imgAge"
              v-model.number="age"
              type="number"
              min="1"
              max="120"
              class="min-h-11 w-full rounded-2xl border border-line-warm bg-white px-3 text-sm"
            />
          </div>
        </div>

        <div class="grid grid-cols-2 gap-3">
          <div>
            <label for="imgGender" class="mb-1 block text-xs font-semibold text-ink-muted">性别</label>
            <select
              id="imgGender"
              v-model="gender"
              class="min-h-11 w-full rounded-2xl border border-line-warm bg-white px-3 text-sm"
            >
              <option value="男">男</option>
              <option value="女">女</option>
              <option value="未知">未知</option>
            </select>
          </div>
          <div>
            <label for="imgEye" class="mb-1 block text-xs font-semibold text-ink-muted">本次拍摄眼别</label>
            <select
              id="imgEye"
              v-model="eye"
              class="min-h-11 w-full rounded-2xl border border-line-warm bg-white px-3 text-sm"
            >
              <option value="left">左眼（OS）</option>
              <option value="right">右眼（OD）</option>
            </select>
          </div>
        </div>

        <div>
          <label for="imgChronic" class="mb-1 block text-xs font-semibold text-ink-muted">既往慢病史</label>
          <input
            id="imgChronic"
            v-model="chronicHistory"
            type="text"
            class="min-h-11 w-full rounded-2xl border border-line-warm bg-white px-3 text-sm"
          />
        </div>

        <div>
          <label for="imgEyeHistory" class="mb-1 block text-xs font-semibold text-ink-muted">既往眼科记录</label>
          <input
            id="imgEyeHistory"
            v-model="eyeHistory"
            type="text"
            class="min-h-11 w-full rounded-2xl border border-line-warm bg-white px-3 text-sm"
          />
        </div>

        <div>
          <label for="imgSource" class="mb-1 block text-xs font-semibold text-ink-muted">眼底图像来源</label>
          <select
            id="imgSource"
            v-model="source"
            class="min-h-11 w-full rounded-2xl border border-line-warm bg-white px-3 text-sm"
          >
            <option value="sample">使用拍片室校准样片（快速演示）</option>
            <option value="upload">从本机上传真实眼底彩色照片</option>
          </select>
        </div>

        <div v-if="source === 'sample'">
          <label for="imgSampleId" class="mb-1 block text-xs font-semibold text-ink-muted">选择校准测试样片</label>
          <select
            id="imgSampleId"
            v-model="sampleId"
            class="min-h-11 w-full rounded-2xl border border-line-warm bg-white px-3 text-sm"
          >
            <option value="public_proxy">常规眼健康复查照（阴性 / 改善对照）</option>
            <option value="idrid_03">中重度糖网复查照（阳性病变对照）</option>
          </select>
        </div>

        <div v-else class="rounded-2xl border border-dashed border-line-warm bg-cream-canvas p-3">
          <label for="imgFileInput" class="mb-2 flex cursor-pointer items-center gap-2 text-xs font-semibold text-sage-700">
            <Upload class="h-4 w-4" />
            <span>选择眼底图像（JPEG / PNG / WEBP）</span>
          </label>
          <input id="imgFileInput" type="file" accept="image/jpeg,image/png,image/webp" class="text-xs" @change="handleFileChange" />
          <img v-if="previewUrl" :src="previewUrl" alt="已选择眼底图预览" class="mt-2 max-h-36 rounded-xl object-contain" />
        </div>

        <div>
          <label for="imgNote" class="mb-1 block text-xs font-semibold text-ink-muted">检查备注</label>
          <input
            id="imgNote"
            v-model="note"
            type="text"
            class="min-h-11 w-full rounded-2xl border border-line-warm bg-white px-3 text-sm"
          />
        </div>

        <button
          type="submit"
          :disabled="busy"
          class="min-h-12 w-full rounded-2xl bg-sage-600 px-5 text-sm font-bold text-white transition-colors hover:bg-sage-700 disabled:opacity-50"
        >
          {{ busy ? "正在同步影像..." : "拍照采集并同步至患者档案库" }}
        </button>

        <div
          v-if="statusMessage.text"
          role="status"
          class="rounded-2xl px-3.5 py-2.5 text-xs font-medium"
          :class="
            statusMessage.type === 'ok'
              ? 'bg-sage-tint text-sage-700 border border-sage-soft'
              : statusMessage.type === 'err'
                ? 'bg-red-50 text-red-900 border border-red-200'
                : 'bg-apricot-tint text-apricot-700 border border-apricot-soft'
          "
        >
          {{ statusMessage.text }}
        </div>
      </form>
    </section>

    <!-- Right PACS Queue Table -->
    <section class="rounded-3xl border border-line-warm bg-card-warm p-6 shadow-xs">
      <div class="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-line-warm pb-3">
        <div>
          <h2 class="text-base font-bold text-ink-main">2. 院内 PACS 同步影像与分析状态看板</h2>
          <p v-if="overview?.patient" class="mt-0.5 text-xs text-ink-muted">
            当前档案：<strong class="text-ink-main">{{ overview.patient.name }}</strong>（{{ overview.patient.phone }}）·
            {{ overview.patient.chronic_history || "暂无特殊慢病" }}
          </p>
        </div>

        <div class="flex flex-wrap gap-2">
          <button
            type="button"
            class="inline-flex min-h-9 items-center gap-1 rounded-full bg-sage-soft px-3.5 text-xs font-bold text-sage-700 hover:bg-sage-600 hover:text-white"
            @click="emit('goPortal', { view: 'patient', phone })"
          >
            <span>去患者端查看解读</span>
            <ArrowRight class="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            class="inline-flex min-h-9 items-center gap-1 rounded-full bg-apricot-soft px-3.5 text-xs font-bold text-apricot-700 hover:bg-apricot-500 hover:text-white"
            @click="emit('goPortal', { view: 'doctor', phone })"
          >
            <span>去医生端辅助会诊</span>
            <ArrowRight class="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div class="overflow-x-auto">
        <table class="w-full border-collapse text-left text-xs sm:text-sm">
          <caption class="sr-only">当前患者院内眼底影像同步与报告状态列表</caption>
          <thead>
            <tr class="border-b border-line-warm bg-oat-surface/70 text-ink-muted">
              <th scope="col" class="rounded-tl-xl px-3.5 py-2.5 font-semibold">拍摄时间</th>
              <th scope="col" class="px-3.5 py-2.5 font-semibold">眼别</th>
              <th scope="col" class="px-3.5 py-2.5 font-semibold">来源说明</th>
              <th scope="col" class="px-3.5 py-2.5 font-semibold">队列状态</th>
              <th scope="col" class="rounded-tr-xl px-3.5 py-2.5 font-semibold">对应报告</th>
            </tr>
          </thead>
          <tbody>
            <tr v-if="!overview?.images?.length">
              <td colspan="5" class="px-4 py-8 text-center text-ink-muted">暂无同步影像记录。</td>
            </tr>
            <tr
              v-for="img in overview?.images || []"
              :key="img.image_id"
              class="border-b border-line-warm/60 hover:bg-cream-canvas/60"
            >
              <td class="px-3.5 py-3 whitespace-nowrap text-ink-muted">
                {{ img.captured_utc?.slice(0, 19).replace("T", " ") }}
              </td>
              <td class="px-3.5 py-3 font-semibold text-ink-main">
                {{ img.eye === "left" ? "左眼（OS）" : "右眼（OD）" }}
              </td>
              <td class="px-3.5 py-3 text-ink-muted">{{ img.note }}</td>
              <td class="px-3.5 py-3">
                <span
                  v-if="img.status === 'pending'"
                  class="inline-flex items-center gap-1 rounded-full bg-apricot-soft px-2.5 py-0.5 text-xs font-semibold text-apricot-700"
                >
                  <Clock class="h-3 w-3" />
                  待分析新片
                </span>
                <span
                  v-else
                  class="inline-flex items-center gap-1 rounded-full bg-sage-tint px-2.5 py-0.5 text-xs font-semibold text-sage-700"
                >
                  <CheckCircle2 class="h-3 w-3" />
                  已分析归档
                </span>
              </td>
              <td class="px-3.5 py-3">
                <div v-if="img.report_urls" class="flex flex-wrap gap-2">
                  <button
                    v-if="img.report_urls.patient_report_url"
                    type="button"
                    class="inline-flex items-center gap-1 text-xs font-semibold text-sage-700 underline"
                    @click="emit('openReport', { url: normalizeLocalReportUrl(img.report_urls.patient_report_url), title: '患者通俗解读单' })"
                  >
                    <FileText class="h-3.5 w-3.5" />
                    <span>患者版</span>
                  </button>
                  <button
                    v-if="img.report_urls.doctor_report_url"
                    type="button"
                    class="inline-flex items-center gap-1 text-xs font-semibold text-apricot-700 underline"
                    @click="emit('openReport', { url: normalizeLocalReportUrl(img.report_urls.doctor_report_url), title: '医生临床报告' })"
                  >
                    <FileText class="h-3.5 w-3.5" />
                    <span>医生版</span>
                  </button>
                </div>
                <span v-else class="text-xs text-ink-subtle">等待分析后生成</span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </main>
</template>
