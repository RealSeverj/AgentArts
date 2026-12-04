<script setup>
import { onMounted, reactive, ref } from "vue";
import { useRoute, useRouter } from "vue-router";
import {
  Camera,
  Stethoscope,
  Search,
  Upload,
  CheckCircle2,
  Clock,
  FileText,
  HeartHandshake,
} from "lucide-vue-next";
import { getPatientOverview, listPatients, uploadHospitalImage } from "../api/portal";
import { openReportPreview, setActivePatientPhone, setPatientPhone } from "../composables/useAppState";
import { normalizeLocalReportUrl } from "../utils/safeMarkdown";
import OpticalLoader from "../components/ui/OpticalLoader.vue";
import AppSelect from "../components/ui/AppSelect.vue";

const route = useRoute();
const router = useRouter();
const patients = ref([]);
const phone = ref("13800138001");
const name = ref("张建国");
const age = ref(62);
const gender = ref("男");
const chronicHistory = ref("2型糖尿病8年，高血压5年");
const eyeHistory = ref("半年前左眼曾查出中度糖网");
const overview = ref(null);
const lookupTip = ref("");
const initialLoading = ref(true);

const genderOptions = [
  { value: "男", label: "男" },
  { value: "女", label: "女" },
  { value: "未知", label: "未知" },
];

const sourceOptions = [
  { value: "upload", label: "上传本机眼底彩色照片", hint: "支持 JPEG / PNG / WEBP（可拖拽文件）" },
  { value: "sample", label: "使用校准测试样片", hint: "快速验证拍片与推理流程" },
];

const sampleOptions = [
  { value: "public_proxy", label: "常规眼健康复查照（阴性 / 改善对照）" },
  { value: "idrid_03", label: "中重度糖网复查照（阳性病变对照）" },
];

const slots = reactive({
  left: {
    source: "sample",
    sampleId: "public_proxy",
    note: "门诊眼科拍片室左眼采集",
    b64: "",
    preview: "",
    dragOver: false,
    busy: false,
    msg: { type: "", text: "" },
  },
  right: {
    source: "sample",
    sampleId: "idrid_03",
    note: "门诊眼科拍片室右眼采集",
    b64: "",
    preview: "",
    dragOver: false,
    busy: false,
    msg: { type: "", text: "" },
  },
});

async function loadSeeds() {
  patients.value = await listPatients();
}

async function lookup(target = phone.value) {
  const clean = (target || "").trim();
  if (!clean) return;
  phone.value = clean;
  setActivePatientPhone(clean);
  const data = await getPatientOverview(clean);
  if (data) {
    overview.value = data;
    const p = data.patient;
    name.value = p.name || "";
    age.value = p.age || 50;
    gender.value = p.gender || "未知";
    chronicHistory.value = p.chronic_history || "";
    eyeHistory.value = p.eye_history || "";
    lookupTip.value = "";
  } else {
    overview.value = null;
    lookupTip.value = `未查到 ${clean} 的已有档案，填写姓名后任选左/右眼采集将自动建档。`;
  }
}

function readImageFile(eyeKey, file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const res = String(reader.result || "");
    slots[eyeKey].source = "upload";
    slots[eyeKey].b64 = res;
    slots[eyeKey].preview = res;
    slots[eyeKey].msg = { type: "", text: "" };
  };
  reader.readAsDataURL(file);
}

function onFileSelected(eyeKey, event) {
  readImageFile(eyeKey, event.target.files?.[0]);
}

function onFileDrop(eyeKey, event) {
  slots[eyeKey].dragOver = false;
  const file = event.dataTransfer?.files?.[0];
  if (file) readImageFile(eyeKey, file);
}

async function syncEye(eyeKey) {
  const slot = slots[eyeKey];
  if (slot.busy) return;
  if (!/^1[3-9]\d{9}$/.test(phone.value.trim())) {
    slot.msg = { type: "err", text: "请先输入有效的 11 位患者手机号。" };
    return;
  }
  if (slot.source === "upload" && !slot.b64) {
    slot.msg = { type: "err", text: "请先选择一张眼底照片文件。" };
    return;
  }
  slot.busy = true;
  slot.msg = { type: "", text: "" };
  try {
    const { ok, data } = await uploadHospitalImage({
      phone: phone.value.trim(),
      eye: eyeKey,
      source: slot.source,
      sample_id: slot.source === "sample" ? slot.sampleId : null,
      image_base64: slot.source === "upload" ? slot.b64 : null,
      note: slot.note.trim() || "眼科拍片室常规眼底照相",
      name: name.value.trim() || null,
      age: Number(age.value) || 50,
      gender: gender.value,
      chronic_history: chronicHistory.value.trim(),
      eye_history: eyeHistory.value.trim(),
    });
    if (!ok || !data?.ok) {
      slot.msg = { type: "err", text: data?.detail || data?.message || "同步失败，请检查必填信息。" };
      return;
    }
    overview.value = data.overview;
    setActivePatientPhone(phone.value.trim());
    slot.msg = { type: "ok", text: "已成功同步至院内 PACS 待分析队列。" };
    await loadSeeds();
  } catch {
    slot.msg = { type: "err", text: "网络请求失败，请检查本地后端服务。" };
  } finally {
    slot.busy = false;
  }
}

function goDoctorWithPatient() {
  setActivePatientPhone(phone.value);
  router.push({ path: "/doctor", query: { phone: phone.value } });
}

function goPatientWithCurrent() {
  setPatientPhone(phone.value);
  router.push("/patient");
}

onMounted(async () => {
  initialLoading.value = true;
  try {
    await loadSeeds();
    const qPhone = typeof route.query.phone === "string" ? route.query.phone : "";
    await lookup(qPhone || phone.value);
  } finally {
    initialLoading.value = false;
  }
});
</script>

<template>
  <div class="stable-scroll relative h-full overflow-y-auto bg-cream-canvas">
    <OpticalLoader
      :visible="initialLoading"
      label="正在连接医院拍片室采集终端..."
      sublabel="初始化 PACS 同步队列与受检者建档信息"
    />

    <main class="mx-auto max-w-6xl space-y-6 px-4 py-6 sm:px-6">
      <!-- Patient Identity & Quick Registration Card -->
      <section class="m3-surface rounded-[28px] p-6">
        <div class="mb-4 flex flex-wrap items-center justify-between gap-2">
          <h1 class="text-base font-bold text-ink-main">1. 受检者身份核验与建档</h1>
          <div class="flex flex-wrap items-center gap-1.5">
            <span class="text-xs text-ink-subtle">快速切换档案：</span>
            <button
              v-for="p in patients"
              :key="p.phone"
              type="button"
              class="m3-pressable rounded-full border px-3 py-1 text-xs font-medium transition-colors"
              :class="
                phone === p.phone
                  ? 'border-sage-600 bg-sage-soft text-sage-800 font-semibold'
                  : 'border-line-warm bg-oat-low text-ink-muted hover:bg-oat-surface'
              "
              @click="lookup(p.phone)"
            >
              {{ p.name }}（{{ p.phone.slice(-4) }}）
            </button>
          </div>
        </div>

        <div class="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-6">
          <div class="lg:col-span-2">
            <label for="capPhone" class="mb-1.5 block text-xs font-semibold text-ink-muted">患者手机号</label>
            <div class="flex gap-2">
              <input id="capPhone" v-model="phone" type="tel" class="m3-field flex-1" />
              <button
                type="button"
                class="m3-pressable inline-flex min-h-11 shrink-0 items-center gap-1 rounded-2xl bg-oat-surface px-3.5 text-xs font-bold text-ink-main hover:bg-oat-hover"
                @click="lookup(phone)"
              >
                <Search class="h-3.5 w-3.5" />
                <span>检索</span>
              </button>
            </div>
          </div>

          <div>
            <label for="capName" class="mb-1.5 block text-xs font-semibold text-ink-muted">姓名</label>
            <input id="capName" v-model="name" type="text" class="m3-field" />
          </div>

          <div>
            <label for="capAge" class="mb-1.5 block text-xs font-semibold text-ink-muted">年龄</label>
            <input id="capAge" v-model.number="age" type="number" min="1" max="120" class="m3-field" />
          </div>

          <div>
            <AppSelect id="capGender" v-model="gender" label="性别" :options="genderOptions" />
          </div>

          <div class="sm:col-span-2 lg:col-span-3">
            <label for="capChronic" class="mb-1.5 block text-xs font-semibold text-ink-muted">既往慢病史</label>
            <input id="capChronic" v-model="chronicHistory" type="text" placeholder="如：2型糖尿病、高血压" class="m3-field" />
          </div>

          <div class="sm:col-span-2 lg:col-span-3">
            <label for="capEyeHist" class="mb-1.5 block text-xs font-semibold text-ink-muted">既往眼科史</label>
            <input id="capEyeHist" v-model="eyeHistory" type="text" placeholder="如：既往激光治疗、近视等" class="m3-field" />
          </div>
        </div>

        <p v-if="lookupTip" class="mt-3 rounded-2xl bg-apricot-tint px-3.5 py-2 text-xs text-apricot-700">
          {{ lookupTip }}
        </p>
      </section>

      <!-- Dual Eye Optical Viewfinder Capture Slots -->
      <div class="grid grid-cols-1 gap-5 md:grid-cols-2">
        <section
          v-for="eyeKey in ['left', 'right']"
          :key="eyeKey"
          class="m3-surface flex flex-col justify-between rounded-[28px] p-6"
        >
          <div class="space-y-4">
            <div class="flex items-center justify-between border-b border-line-subtle pb-3">
              <div class="flex items-center gap-2">
                <span class="flex h-8 w-8 items-center justify-center rounded-xl bg-apricot-tint text-apricot-700">
                  <Camera class="h-4 w-4" />
                </span>
                <h2 class="text-base font-bold text-ink-main">
                  {{ eyeKey === "left" ? "左眼采集舱（OS）" : "右眼采集舱（OD）" }}
                </h2>
              </div>
              <span
                v-if="(overview?.pending_eyes || []).includes(eyeKey)"
                class="inline-flex items-center gap-1 rounded-full bg-apricot-soft px-2.5 py-0.5 text-xs font-bold text-apricot-700"
              >
                <Clock class="h-3 w-3" />
                已有待分析新片
              </span>
            </div>

            <!-- Optical Circular Retinal Viewfinder -->
            <div
              class="relative flex flex-col items-center justify-center rounded-3xl border-2 border-dashed p-5 transition-colors"
              :class="
                slots[eyeKey].dragOver
                  ? 'border-sage-600 bg-sage-tint/70'
                  : 'border-line-warm bg-[#181715] text-white'
              "
              @dragover.prevent="slots[eyeKey].dragOver = true"
              @dragleave.prevent="slots[eyeKey].dragOver = false"
              @drop.prevent="onFileDrop(eyeKey, $event)"
            >
              <div
                class="relative flex h-36 w-36 items-center justify-center overflow-hidden rounded-full border-2 border-white/20 bg-black shadow-inner"
              >
                <img
                  v-if="slots[eyeKey].source === 'upload' && slots[eyeKey].preview"
                  :src="slots[eyeKey].preview"
                  :alt="`${eyeKey === 'left' ? '左眼' : '右眼'}待上传预览`"
                  class="h-full w-full object-cover"
                />
                <div v-else class="px-4 text-center">
                  <div
                    class="mx-auto mb-1.5 h-10 w-10 rounded-full border border-apricot-500/50 bg-radial from-apricot-500/40 via-apricot-700/20 to-transparent"
                    aria-hidden="true"
                  />
                  <p class="text-[11px] font-medium text-stone-300">
                    {{
                      slots[eyeKey].source === "sample"
                        ? slots[eyeKey].sampleId === "idrid_03"
                          ? "阳性糖网校准样片"
                          : "常规复查校准样片"
                        : "拖放或选择眼底照"
                    }}
                  </p>
                </div>
              </div>

              <div v-if="slots[eyeKey].source === 'upload'" class="mt-3">
                <label
                  :for="`file-${eyeKey}`"
                  class="m3-pressable inline-flex cursor-pointer items-center gap-2 rounded-full bg-white/15 px-4 py-1.5 text-xs font-semibold text-white backdrop-blur-xs hover:bg-white/25"
                >
                  <Upload class="h-3.5 w-3.5" />
                  <span>{{ slots[eyeKey].preview ? "更换本机照片" : "选择或拖拽眼底照片" }}</span>
                </label>
                <input
                  :id="`file-${eyeKey}`"
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  class="sr-only"
                  @change="onFileSelected(eyeKey, $event)"
                />
              </div>
            </div>

            <AppSelect
              :id="`src-${eyeKey}`"
              v-model="slots[eyeKey].source"
              label="图像获取方式"
              :options="sourceOptions"
            />

            <AppSelect
              v-if="slots[eyeKey].source === 'sample'"
              :id="`sample-${eyeKey}`"
              v-model="slots[eyeKey].sampleId"
              label="选择校准测试样片"
              :options="sampleOptions"
            />

            <div>
              <label :for="`note-${eyeKey}`" class="mb-1.5 block text-xs font-semibold text-ink-muted">采集备注</label>
              <input :id="`note-${eyeKey}`" v-model="slots[eyeKey].note" type="text" class="m3-field" />
            </div>
          </div>

          <div class="mt-5 space-y-2.5">
            <button
              type="button"
              :disabled="slots[eyeKey].busy"
              class="m3-pressable min-h-11 w-full rounded-2xl bg-sage-600 px-4 text-sm font-bold text-white hover:bg-sage-700 disabled:opacity-55"
              @click="syncEye(eyeKey)"
            >
              {{
                slots[eyeKey].busy
                  ? "正在同步..."
                  : `采集并同步${eyeKey === "left" ? "左眼（OS）" : "右眼（OD）"}影像`
              }}
            </button>

            <Transition name="collapse-fade">
              <div
                v-if="slots[eyeKey].msg.text"
                role="status"
                class="rounded-2xl px-3.5 py-2.5 text-xs font-medium"
                :class="
                  slots[eyeKey].msg.type === 'ok'
                    ? 'bg-sage-tint text-sage-800'
                    : 'bg-red-50 text-red-800'
                "
              >
                <p>{{ slots[eyeKey].msg.text }}</p>
                <div v-if="slots[eyeKey].msg.type === 'ok'" class="mt-2 flex flex-wrap gap-2">
                  <button
                    type="button"
                    class="inline-flex items-center gap-1 rounded-full bg-sage-600 px-3 py-1 text-[11px] font-bold text-white hover:bg-sage-700"
                    @click="goDoctorWithPatient"
                  >
                    <Stethoscope class="h-3 w-3" />
                    <span>医生端立即分析</span>
                  </button>
                  <button
                    type="button"
                    class="inline-flex items-center gap-1 rounded-full bg-white px-3 py-1 text-[11px] font-bold text-sage-800 hover:bg-oat-low"
                    @click="goPatientWithCurrent"
                  >
                    <HeartHandshake class="h-3 w-3" />
                    <span>患者端查看解读</span>
                  </button>
                </div>
              </div>
            </Transition>
          </div>
        </section>
      </div>

      <!-- Synchronized PACS Table -->
      <section class="m3-surface rounded-[28px] p-6">
        <div class="mb-4 flex items-center justify-between">
          <h2 class="text-base font-bold text-ink-main">2. 当前患者 PACS 同步记录</h2>
          <span v-if="overview?.patient" class="tabular-nums text-xs text-ink-muted">
            {{ overview.patient.name }} · 共 {{ overview.images?.length || 0 }} 次拍摄
          </span>
        </div>

        <div class="overflow-x-auto">
          <table class="w-full border-collapse text-left text-xs sm:text-sm">
            <caption class="sr-only">当前患者院内影像同步队列</caption>
            <thead>
              <tr class="border-b border-line-warm bg-oat-low text-ink-muted">
                <th scope="col" class="rounded-tl-xl px-4 py-2.5 font-semibold">采集时间</th>
                <th scope="col" class="px-4 py-2.5 font-semibold">眼别</th>
                <th scope="col" class="px-4 py-2.5 font-semibold">备注</th>
                <th scope="col" class="px-4 py-2.5 font-semibold">队列状态</th>
                <th scope="col" class="rounded-tr-xl px-4 py-2.5 font-semibold">归档报告</th>
              </tr>
            </thead>
            <tbody>
              <tr v-if="!overview?.images?.length">
                <td colspan="5" class="px-4 py-8 text-center text-ink-subtle">暂无采集记录。</td>
              </tr>
              <tr
                v-for="im in overview?.images || []"
                :key="im.image_id"
                class="border-b border-line-subtle hover:bg-cream-canvas/60"
              >
                <td class="tabular-nums px-4 py-3 whitespace-nowrap text-ink-muted">
                  {{ im.captured_utc?.slice(0, 19).replace("T", " ") }}
                </td>
                <td class="px-4 py-3 font-semibold text-ink-main">
                  {{ im.eye === "left" ? "左眼（OS）" : "右眼（OD）" }}
                </td>
                <td class="px-4 py-3 text-ink-muted">{{ im.note }}</td>
                <td class="px-4 py-3">
                  <span
                    v-if="im.status === 'pending'"
                    class="inline-flex items-center gap-1 rounded-full bg-apricot-soft px-2.5 py-0.5 text-xs font-semibold text-apricot-700"
                  >
                    <Clock class="h-3 w-3" />
                    待分析
                  </span>
                  <span
                    v-else
                    class="inline-flex items-center gap-1 rounded-full bg-sage-tint px-2.5 py-0.5 text-xs font-semibold text-sage-700"
                  >
                    <CheckCircle2 class="h-3 w-3" />
                    已归档
                  </span>
                </td>
                <td class="px-4 py-3">
                  <div v-if="im.report_urls" class="flex gap-3">
                    <button
                      v-if="im.report_urls.patient_report_url"
                      type="button"
                      class="inline-flex items-center gap-1 text-xs font-semibold text-sage-700 underline"
                      @click="openReportPreview(normalizeLocalReportUrl(im.report_urls.patient_report_url), '患者通俗解读单')"
                    >
                      <FileText class="h-3.5 w-3.5" />
                      <span>患者版</span>
                    </button>
                    <button
                      v-if="im.report_urls.doctor_report_url"
                      type="button"
                      class="inline-flex items-center gap-1 text-xs font-semibold text-apricot-700 underline"
                      @click="openReportPreview(normalizeLocalReportUrl(im.report_urls.doctor_report_url), '医生临床报告')"
                    >
                      <FileText class="h-3.5 w-3.5" />
                      <span>医生版</span>
                    </button>
                  </div>
                  <span v-else class="text-xs text-ink-subtle">待分析生成</span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </main>
  </div>
</template>
