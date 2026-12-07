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
import AppButton from "../components/ui/AppButton.vue";
import EmptyState from "../components/ui/EmptyState.vue";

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
  { value: "upload", label: "上传本机眼底彩照" },
  { value: "sample", label: "使用校准测试样片" },
];

const sampleOptions = [
  { value: "public_proxy", label: "常规复查样片（阴性对照）" },
  { value: "idrid_03", label: "中重度糖网样片（阳性对照）" },
];

const sampleThumbFailed = reactive({
  public_proxy: false,
  idrid_03: false,
});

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
    lookupTip.value = `未查到 ${clean} 的已有档案，填写姓名后采集任一眼别将自动建档。`;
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
    slot.msg = { type: "err", text: "请输入有效的 11 位患者手机号。" };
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
    slot.msg = { type: "ok", text: "已同步至 PACS 待分析队列。" };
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
  <div class="stable-scroll relative h-full overflow-y-auto bg-surface-pure">
    <OpticalLoader
      :visible="initialLoading"
      label="正在连接拍片室终端..."
    />

    <main class="mx-auto max-w-6xl space-y-7 px-5 py-7 sm:px-8">
      <!-- Patient Identity & Registration Section (open sheet, zero redundant outer box) -->
      <section class="border-b border-line-subtle pb-7">
        <div class="mb-5 flex flex-wrap items-center justify-between gap-3">
          <h1 class="text-title font-bold text-ink-main">受检者建档</h1>
          <div v-if="patients.length" class="flex flex-wrap items-center gap-1.5">
            <span class="mr-1 text-caption text-ink-subtle">已有档案</span>
            <button
              v-for="p in patients"
              :key="p.phone"
              type="button"
              class="m3-pressable tabular-nums rounded-chip px-2.5 py-1 text-caption font-medium transition-colors"
              :class="
                phone === p.phone
                  ? 'bg-sage-soft font-semibold text-sage-800'
                  : 'bg-oat-low text-ink-muted hover:bg-oat-surface hover:text-ink-main'
              "
              @click="lookup(p.phone)"
            >
              {{ p.name }} · {{ p.phone.slice(-4) }}
            </button>
          </div>
        </div>

        <div class="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-6">
          <div class="lg:col-span-2">
            <label for="capPhone" class="mb-1.5 block text-label font-medium text-ink-main">手机号</label>
            <div class="flex gap-2">
              <input id="capPhone" v-model="phone" type="tel" class="m3-field flex-1" />
              <AppButton
                variant="secondary"
                size="lg"
                @click="lookup(phone)"
              >
                <Search class="h-4 w-4" />
                <span>检索</span>
              </AppButton>
            </div>
          </div>

          <div class="lg:col-span-2">
            <label for="capName" class="mb-1.5 block text-label font-medium text-ink-main">姓名</label>
            <input id="capName" v-model="name" type="text" class="m3-field" />
          </div>

          <div>
            <label for="capAge" class="mb-1.5 block text-label font-medium text-ink-main">年龄</label>
            <input id="capAge" v-model.number="age" type="number" min="1" max="120" class="m3-field tabular-nums" />
          </div>

          <div>
            <AppSelect id="capGender" v-model="gender" label="性别" :options="genderOptions" />
          </div>

          <div class="sm:col-span-2 lg:col-span-3">
            <label for="capChronic" class="mb-1.5 block text-label font-medium text-ink-main">慢病史</label>
            <input id="capChronic" v-model="chronicHistory" type="text" placeholder="如：2型糖尿病、高血压" class="m3-field" />
          </div>

          <div class="sm:col-span-2 lg:col-span-3">
            <label for="capEyeHist" class="mb-1.5 block text-label font-medium text-ink-main">眼科史</label>
            <input id="capEyeHist" v-model="eyeHistory" type="text" placeholder="如：既往激光治疗、近视等" class="m3-field" />
          </div>
        </div>

        <p v-if="lookupTip" class="mt-3 rounded-block bg-apricot-tint px-4 py-2.5 text-label text-apricot-700">
          {{ lookupTip }}
        </p>
      </section>

      <!-- Dual Eye Optical Viewfinder Capture Slots -->
      <div class="grid grid-cols-1 gap-5 md:grid-cols-2">
        <section
          v-for="eyeKey in ['left', 'right']"
          :key="eyeKey"
          class="m3-surface flex flex-col justify-between rounded-card p-6"
        >
          <div class="space-y-4">
            <div class="flex items-center justify-between border-b border-line-subtle pb-3">
              <div class="flex items-center gap-2.5">
                <span class="flex h-7 w-7 items-center justify-center rounded-chip bg-oat-low text-ink-muted">
                  <Camera class="h-4 w-4" />
                </span>
                <h2 class="text-title-sm font-semibold text-ink-main">
                  {{ eyeKey === "left" ? "左眼 OS" : "右眼 OD" }}
                </h2>
              </div>
              <span
                v-if="(overview?.pending_eyes || []).includes(eyeKey)"
                class="inline-flex items-center gap-1 rounded-full bg-apricot-soft px-2.5 py-0.5 text-caption font-semibold text-apricot-700"
              >
                <Clock class="h-3.5 w-3.5" />
                待分析
              </span>
            </div>

            <!-- Optical Circular Retinal Viewfinder -->
            <div
              class="relative flex flex-col items-center justify-center rounded-block border-2 border-dashed bg-night-stage p-5 text-white transition-all"
              :class="
                slots[eyeKey].dragOver
                  ? 'border-sage-400 ring-4 ring-sage-500/25'
                  : 'border-white/15'
              "
              @dragover.prevent="slots[eyeKey].dragOver = true"
              @dragleave.prevent="slots[eyeKey].dragOver = false"
              @drop.prevent="onFileDrop(eyeKey, $event)"
            >
              <span class="absolute top-3 left-3 rounded-full bg-white/10 px-2.5 py-0.5 text-caption font-semibold tracking-wide text-stone-200">
                {{ eyeKey === "left" ? "OS" : "OD" }}
              </span>
              <span
                v-if="slots[eyeKey].dragOver"
                class="absolute top-3 right-3 rounded-chip bg-sage-600 px-2.5 py-0.5 text-caption font-semibold text-accent-ink"
              >
                松开以载入照片
              </span>

              <!-- Corner Viewfinder Brackets -->
              <div class="relative flex size-44 items-center justify-center sm:size-52">
                <span class="pointer-events-none absolute top-0 left-0 h-4 w-4 rounded-tl-chip border-t-2 border-l-2 border-white/30" aria-hidden="true" />
                <span class="pointer-events-none absolute top-0 right-0 h-4 w-4 rounded-tr-chip border-t-2 border-r-2 border-white/30" aria-hidden="true" />
                <span class="pointer-events-none absolute bottom-0 left-0 h-4 w-4 rounded-bl-chip border-b-2 border-l-2 border-white/30" aria-hidden="true" />
                <span class="pointer-events-none absolute right-0 bottom-0 h-4 w-4 rounded-br-chip border-r-2 border-b-2 border-white/30" aria-hidden="true" />

                <div
                  class="relative flex h-full w-full items-center justify-center overflow-hidden rounded-full border-2 border-white/20 bg-black shadow-inner"
                >
                  <img
                    v-if="slots[eyeKey].source === 'upload' && slots[eyeKey].preview"
                    :src="slots[eyeKey].preview"
                    :alt="`${eyeKey === 'left' ? '左眼' : '右眼'}待上传预览`"
                    class="h-full w-full object-cover"
                  />
                  <img
                    v-else-if="slots[eyeKey].source === 'sample' && !sampleThumbFailed[slots[eyeKey].sampleId]"
                    :src="`/v1/demo/sample/${slots[eyeKey].sampleId}`"
                    :alt="`${eyeKey === 'left' ? '左眼' : '右眼'}校准样片预览`"
                    class="h-full w-full object-cover opacity-90"
                    @error="sampleThumbFailed[slots[eyeKey].sampleId] = true"
                  />
                  <div v-else class="px-4 text-center">
                    <div
                      class="mx-auto mb-2 h-12 w-12 rounded-full border border-apricot-500/50 bg-radial from-apricot-500/40 via-apricot-700/20 to-transparent"
                      aria-hidden="true"
                    />
                    <p class="text-caption font-medium text-stone-300">
                      {{ slots[eyeKey].dragOver ? "松开以载入照片" : "拖放或选择眼底照" }}
                    </p>
                  </div>

                  <!-- Subtle Optical Crosshair -->
                  <span class="pointer-events-none absolute top-1/2 right-4 left-4 h-px bg-white/15" aria-hidden="true" />
                  <span class="pointer-events-none absolute top-4 bottom-4 left-1/2 w-px bg-white/15" aria-hidden="true" />
                </div>
              </div>

              <div v-if="slots[eyeKey].source === 'upload'" class="mt-3">
                <label
                  :for="`file-${eyeKey}`"
                  class="m3-pressable inline-flex min-h-8 cursor-pointer items-center gap-2 rounded-full bg-white/15 px-4 py-1 text-caption font-semibold text-white backdrop-blur-xs hover:bg-white/25"
                >
                  <Upload class="h-3.5 w-3.5" />
                  <span>{{ slots[eyeKey].preview ? "更换照片" : "选择或拖拽照片" }}</span>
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
              label="图像来源"
              :options="sourceOptions"
            />

            <AppSelect
              v-if="slots[eyeKey].source === 'sample'"
              :id="`sample-${eyeKey}`"
              v-model="slots[eyeKey].sampleId"
              label="校准样片"
              :options="sampleOptions"
            />

            <div>
              <label :for="`note-${eyeKey}`" class="mb-1.5 block text-label font-medium text-ink-main">备注</label>
              <input :id="`note-${eyeKey}`" v-model="slots[eyeKey].note" type="text" class="m3-field" />
            </div>
          </div>

          <div class="mt-5 space-y-2.5">
            <AppButton
              variant="primary"
              size="lg"
              class="w-full"
              :disabled="slots[eyeKey].busy"
              @click="syncEye(eyeKey)"
            >
              {{
                slots[eyeKey].busy
                  ? "同步中..."
                  : `同步${eyeKey === "left" ? "左眼 OS" : "右眼 OD"}影像`
              }}
            </AppButton>

            <Transition name="collapse-fade">
              <div
                v-if="slots[eyeKey].msg.text"
                role="status"
                class="rounded-block border px-4 py-3 text-label font-medium"
                :class="
                  slots[eyeKey].msg.type === 'ok'
                    ? 'border-sage-200 bg-sage-tint text-sage-800'
                    : 'border-rose-line bg-rose-soft text-rose-700'
                "
              >
                <p>{{ slots[eyeKey].msg.text }}</p>
                <div v-if="slots[eyeKey].msg.type === 'ok'" class="mt-2.5 flex flex-wrap gap-2">
                  <AppButton variant="primary" size="sm" @click="goDoctorWithPatient">
                    <Stethoscope class="h-3.5 w-3.5" />
                    <span>医生端分析</span>
                  </AppButton>
                  <AppButton variant="secondary" size="sm" @click="goPatientWithCurrent">
                    <HeartHandshake class="h-3.5 w-3.5 text-apricot-700" />
                    <span>患者端查看</span>
                  </AppButton>
                </div>
              </div>
            </Transition>
          </div>
        </section>
      </div>

      <!-- Synchronized PACS Table -->
      <section class="m3-surface rounded-card p-6">
        <div class="mb-4 flex flex-wrap items-center justify-between gap-2">
          <h2 class="text-title-sm font-semibold text-ink-main">PACS 同步记录</h2>
          <span v-if="overview?.patient" class="tabular-nums text-label text-ink-muted">
            {{ overview.patient.name }} · {{ overview.images?.length || 0 }} 条
          </span>
        </div>

        <EmptyState
          v-if="!overview?.images?.length"
          variant="archive"
          title="暂无采集记录"
        />

        <div v-else class="overflow-hidden rounded-block border border-line-subtle">
          <div class="overflow-x-auto">
            <table class="w-full border-collapse text-left text-label sm:text-body-sm">
              <caption class="sr-only">当前患者院内影像同步队列</caption>
              <thead>
                <tr class="border-b border-line-warm bg-oat-low text-ink-muted">
                  <th scope="col" class="sticky left-0 z-10 bg-oat-low px-4 py-3 font-semibold">采集时间</th>
                  <th scope="col" class="px-4 py-3 font-semibold">眼别</th>
                  <th scope="col" class="px-4 py-3 font-semibold">备注</th>
                  <th scope="col" class="px-4 py-3 font-semibold">状态</th>
                  <th scope="col" class="px-4 py-3 font-semibold">报告</th>
                </tr>
              </thead>
              <tbody>
                <tr
                  v-for="im in overview.images"
                  :key="im.image_id"
                  class="group border-b border-line-subtle bg-card-warm transition-colors last:border-b-0 hover:bg-oat-low/60"
                >
                  <td class="tabular-nums sticky left-0 z-10 bg-card-warm px-4 py-3 whitespace-nowrap text-ink-muted transition-colors group-hover:bg-oat-low/60">
                    {{ im.captured_utc?.slice(0, 19).replace("T", " ") }}
                  </td>
                  <td class="px-4 py-3 whitespace-nowrap font-semibold text-ink-main">
                    {{ im.eye === "left" ? "左眼 OS" : "右眼 OD" }}
                  </td>
                  <td class="px-4 py-3 text-ink-muted">{{ im.note }}</td>
                  <td class="px-4 py-3 whitespace-nowrap">
                    <span
                      v-if="im.status === 'pending'"
                      class="inline-flex items-center gap-1 rounded-full bg-apricot-soft px-2.5 py-0.5 text-caption font-semibold text-apricot-700"
                    >
                      <Clock class="h-3 w-3" />
                      待分析
                    </span>
                    <span
                      v-else
                      class="inline-flex items-center gap-1 rounded-full bg-sage-tint px-2.5 py-0.5 text-caption font-semibold text-sage-700"
                    >
                      <CheckCircle2 class="h-3 w-3" />
                      已归档
                    </span>
                  </td>
                  <td class="px-4 py-3 whitespace-nowrap">
                    <div v-if="im.report_urls" class="flex flex-wrap gap-2">
                      <AppButton
                        v-if="im.report_urls.patient_report_url"
                        variant="secondary"
                        size="sm"
                        @click="openReportPreview(normalizeLocalReportUrl(im.report_urls.patient_report_url), '患者通俗解读单')"
                      >
                        <FileText class="h-3.5 w-3.5 text-sage-700" />
                        <span>患者版</span>
                      </AppButton>
                      <AppButton
                        v-if="im.report_urls.doctor_report_url"
                        variant="secondary"
                        size="sm"
                        @click="openReportPreview(normalizeLocalReportUrl(im.report_urls.doctor_report_url), '医生临床报告')"
                      >
                        <FileText class="h-3.5 w-3.5 text-apricot-700" />
                        <span>医生版</span>
                      </AppButton>
                    </div>
                    <span v-else class="text-caption text-ink-subtle">—</span>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </main>
  </div>
</template>
