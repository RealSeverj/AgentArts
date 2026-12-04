<script setup>
import { nextTick, ref, watch } from "vue";
import {
  Send,
  ShieldCheck,
  AlertTriangle,
  Sparkles,
  ChevronDown,
  ChevronUp,
  FileText,
  BookOpen,
  GitBranch,
} from "lucide-vue-next";
import { renderSafeMarkdown } from "../utils/safeMarkdown";

const props = defineProps({
  role: {
    type: String,
    required: true,
  },
  backend: {
    type: String,
    required: true,
  },
  messages: {
    type: Array,
    default: () => [],
  },
  sending: {
    type: Boolean,
    default: false,
  },
});

const emit = defineEmits(["send", "openReport"]);

const inputText = ref("");
const chatScrollRef = ref(null);
const expandedTrace = ref({});

const patientPresets = [
  {
    label: "左眼最新报告（自动测新片+跨期对比）",
    action: "report_or_diagnose",
    eye: "left",
    query: "你能帮我看一下我左眼的最新报告吗？",
  },
  {
    label: "右眼检查结果",
    action: "report_or_diagnose",
    eye: "right",
    query: "你能帮我解读一下我的右眼当前是什么情况吗？",
  },
  {
    label: "突然眼前有黑影飘和闪光感",
    action: "symptom",
    eye: "auto",
    query: "我今早起床突然觉得眼前有黑影飘，还有点闪光感，这是咋回事呀？",
  },
  {
    label: "青光眼怎么发生的？平时注意什么",
    action: "education",
    eye: "auto",
    query: "青光眼一般是怎么发生的呀，平常要注意些什么呢？",
  },
  {
    label: "体检写了豹纹状眼底要紧吗",
    action: "education",
    eye: "auto",
    query: "体检报告写了豹纹状眼底和玻璃膜疣是什么意思，严不严重？",
  },
];

const doctorPresets = [
  {
    label: "调取会诊患者概览",
    action: "bind",
    eye: "auto",
    query: "查询会诊患者档案与院内影像状态",
  },
  {
    label: "辅助诊断患者左眼待分析影像",
    action: "report_or_diagnose",
    eye: "left",
    query: "请你辅助诊断一下病人左眼的病情",
  },
  {
    label: "调出患者全部已归档临床报告",
    action: "auto",
    eye: "auto",
    query: "请你帮我调出病人已经完成的临床报告",
  },
  {
    label: "激光瘢痕（LS）与糖网复核边界",
    action: "education",
    eye: "auto",
    query: "请说明检出激光瘢痕 LS 时的临床解读边界与复核注意事项",
  },
];

watch(
  () => props.messages.length,
  async () => {
    await nextTick();
    if (chatScrollRef.value) {
      chatScrollRef.value.scrollTop = chatScrollRef.value.scrollHeight;
    }
  }
);

function toggleTrace(id) {
  expandedTrace.value[id] = !expandedTrace.value[id];
}

function levelChipClass(level) {
  const map = {
    L4: "bg-red-100 text-red-900 border-red-200",
    L3: "bg-orange-100 text-orange-900 border-orange-200",
    L2: "bg-amber-100 text-amber-900 border-amber-200",
    L1: "bg-sage-soft text-sage-700 border-sage-soft",
    L0: "bg-oat-surface text-ink-muted border-line-warm",
  };
  return map[level] || map.L0;
}

function submitInput() {
  const text = inputText.value.trim();
  if (!text || props.sending) return;
  inputText.value = "";
  emit("send", { query: text, action: "auto" });
}

function onKeydown(event) {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    submitInput();
  }
}
</script>

<template>
  <section
    aria-label="智能体对话工作区"
    class="flex h-[calc(100vh-118px)] min-h-[620px] flex-col rounded-3xl border border-line-warm bg-card-warm shadow-xs"
  >
    <!-- Header Banner -->
    <div class="flex flex-wrap items-center justify-between gap-2 border-b border-line-warm px-5 py-3.5">
      <div>
        <h2 class="text-base font-bold text-ink-main">
          {{ role === "doctor" ? "医生端 · 临床辅助会诊多智能体" : "患者端 · 温暖个人眼健康管家" }}
        </h2>
        <p class="text-xs text-ink-muted">
          {{
            backend === "cloud"
              ? "当前由华为云 AgentArts 多智能体协同处理，患者姓名与手机号仅保留在本机，不上传云端"
              : "当前运行在本地离线多智能体兜底模式，同样支持完整报告解读与知识库溯源"
          }}
        </p>
      </div>

      <span class="inline-flex items-center gap-1.5 rounded-full bg-sage-tint px-3 py-1 text-xs font-semibold text-sage-700">
        <ShieldCheck class="h-3.5 w-3.5" />
        <span>{{ backend === "cloud" ? "隐私脱敏已开启" : "本地安全运行" }}</span>
      </span>
    </div>

    <!-- Chat Messages -->
    <div
      ref="chatScrollRef"
      aria-live="polite"
      class="flex-1 space-y-4 overflow-y-auto bg-cream-canvas/60 px-4 py-5 sm:px-6"
    >
      <div
        v-for="msg in messages"
        :key="msg.id"
        class="flex flex-col"
        :class="msg.who === 'user' ? 'items-end' : 'items-start'"
      >
        <!-- User Bubble -->
        <div
          v-if="msg.who === 'user'"
          class="max-w-[85%] rounded-3xl rounded-br-lg bg-sage-600 px-4 py-3 text-sm text-white shadow-xs sm:max-w-[75%]"
        >
          {{ msg.text }}
        </div>

        <!-- Agent Card -->
        <article
          v-else
          class="w-full max-w-[92%] rounded-3xl rounded-bl-lg border bg-white p-4 text-sm text-ink-main shadow-xs sm:max-w-[85%] sm:p-5"
          :class="msg.urgent_detected ? 'border-red-300 ring-2 ring-red-100' : 'border-line-warm'"
        >
          <!-- Urgent Banner -->
          <div
            v-if="msg.urgent_detected"
            class="mb-3 flex items-start gap-2.5 rounded-2xl bg-red-50 px-3.5 py-2.5 text-xs font-semibold text-red-900"
          >
            <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
            <span>已触发眼科急症警示信号，请优先按照下方急诊指引立即就医排查。</span>
          </div>

          <!-- Top Metadata Chips -->
          <div v-if="msg.clinical_level || msg.llm_status === 'generated'" class="mb-2.5 flex flex-wrap items-center gap-2">
            <span
              v-if="msg.clinical_level"
              class="rounded-full border px-2.5 py-0.5 text-xs font-bold"
              :class="levelChipClass(msg.clinical_level)"
            >
              分诊级别 {{ msg.clinical_level }}
            </span>
            <span
              v-if="msg.llm_status === 'generated'"
              class="inline-flex items-center gap-1 rounded-full bg-apricot-tint px-2.5 py-0.5 text-[11px] font-medium text-apricot-700"
            >
              <Sparkles class="h-3 w-3" />
              {{ backend === "cloud" ? "AgentArts + DeepSeek 协同解读" : "DeepSeek 辅助解读" }}
            </span>
          </div>

          <!-- Safe Markdown Content -->
          <div class="md-prose text-[14.5px] leading-relaxed text-ink-main" v-html="renderSafeMarkdown(msg.text)" />

          <!-- Report Quick Card -->
          <div
            v-if="msg.reportUrl"
            class="mt-3.5 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-apricot-soft bg-apricot-tint px-4 py-3"
          >
            <div class="text-xs">
              <p class="font-bold text-ink-main">
                {{ role === "doctor" ? "临床辅助诊断与四类病灶 A4 报告已就绪" : "您的专属眼健康图文解读单已生成" }}
              </p>
              <p class="text-ink-muted">支持院内原图/病灶热区对照查看与一键导出 A4 PDF</p>
            </div>
            <button
              type="button"
              class="inline-flex min-h-10 items-center gap-1.5 rounded-full bg-apricot-500 px-4 text-xs font-bold text-white transition-colors hover:bg-apricot-700"
              @click="emit('openReport', { url: msg.reportUrl, title: role === 'doctor' ? '临床辅助诊断 A4 报告' : '个人眼健康解读单' })"
            >
              <FileText class="h-4 w-4" />
              <span>打开图文报告 / PDF</span>
            </button>
          </div>

          <!-- Collapsible Agent Trace & Citations -->
          <div v-if="msg.agent_trace?.length || msg.citations?.length" class="mt-3 border-t border-line-warm/80 pt-2.5">
            <button
              type="button"
              class="inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold text-ink-muted transition-colors hover:bg-oat-surface hover:text-ink-main"
              :aria-expanded="Boolean(expandedTrace[msg.id])"
              @click="toggleTrace(msg.id)"
            >
              <GitBranch class="h-3.5 w-3.5 text-sage-600" />
              <span>
                多智能体协作轨迹（{{ msg.agent_trace?.length || 0 }} 步）与知识溯源（{{ msg.citations?.length || 0 }} 条）
              </span>
              <ChevronUp v-if="expandedTrace[msg.id]" class="h-3.5 w-3.5" />
              <ChevronDown v-else class="h-3.5 w-3.5" />
            </button>

            <div v-if="expandedTrace[msg.id]" class="mt-2.5 space-y-2.5 rounded-2xl bg-cream-canvas p-3 text-xs">
              <ol v-if="msg.agent_trace?.length" class="space-y-1.5">
                <li v-for="(step, idx) in msg.agent_trace" :key="idx" class="flex items-start gap-2">
                  <span class="mt-1 h-2 w-2 shrink-0 rounded-full bg-sage-600" aria-hidden="true" />
                  <div>
                    <span class="font-bold text-sage-700">{{ step.agent }}</span>
                    <span class="text-ink-muted">：{{ step.summary }}</span>
                  </div>
                </li>
              </ol>

              <div v-if="msg.citations?.length" class="border-t border-line-warm pt-2">
                <div class="mb-1.5 flex items-center gap-1 font-bold text-ink-main">
                  <BookOpen class="h-3.5 w-3.5 text-apricot-700" />
                  <span>医学知识库引用依据</span>
                </div>
                <ul class="space-y-1">
                  <li v-for="c in msg.citations" :key="c.code" class="flex flex-wrap items-center gap-1.5 text-ink-muted">
                    <span class="rounded-full bg-sage-tint px-2 py-0.5 text-[11px] font-semibold text-sage-700">
                      {{ c.code }}
                    </span>
                    <span class="font-medium text-ink-main">{{ c.title }}</span>
                    <span class="text-[11px] text-ink-subtle">（{{ c.doc }}）</span>
                  </li>
                </ul>
              </div>
            </div>
          </div>
        </article>
      </div>

      <!-- Loading Indicator -->
      <div v-if="sending" class="flex items-start">
        <div class="rounded-3xl rounded-bl-lg border border-line-warm bg-white px-4 py-3 text-xs font-medium text-ink-muted shadow-xs">
          多智能体正在协同分析与检索医学知识库，请稍候...
        </div>
      </div>
    </div>

    <!-- Presets & Composer -->
    <div class="border-t border-line-warm bg-card-warm px-4 py-3 sm:px-5">
      <div class="mb-2.5 flex flex-wrap gap-1.5">
        <button
          v-for="preset in role === 'doctor' ? doctorPresets : patientPresets"
          :key="preset.label"
          type="button"
          :disabled="sending"
          class="rounded-full border border-line-warm bg-oat-surface px-3 py-1 text-xs font-medium text-ink-main transition-colors hover:bg-sage-soft hover:text-sage-700 disabled:opacity-50"
          @click="emit('send', preset)"
        >
          {{ preset.label }}
        </button>
      </div>

      <form class="flex items-end gap-2.5" @submit.prevent="submitInput">
        <div class="flex-1">
          <label for="chatComposerInput" class="sr-only">输入您想咨询的问题</label>
          <input
            id="chatComposerInput"
            v-model="inputText"
            type="text"
            :disabled="sending"
            :placeholder="
              role === 'doctor'
                ? '例如：请辅助诊断左眼影像，或询问临床标签边界...'
                : '例如：帮我看下左眼最新报告，或咨询眼部不适与护眼问题...'
            "
            class="min-h-12 w-full rounded-2xl border border-line-warm bg-white px-4 text-base text-ink-main placeholder:text-ink-subtle"
            @keydown="onKeydown"
          />
        </div>
        <button
          type="submit"
          :disabled="sending || !inputText.trim()"
          class="inline-flex min-h-12 shrink-0 items-center gap-1.5 rounded-2xl bg-sage-600 px-5 text-sm font-bold text-white transition-colors hover:bg-sage-700 disabled:opacity-50"
        >
          <Send class="h-4 w-4" />
          <span>发送</span>
        </button>
      </form>
    </div>
  </section>
</template>
