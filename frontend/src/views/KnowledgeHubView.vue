<script setup>
import { computed, onMounted, ref } from "vue";
import { useRouter } from "vue-router";
import {
  BookOpen,
  Sparkles,
  Search,
  Trash2,
  ArrowUpRight,
  Stethoscope,
  HeartHandshake,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Plus,
  Loader2,
  ShieldCheck,
} from "lucide-vue-next";
import {
  deleteKnowledgeEntry,
  listKnowledgeEntries,
  saveKnowledgeEntry,
  streamCurateKnowledge,
} from "../api/portal";
import { renderSafeMarkdown } from "../utils/safeMarkdown";
import OpticalLoader from "../components/ui/OpticalLoader.vue";
import AppCheckbox from "../components/ui/AppCheckbox.vue";
import RichMediaCards from "../components/ui/RichMediaCards.vue";

const router = useRouter();

const initialLoading = ref(true);
const loadingList = ref(false);
const items = ref([]);
const customCount = ref(0);

const perspective = ref("patient"); // patient | doctor
const activeCategory = ref("all");
const searchQuery = ref("");
const expandedCodes = ref({});
const confirmDeleteCode = ref("");
const deletingCode = ref("");

// Agent Curation Studio state
const curateOpen = ref(false);
const curateTopic = ref("");
const curateCategory = ref("auto");
const curateAllowNetwork = ref(true);
const curating = ref(false);
const curateSteps = ref([]);
const curateDraft = ref(null);
const curateError = ref("");
const publishing = ref(false);
const statusBanner = ref("");

const categories = [
  { id: "all", label: "全部条目" },
  { id: "dr", label: "糖网与微血管" },
  { id: "glaucoma", label: "青光眼与视盘" },
  { id: "macula", label: "黄斑病变" },
  { id: "urgent", label: "急诊红线" },
  { id: "myopia", label: "高度近视" },
  { id: "anterior", label: "干眼与眼表" },
  { id: "general", label: "质控与通则" },
];

const topicPresets = [
  "糖尿病视网膜病变控糖与复查指南",
  "高杯盘比与青光眼眼压筛查",
  "黄斑水肿与阿姆斯勒方格居家自测",
  "干眼症物理热敷与睑板腺护理",
  "高度近视视网膜裂孔预防",
];

const perspectiveIndex = computed(() => (perspective.value === "doctor" ? 1 : 0));

const categoryLabelMap = computed(() => {
  const map = {};
  for (const c of categories) map[c.id] = c.label;
  return map;
});

const visibleItems = computed(() => {
  const q = searchQuery.value.trim().toLowerCase();
  const cat = activeCategory.value;
  return (items.value || []).filter((it) => {
    if (cat !== "all" && it.category !== cat) return false;
    if (!q) return true;
    const blob = `${it.code} ${it.title} ${it.doc} ${it.patient_content} ${it.clinical_content} ${(it.keywords || []).join(" ")}`.toLowerCase();
    return blob.includes(q);
  });
});

async function refreshKnowledge({ initial = false } = {}) {
  if (initial) initialLoading.value = true;
  else loadingList.value = true;
  try {
    const res = await listKnowledgeEntries();
    items.value = res.items || [];
    customCount.value = res.custom_count || 0;
  } catch {
    items.value = [];
  } finally {
    initialLoading.value = false;
    loadingList.value = false;
  }
}

async function runAgentCuration() {
  const topic = curateTopic.value.trim();
  if (!topic || curating.value) return;
  curating.value = true;
  curateError.value = "";
  curateDraft.value = null;
  curateSteps.value = [];
  statusBanner.value = "";

  try {
    await streamCurateKnowledge(
      {
        topic,
        category: curateCategory.value,
        allow_network: curateAllowNetwork.value,
      },
      {
        onTrace: (st) => {
          curateSteps.value = [...curateSteps.value, st];
        },
        onDraft: (payload) => {
          if (payload?.draft) curateDraft.value = payload.draft;
        },
        onDone: (payload) => {
          if (payload?.draft) curateDraft.value = payload.draft;
        },
        onError: (err) => {
          curateError.value = err?.message || "Agent 采集流程异常，请稍后重试。";
        },
      },
    );
  } catch (err) {
    curateError.value = err?.message || "无法连接知识编撰服务，请确认本地后端已启动。";
  } finally {
    curating.value = false;
  }
}

async function publishDraft() {
  if (!curateDraft.value || publishing.value) return;
  publishing.value = true;
  curateError.value = "";
  try {
    const res = await saveKnowledgeEntry(curateDraft.value);
    if (res?.entry) {
      statusBanner.value = `已将「${res.entry.title}」（${res.entry.code}）写入实时智库，患者与医生工作站现已可直接检索引用。`;
      curateDraft.value = null;
      curateTopic.value = "";
      curateSteps.value = [];
      curateOpen.value = false;
      await refreshKnowledge();
    }
  } catch (err) {
    curateError.value = err?.message || "发布失败，请检查条目内容。";
  } finally {
    publishing.value = false;
  }
}

async function removeCustomEntry(code) {
  if (confirmDeleteCode.value !== code) {
    confirmDeleteCode.value = code;
    return;
  }
  deletingCode.value = code;
  try {
    await deleteKnowledgeEntry(code);
    confirmDeleteCode.value = "";
    statusBanner.value = `已移除自整理知识条目 ${code}。`;
    await refreshKnowledge();
  } catch (err) {
    statusBanner.value = err?.message || "删除失败。";
  } finally {
    deletingCode.value = "";
  }
}

function toggleExpand(code) {
  expandedCodes.value = {
    ...expandedCodes.value,
    [code]: !expandedCodes.value[code],
  };
}

function askAssistantAbout(item) {
  const prompt = `请结合知识库条目 [${item.code}]《${item.title}》，为我进一步解读重点与日常注意要点。`;
  if (perspective.value === "doctor") {
    router.push({ path: "/doctor", query: { q: prompt } });
  } else {
    router.push({ path: "/patient", query: { q: prompt } });
  }
}

function entryContent(item) {
  return perspective.value === "doctor" ? item.clinical_content : item.patient_content;
}

onMounted(() => refreshKnowledge({ initial: true }));
</script>

<template>
  <div class="stable-scroll relative h-full overflow-y-auto bg-cream-canvas">
    <OpticalLoader
      :visible="initialLoading"
      label="正在加载活体眼科知识库..."
      sublabel="同步临床诊疗指南与 Agent 自主采集百科"
    />

    <div class="mx-auto max-w-6xl space-y-5 px-4 py-6 pb-20 sm:px-6 md:pb-10">
      <!-- Hero Banner & Perspective Switcher -->
      <header class="m3-surface rounded-[28px] bg-gradient-to-br from-card-warm via-card-warm to-sage-tint/45 p-6">
        <div class="flex flex-wrap items-start justify-between gap-4">
          <div class="max-w-2xl">
            <div class="flex flex-wrap items-center gap-2">
              <span class="inline-flex items-center gap-1.5 rounded-full bg-sage-soft px-3 py-1 text-[11px] font-bold text-sage-800">
                <BookOpen class="h-3.5 w-3.5" />
                <span>Agent 共管眼科知识库</span>
              </span>
              <span class="tabular-nums rounded-full bg-oat-low px-2.5 py-0.5 text-[11px] font-medium text-ink-muted">
                共 {{ items.length }} 条知识 · Agent 自主增补 {{ customCount }} 条
              </span>
            </div>
            <h1 class="mt-3 text-xl font-bold tracking-tight text-ink-main sm:text-2xl">
              医患双视角循证眼科智库与富媒体科普中心
            </h1>
            <p class="mt-1.5 text-xs leading-relaxed text-ink-muted sm:text-sm">
              同时服务患者日常科普与医生临床快速查阅。内置指南与 Agent 实时采集的新知识、B 站科普视频与文献卡片，将在发布后立即接入患者管家与医生会诊助手引用链。
            </p>
          </div>

          <div class="flex flex-col items-stretch gap-2.5 sm:items-end">
            <!-- Perspective Sliding Pill Toggle -->
            <div class="relative grid grid-cols-2 rounded-full border border-line-warm bg-oat-low p-1">
              <span
                aria-hidden="true"
                class="pointer-events-none absolute top-1 bottom-1 left-1 w-[calc(50%-2px)] rounded-full bg-sage-600 shadow-2xs transition-transform duration-300 ease-[cubic-bezier(0.2,0,0,1)]"
                :style="{ transform: `translateX(${perspectiveIndex * 100}%)` }"
              />
              <button
                type="button"
                class="relative z-10 inline-flex min-h-8 items-center justify-center gap-1.5 rounded-full px-3.5 text-xs font-semibold transition-colors"
                :class="perspective === 'patient' ? 'text-white' : 'text-ink-muted hover:text-ink-main'"
                @click="perspective = 'patient'"
              >
                <HeartHandshake class="h-3.5 w-3.5" />
                <span>患者科普视角</span>
              </button>
              <button
                type="button"
                class="relative z-10 inline-flex min-h-8 items-center justify-center gap-1.5 rounded-full px-3.5 text-xs font-semibold transition-colors"
                :class="perspective === 'doctor' ? 'text-white' : 'text-ink-muted hover:text-ink-main'"
                @click="perspective = 'doctor'"
              >
                <Stethoscope class="h-3.5 w-3.5" />
                <span>医生临床视角</span>
              </button>
            </div>

            <button
              type="button"
              class="m3-pressable inline-flex min-h-10 items-center justify-center gap-1.5 rounded-full bg-apricot-500 px-4 text-xs font-bold text-white shadow-xs hover:bg-apricot-700"
              @click="curateOpen = !curateOpen"
            >
              <Sparkles class="h-3.5 w-3.5" />
              <span>{{ curateOpen ? "收起 Agent 采集工坊" : "让 Agent 自主采集新知识" }}</span>
              <ChevronUp v-if="curateOpen" class="h-3.5 w-3.5" />
              <ChevronDown v-else class="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div
          v-if="statusBanner"
          class="mt-4 flex items-center justify-between gap-3 rounded-2xl border border-sage-300 bg-sage-tint px-4 py-2.5 text-xs font-medium text-sage-800"
        >
          <div class="flex items-center gap-2">
            <CheckCircle2 class="h-4 w-4 shrink-0 text-sage-700" />
            <span>{{ statusBanner }}</span>
          </div>
          <button type="button" class="text-[11px] font-bold underline" @click="statusBanner = ''">
            关闭
          </button>
        </div>
      </header>

      <!-- Expandable Agent Autonomous Curation Studio -->
      <div
        class="grid transition-all duration-300 ease-[cubic-bezier(0.2,0,0,1)]"
        :class="curateOpen ? 'grid-rows-[1fr] opacity-100' : 'grid-rows-[0fr] opacity-0'"
      >
        <div class="overflow-hidden">
          <section class="m3-surface rounded-[28px] border border-apricot-soft bg-white p-6">
            <div class="flex flex-wrap items-center justify-between gap-3 border-b border-line-subtle pb-4">
              <div>
                <h2 class="flex items-center gap-2 text-base font-bold text-ink-main">
                  <Sparkles class="h-4 w-4 text-apricot-700" />
                  <span>Agent 自主知识检索与双端编撰工坊</span>
                </h2>
                <p class="mt-0.5 text-xs text-ink-muted">
                  输入任意眼科专题，Agent 将自动检索医学文献与 B 站科普视频，合成患者通俗版与医生循证版双草稿并完成合规审查。
                </p>
              </div>
              <span class="inline-flex items-center gap-1 rounded-full bg-oat-low px-3 py-1 text-[11px] font-medium text-ink-muted">
                <ShieldCheck class="h-3.5 w-3.5 text-sage-700" />
                脱敏检索 · 发布前可审校编辑
              </span>
            </div>

            <div class="mt-4 space-y-3">
              <div class="flex flex-col gap-2.5 sm:flex-row">
                <input
                  v-model="curateTopic"
                  type="text"
                  placeholder="输入想要补充的眼科专题，例如：飞蚊症与视网膜裂孔鉴别..."
                  class="m3-field flex-1"
                  :disabled="curating"
                  @keydown.enter.prevent="runAgentCuration"
                />
                <select
                  v-model="curateCategory"
                  aria-label="知识分类"
                  class="m3-field sm:w-44"
                  :disabled="curating"
                >
                  <option value="auto">自动识别分类</option>
                  <option v-for="c in categories.slice(1)" :key="c.id" :value="c.id">
                    {{ c.label }}
                  </option>
                </select>
                <button
                  type="button"
                  :disabled="curating || !curateTopic.trim()"
                  class="m3-pressable inline-flex min-h-11 items-center justify-center gap-2 rounded-full bg-sage-600 px-5 text-xs font-bold text-white hover:bg-sage-700 disabled:opacity-45"
                  @click="runAgentCuration"
                >
                  <Loader2 v-if="curating" class="h-4 w-4 animate-spin" />
                  <Plus v-else class="h-4 w-4" />
                  <span>{{ curating ? "正在采集中..." : "启动自主采集" }}</span>
                </button>
              </div>

              <div class="flex flex-wrap items-center justify-between gap-3">
                <div class="flex flex-wrap gap-1.5">
                  <button
                    v-for="preset in topicPresets"
                    :key="preset"
                    type="button"
                    class="rounded-full border border-line-warm bg-oat-low px-3 py-1 text-[11px] font-medium text-ink-muted transition hover:border-sage-500 hover:bg-sage-tint hover:text-sage-800"
                    @click="curateTopic = preset"
                  >
                    {{ preset }}
                  </button>
                </div>
                <AppCheckbox
                  id="curateNetToggle"
                  v-model="curateAllowNetwork"
                  label="实时联网检索 B 站与科普文献"
                />
              </div>

              <!-- Live SSE Progress Steps -->
              <div v-if="curateSteps.length" class="grid grid-cols-1 gap-2 rounded-2xl bg-oat-low/75 p-3.5 sm:grid-cols-2 lg:grid-cols-4">
                <div
                  v-for="(st, idx) in curateSteps"
                  :key="idx"
                  class="rounded-xl bg-white p-2.5 text-xs ring-1 ring-line-subtle"
                >
                  <div class="font-bold text-sage-800">{{ st.agent }}</div>
                  <div class="mt-1 text-[11px] leading-snug text-ink-muted">{{ st.summary }}</div>
                </div>
              </div>

              <p v-if="curateError" class="rounded-2xl bg-[#FDECEB] px-4 py-2.5 text-xs font-semibold text-[#9E2A2B]">
                {{ curateError }}
              </p>

              <!-- Editable Curated Draft Preview -->
              <div v-if="curateDraft" class="space-y-4 rounded-2xl border border-sage-300 bg-sage-tint/35 p-4">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <div class="flex flex-wrap items-center gap-2">
                    <code class="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-bold text-sage-800 ring-1 ring-sage-300">
                      {{ curateDraft.code }}
                    </code>
                    <span class="rounded-full bg-apricot-soft px-2.5 py-0.5 text-[11px] font-bold text-apricot-700">
                      待审核发布草稿
                    </span>
                  </div>
                  <button
                    type="button"
                    :disabled="publishing"
                    class="m3-pressable inline-flex min-h-9 items-center gap-1.5 rounded-full bg-sage-600 px-4 text-xs font-bold text-white hover:bg-sage-700 disabled:opacity-50"
                    @click="publishDraft"
                  >
                    <CheckCircle2 class="h-3.5 w-3.5" />
                    <span>{{ publishing ? "写入智库中..." : "确认并发布到双端知识库" }}</span>
                  </button>
                </div>

                <div>
                  <label class="mb-1 block text-[11px] font-bold text-ink-muted">条目标题</label>
                  <input v-model="curateDraft.title" type="text" class="m3-field !min-h-10 !text-xs font-semibold" />
                </div>

                <div class="grid grid-cols-1 gap-3 lg:grid-cols-2">
                  <div>
                    <label class="mb-1 block text-[11px] font-bold text-sage-800">患者科普视角正文（可编辑）</label>
                    <textarea
                      v-model="curateDraft.patient_content"
                      rows="6"
                      class="w-full rounded-2xl border border-line-warm bg-white p-3 text-xs leading-relaxed text-ink-main focus:border-sage-600 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label class="mb-1 block text-[11px] font-bold text-apricot-700">医生临床参考正文（可编辑）</label>
                    <textarea
                      v-model="curateDraft.clinical_content"
                      rows="6"
                      class="w-full rounded-2xl border border-line-warm bg-white p-3 text-xs leading-relaxed text-ink-main focus:border-sage-600 focus:outline-none"
                    />
                  </div>
                </div>

                <RichMediaCards
                  v-if="(curateDraft.videos?.length || 0) + (curateDraft.articles?.length || 0) > 0"
                  :cards="[...(curateDraft.videos || []), ...(curateDraft.articles || [])]"
                  compact
                />
              </div>
            </div>
          </section>
        </div>
      </div>

      <!-- Search Bar & Category Filter Pills -->
      <section class="m3-surface rounded-[28px] p-4 sm:p-5">
        <div class="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div class="relative flex-1 md:max-w-md">
            <Search class="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-ink-subtle" />
            <input
              v-model="searchQuery"
              type="search"
              placeholder="搜索知识编号 [SRC_*]、眼科疾病、指标或关键词..."
              class="m3-field !min-h-10 !pl-9 !text-xs"
            />
          </div>
          <div class="flex flex-wrap gap-1.5">
            <button
              v-for="cat in categories"
              :key="cat.id"
              type="button"
              class="m3-pressable rounded-full px-3 py-1.5 text-xs font-semibold transition-colors"
              :class="
                activeCategory === cat.id
                  ? 'bg-sage-600 text-white shadow-2xs'
                  : 'bg-oat-low text-ink-muted hover:bg-sage-tint hover:text-sage-800'
              "
              @click="activeCategory = cat.id"
            >
              {{ cat.label }}
            </button>
          </div>
        </div>
      </section>

      <!-- Unified Knowledge Entries Grid -->
      <div v-if="!visibleItems.length && !initialLoading" class="m3-surface rounded-[28px] p-10 text-center text-sm text-ink-muted">
        当前筛选条件下没有匹配的眼科知识条目，可尝试切换分类或点击上方按钮让 Agent 自主采集新条目。
      </div>

      <div v-else class="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <article
          v-for="item in visibleItems"
          :key="item.code"
          class="m3-surface flex flex-col justify-between rounded-[28px] p-5 transition-all"
          :class="item.is_custom ? 'border-sage-300 bg-gradient-to-b from-white to-sage-tint/20' : ''"
        >
          <div>
            <div class="flex flex-wrap items-center justify-between gap-2">
              <div class="flex flex-wrap items-center gap-1.5">
                <code
                  class="rounded-full px-2.5 py-0.5 text-[11px] font-bold"
                  :class="item.is_custom ? 'bg-sage-600 text-white' : 'bg-oat-low text-sage-800 ring-1 ring-line-subtle'"
                >
                  {{ item.code }}
                </code>
                <span
                  v-if="item.is_custom"
                  class="rounded-full bg-apricot-soft px-2.5 py-0.5 text-[10.5px] font-bold text-apricot-700"
                >
                  Agent 自主整理
                </span>
                <span class="rounded-full bg-oat-low px-2.5 py-0.5 text-[10.5px] font-medium text-ink-muted">
                  {{ categoryLabelMap[item.category] || "眼科知识" }}
                </span>
              </div>

              <button
                v-if="item.is_custom"
                type="button"
                :disabled="deletingCode === item.code"
                class="inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold transition-colors"
                :class="
                  confirmDeleteCode === item.code
                    ? 'bg-[#B9382C] text-white'
                    : 'bg-oat-low text-ink-muted hover:bg-[#FDECEB] hover:text-[#9E2A2B]'
                "
                @click="removeCustomEntry(item.code)"
              >
                <Trash2 class="h-3 w-3" />
                <span>{{ confirmDeleteCode === item.code ? "确认删除" : "删除" }}</span>
              </button>
            </div>

            <h3 class="mt-2.5 text-base font-bold leading-snug text-ink-main">
              {{ item.title }}
            </h3>
            <p class="mt-0.5 text-[11px] text-ink-subtle">
              来源：{{ item.doc }}
              <span v-if="item.updated_utc"> · 更新于 {{ item.updated_utc.slice(0, 10) }}</span>
            </p>

            <div
              class="md-prose mt-3 text-xs leading-relaxed text-ink-main"
              :class="expandedCodes[item.code] ? '' : 'line-clamp-5'"
              v-html="renderSafeMarkdown(entryContent(item))"
            />

            <button
              v-if="entryContent(item).length > 180"
              type="button"
              class="mt-1.5 text-[11.5px] font-semibold text-sage-700 hover:underline"
              @click="toggleExpand(item.code)"
            >
              {{ expandedCodes[item.code] ? "收起全文" : "展开完整内容" }}
            </button>

            <RichMediaCards
              v-if="(item.videos?.length || 0) + (item.articles?.length || 0) > 0"
              :cards="[...(item.videos || []), ...(item.articles || [])]"
              compact
            />
          </div>

          <div class="mt-4 flex items-center justify-between border-t border-line-subtle pt-3">
            <span class="text-[11px] font-medium text-ink-subtle">
              当前展示：{{ perspective === "doctor" ? "医生临床参考视角" : "患者通俗科普视角" }}
            </span>
            <button
              type="button"
              class="m3-pressable inline-flex items-center gap-1 rounded-full bg-oat-low px-3.5 py-1.5 text-xs font-bold text-sage-800 hover:bg-sage-tint"
              @click="askAssistantAbout(item)"
            >
              <span>{{ perspective === "doctor" ? "在医生工作站深问" : "向眼健康管家深问" }}</span>
              <ArrowUpRight class="h-3.5 w-3.5" />
            </button>
          </div>
        </article>
      </div>
    </div>
  </div>
</template>
