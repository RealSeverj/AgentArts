<script setup>
import { computed, nextTick, onMounted, ref, watch } from "vue";
import { useRoute, useRouter } from "vue-router";
import {
  Search,
  Trash2,
  ArrowUpRight,
  CheckCircle2,
  Plus,
  Loader2,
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
import AppSelect from "../components/ui/AppSelect.vue";
import AppButton from "../components/ui/AppButton.vue";
import RichMediaCards from "../components/ui/RichMediaCards.vue";
import EmptyState from "../components/ui/EmptyState.vue";

const route = useRoute();
const router = useRouter();

const initialLoading = ref(true);
const loadingList = ref(false);
const items = ref([]);
const customCount = ref(0);

const perspective = ref("patient"); // patient | doctor
const activeCategory = ref("all");
const searchQuery = ref("");
const expandedCodes = ref({});
const overflowingCodes = ref({});
const proseRefs = {};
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

const perspectiveOptions = [
  { value: "patient", label: "患者科普" },
  { value: "doctor", label: "医生临床" },
];

const categories = [
  { id: "all", label: "全部" },
  { id: "dr", label: "糖网与微血管" },
  { id: "glaucoma", label: "青光眼与视盘" },
  { id: "macula", label: "黄斑病变" },
  { id: "urgent", label: "急诊红线" },
  { id: "myopia", label: "高度近视" },
  { id: "anterior", label: "干眼与眼表" },
  { id: "general", label: "质控与通则" },
];

const curateCategoryOptions = [
  { value: "auto", label: "自动识别分类" },
  ...categories.slice(1).map((c) => ({ value: c.id, label: c.label })),
];

const topicPresets = [
  "糖尿病视网膜病变控糖与复查指南",
  "高杯盘比与青光眼眼压筛查",
  "黄斑水肿与阿姆斯勒方格居家自测",
  "干眼症物理热敷与睑板腺护理",
  "高度近视视网膜裂孔预防",
];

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

function setProseRef(code, el) {
  if (el) {
    proseRefs[code] = el;
  } else {
    delete proseRefs[code];
  }
}

async function measureProseOverflow() {
  await nextTick();
  const next = {};
  for (const item of visibleItems.value) {
    const el = proseRefs[item.code];
    if (!el) continue;
    if (expandedCodes.value[item.code]) {
      next[item.code] = true;
    } else {
      next[item.code] = el.scrollHeight > el.clientHeight + 4;
    }
  }
  overflowingCodes.value = next;
}

watch([visibleItems, perspective], () => {
  measureProseOverflow();
});

async function refreshKnowledge({ initial = false } = {}) {
  if (initial) initialLoading.value = true;
  else loadingList.value = true;
  try {
    const res = await listKnowledgeEntries();
    const payload = res?.data ?? res;
    items.value = payload?.items || [];
    customCount.value = payload?.custom_count || 0;
  } catch {
    items.value = [];
  } finally {
    initialLoading.value = false;
    loadingList.value = false;
    measureProseOverflow();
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
          curateError.value = err?.message || "采集流程异常，请稍后重试。";
        },
      }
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
    const payload = res?.data ?? res;
    if (payload?.entry) {
      statusBanner.value = `已发布「${payload.entry.title}」（${payload.entry.code}）。`;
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
    statusBanner.value = `已移除知识条目 ${code}。`;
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

function resetFilters() {
  searchQuery.value = "";
  activeCategory.value = "all";
}

onMounted(async () => {
  if (typeof route.query.q === "string" && route.query.q.trim()) {
    searchQuery.value = route.query.q.trim();
  }
  await refreshKnowledge({ initial: true });
});
</script>

<template>
  <div class="stable-scroll relative h-full overflow-y-auto bg-surface-pure">
    <OpticalLoader
      :visible="initialLoading"
      label="正在加载眼科知识库..."
    />

    <div class="mx-auto max-w-6xl space-y-6 px-5 py-7 pb-20 sm:px-8 md:pb-10">
      <!-- Clean Header with Plain-Text Underline Tabs (No icon-stuffed pills, no sparkles) -->
      <header class="flex flex-wrap items-center justify-between gap-4 border-b border-line-subtle pb-3">
        <div class="flex flex-wrap items-baseline gap-6">
          <div class="flex items-baseline gap-2.5">
            <h1 class="text-title font-bold text-ink-main sm:text-2xl">
              眼科知识库
            </h1>
            <span class="tabular-nums text-label text-ink-subtle">
              {{ visibleItems.length }} 条
            </span>
          </div>

          <div role="tablist" aria-label="切换阅读视角" class="flex items-center gap-5">
            <button
              v-for="opt in perspectiveOptions"
              :key="opt.value"
              type="button"
              role="tab"
              :aria-selected="perspective === opt.value"
              class="relative -mb-[13px] pb-3 text-body-sm transition-colors"
              :class="
                perspective === opt.value
                  ? 'font-semibold text-ink-main after:absolute after:right-0 after:bottom-0 after:left-0 after:h-[2px] after:bg-sage-600'
                  : 'font-medium text-ink-muted hover:text-ink-main'
              "
              @click="perspective = opt.value"
            >
              {{ opt.label }}
            </button>
          </div>
        </div>

        <AppButton
          :variant="curateOpen ? 'secondary' : 'primary'"
          size="sm"
          @click="curateOpen = !curateOpen"
        >
          <Plus v-if="!curateOpen" class="h-4 w-4" />
          <span>{{ curateOpen ? "收起采集" : "采集新条目" }}</span>
        </AppButton>
      </header>

      <div
        v-if="statusBanner"
        class="flex items-center justify-between gap-3 rounded-block border border-sage-300 bg-sage-tint px-4 py-2.5 text-label font-medium text-sage-800"
      >
        <div class="flex items-center gap-2">
          <CheckCircle2 class="h-4 w-4 shrink-0 text-sage-700" />
          <span>{{ statusBanner }}</span>
        </div>
        <button type="button" class="text-caption font-semibold underline" @click="statusBanner = ''">
          关闭
        </button>
      </div>

      <!-- Expandable Agent Autonomous Curation Studio -->
      <div
        class="grid transition-all duration-300 ease-[cubic-bezier(0.2,0,0,1)]"
        :class="curateOpen ? 'grid-rows-[1fr] opacity-100' : '-mt-5 grid-rows-[0fr] opacity-0'"
        :inert="!curateOpen || undefined"
      >
        <div class="overflow-hidden">
          <section class="space-y-4 rounded-card-compact bg-oat-low p-5 sm:p-6">
            <h2 class="text-title-sm font-semibold text-ink-main">自主检索与编撰</h2>

            <div class="flex flex-col gap-2.5 sm:flex-row sm:items-center">
              <div class="flex-1">
                <label for="curateTopicInput" class="sr-only">输入眼科专题</label>
                <input
                  id="curateTopicInput"
                  v-model="curateTopic"
                  type="text"
                  placeholder="输入眼科专题，例如：飞蚊症与视网膜裂孔鉴别..."
                  class="m3-field"
                  :disabled="curating"
                  @keydown.enter.prevent="runAgentCuration"
                />
              </div>
              <div class="sm:w-44">
                <AppSelect
                  id="curateCategorySelect"
                  v-model="curateCategory"
                  :options="curateCategoryOptions"
                  :disabled="curating"
                />
              </div>
              <AppButton
                variant="primary"
                size="lg"
                :disabled="curating || !curateTopic.trim()"
                @click="runAgentCuration"
              >
                <Loader2 v-if="curating" class="h-4 w-4 animate-spin" />
                <Plus v-else class="h-4 w-4" />
                <span>{{ curating ? "采集中..." : "开始采集" }}</span>
              </AppButton>
            </div>

            <div class="flex flex-wrap items-center justify-between gap-3">
              <div class="flex flex-wrap gap-1.5">
                <button
                  v-for="preset in topicPresets"
                  :key="preset"
                  type="button"
                  class="rounded-chip bg-surface-pure px-2.5 py-1 text-caption font-medium text-ink-muted transition hover:text-ink-main"
                  @click="curateTopic = preset"
                >
                  {{ preset }}
                </button>
              </div>
              <AppCheckbox
                id="curateNetToggle"
                v-model="curateAllowNetwork"
                label="联网检索视频与文献"
              />
            </div>

            <!-- Live SSE Progress Steps Timeline -->
            <div v-if="curateSteps.length" class="rounded-block bg-oat-low/75 p-4">
              <ol class="relative space-y-2.5 pl-1">
                <li
                  v-for="(st, idx) in curateSteps"
                  :key="idx"
                  class="relative flex items-start gap-3"
                >
                  <span
                    v-if="idx < curateSteps.length - 1"
                    aria-hidden="true"
                    class="absolute top-5 bottom-[-0.75rem] left-2 w-px bg-sage-300"
                  />
                  <span
                    class="relative z-10 mt-1 flex h-4 w-4 shrink-0 items-center justify-center rounded-full"
                    :class="
                      curating && idx === curateSteps.length - 1
                        ? 'bg-sage-600 text-accent-ink ring-4 ring-sage-soft'
                        : 'bg-sage-tint text-sage-700 ring-1 ring-sage-300'
                    "
                  >
                    <span
                      v-if="curating && idx === curateSteps.length - 1"
                      class="h-1.5 w-1.5 animate-pulse rounded-full bg-white"
                    />
                    <CheckCircle2 v-else class="h-3 w-3" />
                  </span>
                  <div class="min-w-0 flex-1 rounded-chip bg-surface-pure px-3 py-2 text-label ring-1 ring-line-subtle">
                    <span class="font-semibold text-sage-800">{{ st.agent }}：</span>
                    <span class="text-ink-muted">{{ st.summary }}</span>
                  </div>
                </li>
              </ol>
            </div>

            <p v-if="curateError" class="rounded-block border border-rose-line bg-rose-soft px-4 py-2.5 text-label font-semibold text-rose-700">
              {{ curateError }}
            </p>

            <!-- Editable Curated Draft Preview -->
            <div v-if="curateDraft" class="space-y-4 rounded-block border border-sage-300 bg-sage-tint/35 p-4">
              <div class="flex flex-wrap items-center justify-between gap-2">
                <code class="rounded-full bg-surface-pure px-2.5 py-0.5 text-caption font-bold text-sage-800 ring-1 ring-sage-300">
                  {{ curateDraft.code }}
                </code>
                <AppButton
                  variant="primary"
                  size="md"
                  :disabled="publishing"
                  @click="publishDraft"
                >
                  <CheckCircle2 class="h-4 w-4" />
                  <span>{{ publishing ? "发布中..." : "确认发布" }}</span>
                </AppButton>
              </div>

              <div>
                <label for="draftTitleInput" class="mb-1.5 block text-label font-medium text-ink-main">标题</label>
                <input id="draftTitleInput" v-model="curateDraft.title" type="text" class="m3-field m3-field-sm font-semibold" />
              </div>

              <div class="grid grid-cols-1 gap-3 lg:grid-cols-2">
                <div>
                  <label for="draftPatientText" class="mb-1.5 block text-label font-medium text-sage-800">患者科普正文</label>
                  <textarea
                    id="draftPatientText"
                    v-model="curateDraft.patient_content"
                    rows="6"
                    class="m3-field"
                  />
                </div>
                <div>
                  <label for="draftDoctorText" class="mb-1.5 block text-label font-medium text-apricot-700">医生临床正文</label>
                  <textarea
                    id="draftDoctorText"
                    v-model="curateDraft.clinical_content"
                    rows="6"
                    class="m3-field"
                  />
                </div>
              </div>

              <RichMediaCards
                v-if="(curateDraft.videos?.length || 0) + (curateDraft.articles?.length || 0) > 0"
                :cards="[...(curateDraft.videos || []), ...(curateDraft.articles || [])]"
                compact
              />
            </div>
          </section>
        </div>
      </div>

      <!-- Search Bar & Single-Row Category Filter (integrated borderless toolbar) -->
      <section class="space-y-3 border-b border-line-subtle pb-5">
        <div class="relative sm:max-w-md">
          <Search class="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-ink-subtle" />
          <label for="knowledgeSearchInput" class="sr-only">搜索眼科知识条目</label>
          <input
            id="knowledgeSearchInput"
            v-model="searchQuery"
            type="search"
            placeholder="搜索编号、疾病或关键词..."
            class="m3-field m3-field-sm pl-9"
          />
        </div>

        <div class="scroll-fade-x flex gap-1.5 overflow-x-auto pb-0.5">
          <button
            v-for="cat in categories"
            :key="cat.id"
            type="button"
            class="m3-pressable shrink-0 rounded-chip px-3 py-1.5 text-caption font-medium transition-colors"
            :class="
              activeCategory === cat.id
                ? 'bg-sage-soft font-semibold text-sage-800'
                : 'bg-oat-low text-ink-muted hover:bg-oat-surface hover:text-ink-main'
            "
            @click="activeCategory = cat.id"
          >
            {{ cat.label }}
          </button>
        </div>
      </section>

      <!-- Empty Search / Filter State -->
      <section v-if="!visibleItems.length && !initialLoading" class="m3-surface rounded-card p-6">
        <EmptyState
          variant="search"
          title="无匹配条目"
        >
          <AppButton variant="secondary" size="md" @click="resetFilters">
            清除筛选
          </AppButton>
        </EmptyState>
      </section>

      <!-- Unified Knowledge Entries Grid -->
      <div v-else class="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <article
          v-for="item in visibleItems"
          :key="item.code"
          class="m3-surface flex flex-col justify-between rounded-card p-5 transition-all"
          :class="item.is_custom ? 'border-sage-200 bg-card-warm' : ''"
        >
          <div>
            <div class="flex flex-wrap items-center justify-between gap-2">
              <div class="flex flex-wrap items-center gap-1.5">
                <code
                  class="rounded-full px-2.5 py-0.5 text-caption font-bold"
                  :class="item.is_custom ? 'bg-sage-600 text-accent-ink' : 'bg-oat-low text-sage-800'"
                >
                  {{ item.code }}
                </code>
                <span class="rounded-full bg-oat-low px-2.5 py-0.5 text-caption font-medium text-ink-muted">
                  {{ categoryLabelMap[item.category] || "眼科知识" }}
                </span>
              </div>

              <button
                v-if="item.is_custom"
                type="button"
                :disabled="deletingCode === item.code"
                class="inline-flex min-h-8 items-center gap-1 rounded-full px-2.5 py-1 text-caption font-semibold transition-colors"
                :class="
                  confirmDeleteCode === item.code
                    ? 'bg-rose-600 text-white'
                    : 'bg-oat-low text-ink-muted hover:bg-rose-soft hover:text-rose-700'
                "
                @click="removeCustomEntry(item.code)"
              >
                <Trash2 class="h-3.5 w-3.5" />
                <span>{{ confirmDeleteCode === item.code ? "确认删除" : "删除" }}</span>
              </button>
            </div>

            <h3 class="mt-2.5 text-title-sm font-semibold leading-snug text-ink-main">
              {{ item.title }}
            </h3>
            <p class="mt-0.5 text-caption text-ink-subtle">
              {{ item.doc }}
              <span v-if="item.updated_utc" class="tabular-nums"> · {{ item.updated_utc.slice(0, 10) }}</span>
            </p>

            <div
              :ref="(el) => setProseRef(item.code, el)"
              class="md-prose mt-3 text-body-sm leading-relaxed text-ink-main"
              :class="expandedCodes[item.code] ? '' : 'prose-clamp-fade'"
              v-html="renderSafeMarkdown(entryContent(item))"
            />

            <button
              v-if="overflowingCodes[item.code] || expandedCodes[item.code]"
              type="button"
              class="mt-1.5 text-caption font-semibold text-sage-700 hover:underline"
              @click="toggleExpand(item.code)"
            >
              {{ expandedCodes[item.code] ? "收起" : "展开全文" }}
            </button>

            <RichMediaCards
              v-if="(item.videos?.length || 0) + (item.articles?.length || 0) > 0"
              :cards="[...(item.videos || []), ...(item.articles || [])]"
              compact
            />
          </div>

          <div class="mt-4 flex justify-end border-t border-line-subtle pt-3">
            <AppButton
              variant="ghost"
              size="sm"
              @click="askAssistantAbout(item)"
            >
              <span>{{ perspective === "doctor" ? "在工作站追问" : "向管家追问" }}</span>
              <ArrowUpRight class="h-3.5 w-3.5" />
            </AppButton>
          </div>
        </article>
      </div>
    </div>
  </div>
</template>
