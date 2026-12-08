<script setup>
import { computed, reactive } from "vue";
import {
  PlayCircle,
  X,
  ExternalLink,
  BookOpen,
  CheckCircle2,
  Circle,
  ClipboardCheck,
  AlertCircle,
  Video,
} from "lucide-vue-next";

const props = defineProps({
  cards: { type: Array, default: () => [] },
  compact: { type: Boolean, default: false },
  role: { type: String, default: "patient" },
});

const expandedPlayers = reactive({});
const checkedMap = reactive({});

const checklists = computed(() => (props.cards || []).filter((c) => c?.type === "care_checklist"));
const videos = computed(() =>
  props.role === "doctor"
    ? []
    : (props.cards || []).filter((c) => c?.type === "bilibili_video")
);
const articles = computed(() => (props.cards || []).filter((c) => c?.type === "medical_article"));
const hasVisibleCards = computed(
  () => checklists.value.length + videos.value.length + articles.value.length > 0
);

function togglePlayer(bvid) {
  expandedPlayers[bvid] = !expandedPlayers[bvid];
}

function isChecked(item) {
  if (Object.prototype.hasOwnProperty.call(checkedMap, item.id)) {
    return Boolean(checkedMap[item.id]);
  }
  return Boolean(item.checked);
}

function toggleCheck(item) {
  checkedMap[item.id] = !isChecked(item);
}

function checklistDoneCount(card) {
  const items = card?.items || [];
  return items.filter((it) => isChecked(it)).length;
}

function safeExternalHref(url) {
  const raw = String(url || "").trim();
  return /^https?:\/\//i.test(raw) ? raw : "#";
}
</script>

<template>
  <div v-if="hasVisibleCards" class="mt-3.5 space-y-3.5">
    <!-- 1. Interactive Pre-visit / Clinical Checklist Cards -->
    <section
      v-for="card in checklists"
      :key="card.id"
      class="rounded-block border p-3.5 transition-colors"
      :class="
        card.priority === 'urgent'
          ? 'border-rose-line bg-rose-tint'
          : 'border-sage-200 bg-sage-tint/55'
      "
    >
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="flex items-center gap-2">
          <AlertCircle v-if="card.priority === 'urgent'" class="h-4 w-4 shrink-0 text-rose-600" />
          <ClipboardCheck v-else class="h-4 w-4 shrink-0 text-sage-700" />
          <div>
            <h4 class="text-label font-semibold text-ink-main">{{ card.title }}</h4>
            <p v-if="card.subtitle" class="text-caption text-ink-muted">{{ card.subtitle }}</p>
          </div>
        </div>
        <span class="tabular-nums rounded-full bg-surface-pure px-2.5 py-0.5 text-caption font-semibold text-sage-800 ring-1 ring-line-subtle">
          已核对 {{ checklistDoneCount(card) }} / {{ (card.items || []).length }}
        </span>
      </div>

      <ul class="mt-2.5 space-y-1.5">
        <li v-for="item in card.items || []" :key="item.id">
          <button
            type="button"
            class="flex w-full items-start gap-2.5 rounded-chip bg-surface-pure/95 px-3 py-2 text-left transition hover:bg-surface-pure"
            @click="toggleCheck(item)"
          >
            <CheckCircle2
              v-if="isChecked(item)"
              class="mt-0.5 h-4 w-4 shrink-0 text-sage-600"
            />
            <Circle v-else class="mt-0.5 h-4 w-4 shrink-0 text-ink-subtle" />
            <span class="min-w-0 flex-1">
              <span
                class="block text-label font-semibold transition-colors"
                :class="isChecked(item) ? 'text-ink-subtle line-through' : 'text-ink-main'"
              >
                {{ item.label }}
              </span>
              <span v-if="item.detail" class="mt-0.5 block text-caption leading-relaxed text-ink-muted">
                {{ item.detail }}
              </span>
            </span>
          </button>
        </li>
      </ul>
    </section>

    <!-- 2. Bilibili Ophthalmology Popular Science Video Cards -->
    <section v-if="videos.length" class="space-y-2">
      <div class="flex items-center gap-1.5 text-caption font-semibold tracking-wide text-ink-muted">
        <Video class="h-3.5 w-3.5 text-sage-700" />
        <span>关联眼科科普视频</span>
      </div>
      <div class="grid grid-cols-1 gap-2.5" :class="compact ? '' : 'sm:grid-cols-2'">
        <article
          v-for="vid in videos"
          :key="vid.bvid"
          class="overflow-hidden rounded-block border border-line-warm bg-surface-pure shadow-2xs transition hover:border-sage-400"
        >
          <div v-if="expandedPlayers[vid.bvid]" class="relative aspect-video bg-night-stage">
            <iframe
              :src="vid.embed_url"
              :title="vid.title"
              referrerpolicy="no-referrer"
              allowfullscreen
              class="h-full w-full border-0"
            />
            <button
              type="button"
              aria-label="收起视频播放器"
              class="absolute top-2 right-2 inline-flex h-8 w-8 items-center justify-center rounded-full bg-black/65 text-white transition hover:bg-black/85"
              @click="togglePlayer(vid.bvid)"
            >
              <X class="h-4 w-4" />
            </button>
          </div>
          <div
            v-else
            class="group relative flex aspect-video max-h-44 w-full cursor-pointer items-center justify-center overflow-hidden bg-gradient-to-br from-sage-800 via-sage-700 to-sage-500"
            @click="togglePlayer(vid.bvid)"
          >
            <img
              v-if="vid.cover_url"
              :src="vid.cover_url"
              :alt="vid.title"
              referrerpolicy="no-referrer"
              class="h-full w-full object-cover transition-transform duration-300 group-hover:scale-105"
            />
            <div class="absolute inset-0 bg-gradient-to-t from-black/70 via-black/25 to-transparent" />
            <div class="relative z-10 flex flex-col items-center gap-1 text-white">
              <PlayCircle class="h-9 w-9 drop-shadow-sm transition-transform duration-200 group-hover:scale-110" />
              <span class="rounded-full bg-black/50 px-2.5 py-0.5 text-caption font-semibold backdrop-blur-xs">
                {{ vid.duration ? `点击站内播放 · ${vid.duration}` : "点击站内播放" }}
              </span>
            </div>
            <span class="absolute top-2 left-2 rounded-full bg-surface-pure/95 px-2.5 py-0.5 text-caption font-semibold text-sage-800">
              {{ vid.source_tag || "B站科普视频" }}
            </span>
          </div>

          <div class="flex items-start justify-between gap-2 p-3">
            <div class="min-w-0">
              <h5 class="line-clamp-2 text-label font-semibold leading-snug text-ink-main">{{ vid.title }}</h5>
              <p class="mt-1 truncate text-caption text-ink-muted">
                UP主：{{ vid.author || "眼科科普" }}
              </p>
            </div>
            <a
              :href="safeExternalHref(vid.url)"
              target="_blank"
              rel="noopener noreferrer"
              title="前往 B 站原页面"
              aria-label="前往 B 站原页面"
              class="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-line-subtle bg-oat-low text-ink-muted transition hover:bg-sage-tint hover:text-sage-800"
            >
              <ExternalLink class="h-3.5 w-3.5" />
            </a>
          </div>
        </article>
      </div>
    </section>

    <!-- 3. Real-Time Medical / Science Article Cards -->
    <section v-if="articles.length" class="space-y-2">
      <div class="flex items-center gap-1.5 text-caption font-semibold tracking-wide text-ink-muted">
        <BookOpen class="h-3.5 w-3.5 text-apricot-700" />
        <span>{{ role === "doctor" ? "权威临床文献与指南参考" : "眼健康科普延伸阅读" }}</span>
      </div>
      <div class="grid grid-cols-1 gap-2.5" :class="compact ? '' : 'sm:grid-cols-2'">
        <a
          v-for="art in articles"
          :key="art.url + art.title"
          :href="safeExternalHref(art.url)"
          target="_blank"
          rel="noopener noreferrer"
          class="group flex flex-col justify-between rounded-block border border-line-warm bg-surface-pure p-3 transition hover:border-sage-500 hover:shadow-soft"
        >
          <div>
            <div class="flex items-center justify-between gap-2 text-caption">
              <span class="rounded-full bg-oat-low px-2.5 py-0.5 font-medium text-sage-800">
                {{ art.domain || "医学参考" }}
              </span>
              <ExternalLink class="h-3.5 w-3.5 text-ink-subtle transition-colors group-hover:text-sage-700" />
            </div>
            <h5 class="mt-1.5 line-clamp-2 text-label font-semibold leading-snug text-ink-main group-hover:text-sage-800">
              {{ art.title }}
            </h5>
            <p v-if="art.snippet" class="mt-1 line-clamp-2 text-caption leading-relaxed text-ink-muted">
              {{ art.snippet }}
            </p>
          </div>
        </a>
      </div>
    </section>
  </div>
</template>
