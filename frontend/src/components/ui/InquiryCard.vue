<script setup>
import { computed, reactive, ref } from "vue";
import { Check, CheckCircle2, ClipboardList, Send } from "lucide-vue-next";
import AppButton from "./AppButton.vue";

const props = defineProps({
  card: { type: Object, required: true },
  disabled: { type: Boolean, default: false },
  submitted: { type: Boolean, default: false },
});

const emit = defineEmits(["submit"]);

// Map of question.id -> array of selected option strings
const selections = reactive({});
const extraNote = ref("");

const questions = computed(() => props.card?.questions || []);

function selectedFor(qId) {
  return selections[qId] || [];
}

function isSelected(qId, opt) {
  return selectedFor(qId).includes(opt);
}

function toggleOption(q, opt) {
  if (props.disabled || props.submitted) return;
  const current = [...selectedFor(q.id)];
  if (!q.multi) {
    selections[q.id] = current[0] === opt ? [] : [opt];
    return;
  }
  const idx = current.indexOf(opt);
  if (idx >= 0) {
    current.splice(idx, 1);
    selections[q.id] = current;
    return;
  }
  const isNoneOption = opt.includes("以上都没有") || opt === "都没有";
  if (isNoneOption) {
    selections[q.id] = [opt];
  } else {
    selections[q.id] = [...current.filter((item) => !item.includes("以上都没有") && item !== "都没有"), opt];
  }
}

const answeredCount = computed(() =>
  questions.value.filter((q) => selectedFor(q.id).length > 0).length
);

const canSubmit = computed(() => {
  if (props.disabled || props.submitted) return false;
  return answeredCount.value > 0 || extraNote.value.trim().length > 0;
});

function handleSubmit() {
  if (!canSubmit.value) return;
  const parts = [];
  for (const q of questions.value) {
    const picked = selectedFor(q.id);
    if (picked.length) {
      parts.push(`${q.label || q.question}：${picked.join("、")}`);
    }
  }
  const note = extraNote.value.trim();
  if (note) {
    parts.push(`补充说明：${note}`);
  }
  const summaryText = `已补充问诊信息：${parts.join("；")}。`;
  emit("submit", summaryText);
}
</script>

<template>
  <section
    class="mt-3.5 rounded-block border p-4 transition-colors"
    :class="
      submitted
        ? 'border-line-subtle bg-oat-low/75'
        : 'border-sage-300 bg-sage-tint/45'
    "
  >
    <div class="flex flex-wrap items-center justify-between gap-2 border-b border-line-subtle pb-3">
      <div class="flex items-center gap-2">
        <CheckCircle2 v-if="submitted" class="h-4 w-4 shrink-0 text-sage-600" />
        <ClipboardList v-else class="h-4 w-4 shrink-0 text-sage-700" />
        <div>
          <h4 class="text-label font-semibold text-ink-main">
            {{ card.title || "请先勾选下面几个小问题" }}
          </h4>
          <p v-if="card.subtitle && !submitted" class="text-caption text-ink-muted">
            {{ card.subtitle }}
          </p>
        </div>
      </div>

      <span
        class="tabular-nums rounded-full px-2.5 py-0.5 text-caption font-semibold"
        :class="
          submitted
            ? 'bg-sage-soft text-sage-800'
            : 'bg-surface-pure text-ink-muted ring-1 ring-line-subtle'
        "
      >
        {{ submitted ? "已提交" : `已答 ${answeredCount} / ${questions.length}` }}
      </span>
    </div>

    <div class="mt-3.5 space-y-4">
      <div v-for="(q, idx) in questions" :key="q.id" class="space-y-2">
        <div class="flex flex-wrap items-center gap-2">
          <span class="text-label font-semibold text-ink-main">
            {{ idx + 1 }}. {{ q.question }}
          </span>
          <span class="rounded-full bg-surface-pure px-2 py-0.5 text-[11px] font-medium text-ink-subtle ring-1 ring-line-subtle">
            {{ q.multi ? "可多选" : "单选" }}
          </span>
        </div>

        <div class="flex flex-wrap gap-2">
          <button
            v-for="opt in q.options || []"
            :key="opt"
            type="button"
            :disabled="disabled || submitted"
            class="m3-pressable inline-flex items-center gap-1.5 rounded-chip border px-3 py-1.5 text-left text-caption font-medium transition-all disabled:cursor-default"
            :class="
              isSelected(q.id, opt)
                ? 'border-sage-600 bg-sage-600 text-accent-ink shadow-2xs'
                : submitted
                  ? 'border-line-subtle bg-surface-pure/60 text-ink-subtle opacity-60'
                  : 'border-line-subtle bg-surface-pure text-ink-main hover:border-sage-400 hover:bg-sage-tint/50'
            "
            @click="toggleOption(q, opt)"
          >
            <Check v-if="isSelected(q.id, opt)" class="h-3.5 w-3.5 shrink-0" />
            <span>{{ opt }}</span>
          </button>
        </div>
      </div>

      <div v-if="card.allow_extra_note && !submitted" class="pt-1">
        <label :for="`inq-note-${card.id}`" class="sr-only">其他补充说明</label>
        <input
          :id="`inq-note-${card.id}`"
          v-model="extraNote"
          type="text"
          :disabled="disabled"
          placeholder="还有其他想补充的感受吗（选填）..."
          class="m3-field m3-field-sm bg-surface-pure"
          @keydown.enter.prevent="handleSubmit"
        />
      </div>
    </div>

    <div v-if="!submitted" class="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-line-subtle pt-3">
      <span class="text-caption text-ink-subtle">
        {{ answeredCount === questions.length ? "已全部选好，点击提交获取全面建议" : "请尽量逐题勾选，信息越完整建议越准确" }}
      </span>
      <AppButton
        variant="primary"
        size="sm"
        :disabled="!canSubmit"
        @click="handleSubmit"
      >
        <Send class="h-3.5 w-3.5" />
        <span>提交回答，获取全面建议</span>
      </AppButton>
    </div>
  </section>
</template>
