import {
  AlertTriangle,
  AlertCircle,
  Eye,
  CheckCircle2,
  Hourglass,
  Camera,
} from "lucide-vue-next";

export const LEVEL_META = {
  L4: {
    level: "L4",
    badgeClass: "bg-rose-soft text-rose-700 border-rose-line",
    barClass: "bg-rose-600",
    dotClass: "bg-rose-600",
    icon: AlertTriangle,
    defaultTitle: "急诊评估",
  },
  L3: {
    level: "L3",
    badgeClass: "bg-apricot-tint text-apricot-700 border-apricot-soft",
    barClass: "bg-apricot-600",
    dotClass: "bg-apricot-500",
    icon: AlertCircle,
    defaultTitle: "限期复核",
  },
  L2: {
    level: "L2",
    badgeClass: "bg-ochre-tint text-ochre-700 border-ochre-line",
    barClass: "bg-ochre-700",
    dotClass: "bg-ochre-700",
    icon: Eye,
    defaultTitle: "重点关注",
  },
  L1: {
    level: "L1",
    badgeClass: "bg-sage-tint text-sage-700 border-sage-200",
    barClass: "bg-sage-600",
    dotClass: "bg-sage-600",
    icon: CheckCircle2,
    defaultTitle: "常规随访",
  },
  L0: {
    level: "L0",
    badgeClass: "bg-transparent text-ink-muted border-line-strong",
    barClass: "bg-line-warm",
    dotClass: "bg-ink-subtle",
    icon: Hourglass,
    defaultTitle: "待复核",
  },
};

export function normalizeClinicalLevel(level) {
  return /^L[0-4]$/.test(level || "") ? level : "L0";
}

export function getLevelMeta(level) {
  return LEVEL_META[normalizeClinicalLevel(level)] || LEVEL_META.L0;
}

export function getPatientLevelMeta(level, carePriority) {
  if (carePriority === "retake_image") {
    return {
      label: "建议重拍清晰照片",
      tone: "bg-oat-low text-ink-main border-line-warm",
      dotClass: "bg-ink-subtle",
      icon: Camera,
    };
  }
  if (level === "L4" || carePriority === "urgent_ophthalmology") {
    return {
      label: "建议尽快专科评估",
      tone: LEVEL_META.L4.badgeClass,
      dotClass: LEVEL_META.L4.dotClass,
      icon: LEVEL_META.L4.icon,
    };
  }
  if (level === "L3") {
    return {
      label: "建议预约专科复核",
      tone: LEVEL_META.L3.badgeClass,
      dotClass: LEVEL_META.L3.dotClass,
      icon: LEVEL_META.L3.icon,
    };
  }
  if (level === "L2") {
    return {
      label: "轻度关注 · 定期观察",
      tone: LEVEL_META.L2.badgeClass,
      dotClass: LEVEL_META.L2.dotClass,
      icon: LEVEL_META.L2.icon,
    };
  }
  if (level === "L1") {
    return {
      label: "状态平稳 · 常规复查",
      tone: LEVEL_META.L1.badgeClass,
      dotClass: LEVEL_META.L1.dotClass,
      icon: LEVEL_META.L1.icon,
    };
  }
  return {
    label: "待医生补充复核",
    tone: "bg-oat-low text-ink-muted border-line-warm",
    dotClass: "bg-ink-subtle",
    icon: Hourglass,
  };
}

export const DR_STAGES = [
  {
    grade: 0,
    shortLabel: "无",
    passiveClass: "bg-sage-tint/70 text-sage-800 border-sage-200/70",
    activeClass: "bg-sage-600 text-accent-ink border-sage-700 ring-2 ring-sage-600/30",
  },
  {
    grade: 1,
    shortLabel: "轻度",
    passiveClass: "bg-sage-tint/70 text-sage-800 border-sage-200/70",
    activeClass: "bg-sage-600 text-accent-ink border-sage-700 ring-2 ring-sage-600/30",
  },
  {
    grade: 2,
    shortLabel: "中度",
    passiveClass: "bg-ochre-tint/80 text-ochre-700 border-ochre-line/80",
    activeClass: "bg-apricot-600 text-white border-apricot-700 ring-2 ring-apricot-600/30",
  },
  {
    grade: 3,
    shortLabel: "重度",
    passiveClass: "bg-rose-tint/85 text-rose-700 border-rose-line/80",
    activeClass: "bg-rose-600 text-white border-rose-700 ring-2 ring-rose-600/30",
  },
  {
    grade: 4,
    shortLabel: "增殖期",
    passiveClass: "bg-rose-tint/85 text-rose-700 border-rose-line/80",
    activeClass: "bg-rose-600 text-white border-rose-700 ring-2 ring-rose-600/30",
  },
];

export const LESION_SWATCH_CLASS = {
  MA: "bg-lesion-ma",
  HE: "bg-lesion-he",
  EX: "bg-lesion-ex",
  SE: "bg-lesion-se",
  optic_disc: "bg-anatomy-disc",
  optic_cup: "bg-anatomy-cup",
};

export function formatMaskedPhone(phone) {
  const clean = String(phone || "").trim();
  if (/^1\d{10}$/.test(clean)) {
    return `${clean.slice(0, 3)} **** ${clean.slice(-4)}`;
  }
  return clean;
}
